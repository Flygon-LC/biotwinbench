"""Synthetic checks for the six-donor figure comparison. No downloads."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from studies.telomere.readout import cells


def reference(kb, weight):
    """Literal donor-out refits by least squares with appended penalty rows."""
    errors = {}
    for cell in range(2):
        own = np.log(kb[:, :2, cell])
        peer = np.log(kb[:, :2, 1 - cell])
        target = np.log(kb[:, 2, cell])
        features = {
            "own_mean": own.mean(1, keepdims=True),
            "blend": (weight * own + (1 - weight) * peer).mean(1, keepdims=True),
            "equal_mix": np.column_stack([own, peer]).mean(1, keepdims=True),
            "own_free": own,
            "all_free": np.column_stack([own, peer]),
        }
        for name, x in features.items():
            loss = []
            for i in range(len(x)):
                train = np.arange(len(x)) != i
                sd = x[train].std(0)
                sd[sd < 1e-12] = 1
                z = (x - x[train].mean(0)) / sd
                design = np.column_stack([np.ones(len(x)), z])
                penalty = np.eye(design.shape[1])[1:]
                coef = np.linalg.lstsq(
                    np.vstack([design[train], penalty]),
                    np.r_[target[train], np.zeros(x.shape[1])],
                    rcond=None,
                )[0]
                loss.append((target[i] - design[i] @ coef) ** 2)
            errors.setdefault(name, []).append(np.mean(loss))
    return errors


class CellTests(unittest.TestCase):
    def setUp(self):
        self.kb = np.random.default_rng(44).uniform(5, 9, size=(6, 3, 2))
        self.kb[:5, 0, 0] = 6  # One fold has a constant training feature.

    def test_all_models_against_lstsq(self):
        for weight in [0.5, 0.72, 1]:
            result = cells._losses(self.kb, weight)
            for name, expected in reference(self.kb, weight).items():
                np.testing.assert_allclose(result[name], expected, atol=1e-12)

    def test_other_cell_outcome_is_never_a_feature(self):
        changed = self.kb.copy()
        changed[:, -1, 1] *= 10
        actual = cells._losses(changed, 0.7)
        for name, loss in cells._losses(self.kb, 0.7).items():
            self.assertEqual(actual[name][0], loss[0])

    def test_summary_and_diagnostics(self):
        scale = np.full((6, 1, 2), 0.036)
        with patch.object(cells, "_extract", return_value=(self.kb, scale)):
            result = cells.evaluate(b"", 0.7)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["donors"], 6)
        expected = reference(self.kb, 0.7)
        for name, losses in expected.items():
            self.assertAlmostEqual(
                result["rmse_log_kb"][name], np.sqrt(np.mean(losses))
            )
            for cell, label in enumerate(["CD4", "CD8"]):
                self.assertAlmostEqual(
                    result["by_type"][label]["rmse_log_kb"][name], np.sqrt(losses[cell])
                )
        omitted = [reference(np.delete(self.kb, i, 0), 0.7) for i in range(6)]
        for base in ("own_mean", "equal_mix"):

            def gain(mse, base=base):
                return 100 * (1 - np.mean(mse["blend"]) / np.mean(mse[base]))

            self.assertAlmostEqual(result["blend_gain_pct"][base], gain(expected))
            values = list(map(gain, omitted))
            np.testing.assert_allclose(
                result["omit_one_blend_gain_pct_range"][base],
                [min(values), max(values)],
            )
            lo, hi = result["vertical_jitter"]["blend_gain_pct_p025_p975"][base]
            self.assertLess(lo, hi)

    def test_markers_and_guards(self):
        image = np.zeros((220, 60))
        image[82:99, 22:39] = 1
        template = cells._marker(0, False)
        x, y = cells._center(image, 31, 0, 219, template)
        self.assertAlmostEqual(x, 30)
        self.assertAlmostEqual(y, 90)
        image[142:159, 22:39] = 1
        with self.assertRaises(ValueError):
            cells._center(image, 31, 0, 219, template)
        with self.assertRaises(ValueError):
            cells._tick(np.zeros(15), 6)
        with self.assertRaisesRegex(ValueError, "PDF"):
            cells.reads(b"wrong PDF")
        with self.assertRaisesRegex(ValueError, "weight"):
            cells.evaluate(b"", float("nan"))
