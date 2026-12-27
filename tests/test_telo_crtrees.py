"""Synthetic checks for the ten-year tree comparison. No survey files needed."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from studies.telomere.cardiorenal import trees


class TreeTest(unittest.TestCase):
    def test_group_folds_stable_and_complete(self):
        units = np.array([[i, j] for i in range(5) for j in [1, 2]] * 2)
        f = trees._folds(units)
        np.testing.assert_array_equal(f[:10], f[10:])
        np.testing.assert_array_equal(np.bincount(f), np.full(5, 4))
        np.testing.assert_array_equal(trees._folds(units[::-1]), f[::-1])
        with self.assertRaises(ValueError):
            trees._folds(units[:4])

    def test_bins_are_fitted_to_training_only(self):
        train = np.column_stack([np.arange(64), np.ones(64)])
        query = np.array([[-1, -1], [2, 2], [500, 900]])
        a = trees._bins(train, query)
        b = trees._bins(train, np.vstack((query, query.repeat(100, 0))))
        np.testing.assert_array_equal(a, b[: len(a)])
        np.testing.assert_array_equal(a[-3:, 0], [0, 1, 31])
        np.testing.assert_array_equal(a[:, 1], trees.BINS)

    def test_one_step_matches_logistic_newton_leaf(self):
        y = np.repeat([0, 1], 50)
        x = np.column_stack([1 - y, y])
        # The tied split goes to the first column, even for discordant queries.
        pred = trees._path(x, y, np.array([[0, 0], [1, 1]]), (1,))
        change = 0.05 * 25 / (12.5 + 3)
        np.testing.assert_allclose(pred[:, 0], expit([change, -change]))

    def test_leaf_size_and_constant_targets(self):
        y = np.repeat([0, 1], [34, 66])
        x = y[:, None]
        pred = trees._path(x, y, x, (1, 5))
        np.testing.assert_allclose(pred, 0.66)
        constant = trees._path(x, np.zeros_like(y), x, (1, 5))
        self.assertTrue(((constant > 0) & (constant < 1)).all())

    def test_strata_rescaling_and_fixed_singletons(self):
        # Three, two and one sampling units, with unequal participant counts.
        units = np.array(
            [[1, 1], [1, 2], [1, 2], [1, 3], [2, 1], [2, 2], [2, 2], [3, 1]]
        )
        loss = np.arange(16, dtype=float).reshape(8, 2) / 16
        seed = 482
        rng = np.random.default_rng(seed)
        a = rng.multinomial(2, [1 / 3] * 3, size=40) * 1.5
        b = rng.multinomial(1, [0.5, 0.5], size=40) * 2.0
        w = np.column_stack((a[:, [0, 1, 1, 2]], b[:, [0, 1, 1]], np.ones(40)))
        expected = [np.average(loss, axis=0, weights=v) for v in w]
        actual = trees._replicates(units, loss, np.random.default_rng(seed), reps=40)
        np.testing.assert_allclose(actual, expected)

    def test_full_comparison_and_held_out_independence(self):
        rng = np.random.default_rng(104)

        def panel(n):
            # Only the cardiac and cystatin measurements carry signal.
            x = np.zeros((n, 22))
            x[:, 17:20] = rng.normal(size=(n, 3))
            x[:, 21] = np.nan
            event = (x[:, 17] + x[:, 18] > 0).astype(int)
            unit = np.column_stack((np.arange(n) % 5, np.arange(n) % 2))
            return SimpleNamespace(
                x=x, unit=unit, weight=np.ones(n), y=np.repeat(event[:, None], 3, 1)
            )

        panels = [panel(n) for n in (500, 155, 159)]
        panels[2].x[:, 20] = np.nan
        with patch.object(trees, "STAGES", (2, 5, 8)):
            original = trees.analyze(panels)
            json.dumps(original, allow_nan=False)
            for k in ["2001", "2003"]:
                report = original["test"][k]
                self.assertEqual(report["weighted"], report["brier"])
                self.assertEqual("joint_ts" in report["brier"], k == "2001")
                for base in ("routine", "cardiac", "cystatin"):
                    delta = report["contrasts"][f"joint_vs_{base}"]
                    self.assertGreater(delta["gain"], 0)
                    self.assertAlmostEqual(
                        delta["gain"],
                        report["brier"][base] - report["brier"]["joint"],
                    )
            self.assertEqual(
                original["test"]["2001"]["contrasts"]["joint_ts_vs_joint"]["ci"],
                [0.0, 0.0],
            )
            panels[2].y = 1 - panels[2].y
            panels[2].x[:, :20] *= -8
            other = trees.analyze(panels)
            self.assertEqual(other["iterations"], original["iterations"])
            self.assertEqual(other["test"]["2001"], original["test"]["2001"])
            panels[0].x[1, 17] = np.nan
            with self.assertRaises(ValueError):
                trees.analyze(panels)
