"""Synthetic leakage, unit of analysis, method and archive checks. No network."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_tail import (
    PENALTIES,
    features,
    forecast,
    measurements,
    path,
    ranks,
    refit,
)
from studies.telomere.endmap import bridge, crossing, imaging, tail
from studies.telomere.endmap.sources import HERE


class TailCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(93)
        self.s = measurements(rng.lognormal(size=(5, 4, 8, 10)))
        self.x = features(self.s, np.arange(8) / 8)
        self.y = ranks(rng.random((5, 4, 8)))
        self.ids = np.arange(8)

    def test_rank_and_invalid(self):
        np.testing.assert_allclose(ranks([4, 1, 1, 2]), [0.875, 0.25, 0.25, 0.625])
        with self.assertRaises(ValueError):
            ranks([1, np.nan])
        with self.assertRaises(ValueError):
            features(self.s, [1, 2])
        with self.assertRaises(ValueError):
            refit(self.x, self.y[:-1], "full")

    def test_equivalent_solver(self):
        z = self.x.reshape(-1, 6)
        a = (z - z.mean(0)) / z.std(0)
        y = self.y.ravel() - 0.5
        for k, p in enumerate(PENALTIES):
            w = np.linalg.solve(a.T @ a + len(y) * p * np.eye(6), a.T @ y)
            direct = np.clip(0.5 + a @ w, 0, 1)
            np.testing.assert_allclose(
                path(self.x, self.y, "full").predict(self.x)[..., k].ravel(),
                direct,
                atol=1e-10,
            )

    def test_donor_never_in_fits(self):
        exp = tail.fit_donors(self.x, self.y, self.s, self.ids, 2)
        self.y[2] = np.nan
        actual = tail.fit_donors(self.x, self.y, self.s, self.ids, 2)
        for k in exp:
            np.testing.assert_array_equal(actual[k], exp[k])

    def test_drop_features(self):
        for k in ("base", "spread", "arms"):
            a = refit(self.x, self.y, k)
            x = self.x.copy()
            x[..., 5] = np.random.default_rng(90).random(x.shape[:-1])
            np.testing.assert_array_equal(
                a.predict(self.x), refit(x, self.y, k).predict(x)
            )

    def test_swap(self):
        fit = refit(self.x, self.y, "full")
        out = forecast({"full": fit}, self.x, self.s, self.ids)
        x = self.x.copy()
        x[..., 5] = self.x[..., self.ids ^ 1, 5]
        np.testing.assert_allclose(out["swap"], fit.predict(x)[..., 0])
        with self.assertRaises(ValueError):
            forecast({"full": fit}, x, self.s, np.zeros(8))

    def test_internal_read_halves(self):
        from unittest.mock import patch

        a = np.broadcast_to(np.arange(20), (4, 8, 20)).copy()
        a[:, :, 10:] += np.arange(8)[:, None]

        def run(values):
            with patch.object(tail, "thin", lambda row, _, __: row[None, :]):
                return tail.panel(values, self.x[0, 0, :, :2], self.ids, None)

        x, y, *_ = run(a)
        a[:, :, 10:] = a[:, ::-1, 10:].copy()
        x2, y2, *_ = run(a)
        np.testing.assert_array_equal(x, x2)
        self.assertFalse(np.array_equal(y, y2))

    def test_repeated_splits_never_count_as_donors(self):
        d = tail.internal(self.x, self.y, self.s, self.ids)
        self.assertEqual(d["units"], 5)
        f = {
            k: refit(self.x, self.y, k)
            for k in ("base", "spread", "map", "full", "full2", "base2")
        }
        vals = np.concatenate([np.ones((5, 8, 1)), self.s[:, 0]], axis=-1)
        stats = tail.external(f, vals, self.x[0, 0, :, :2], self.ids)
        self.assertEqual(stats["units"], 4)
        self.assertEqual(len(stats["visits"]), 4)
        self.assertEqual(stats["visits"][0]["units"], 4)

    def test_imaging_chromosome_holdout(self):
        ids = np.arange(10)
        rng = np.random.default_rng(24)
        a = rng.normal(size=(10, 3))
        y, b, c = rng.normal(size=(3, 10))
        _, pred = bridge.prediction(a, ids, y, b, c)
        y[:2] = [88, -101]
        _, new = bridge.prediction(a, ids, y, b, c)
        for k, v in pred.items():
            np.testing.assert_allclose(v[:2], new[k][:2])

    def test_matched_contrast(self):
        y = np.arange(8)
        c = bridge.contrast(y, ranks(y), y, y)
        self.assertEqual(c["wise"]["correct"], 4)
        self.assertEqual(c["permutation"], 1 / 16)

    def test_imaging_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "PMC3114248-table1.json").write_text("[]")
            with self.assertRaises(ValueError):
                imaging.tissue(dest, False)
        self.assertEqual(
            imaging.table("<table><tr><td><b> 1 </b></td></tr></table>"), b'[["1"]]'
        )

    def test_comparison_preserves_failed_checks(self):
        d = json.loads((HERE / "tail.json").read_text())
        self.assertEqual(
            tail.gates(d["results"]), {"added_map": False, "individual": False}
        )
        self.assertFalse(json.loads((HERE / "bridge.json").read_text())["passed"])
        self.assertTrue(
            json.loads((HERE / "imaging.json").read_text())["results"]["healthy"][
                "passed"
            ]
        )
        self.assertFalse(
            any(
                json.loads((HERE / "origin.json").read_text())["results"]["all"][
                    "passed"
                ].values()
            )
        )
        self.assertEqual(crossing.build(), (HERE / "crossing.html").read_text())
