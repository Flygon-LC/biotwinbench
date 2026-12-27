"""In-memory leakage, transfer and retrospective forecast audit checks."""

import json
import unittest

import numpy as np

from biotwinbench.simulators.telomere_metabolism import (
    Forecaster,
    calibrate,
    prepare,
    separate,
)
from studies.telomere.metabolism.archive import HERE, account, static_fit
from studies.telomere.metabolism.demo import render
from studies.telomere.metabolism.drift import compare, masked_maps
from studies.telomere.metabolism.evaluate import comparison
from studies.telomere.metabolism.offline import verify_points
from studies.telomere.metabolism.paired import aggregate, vectors
from studies.telomere.metabolism.stanford import window


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(307)
        self.x = self.rng.normal(size=(75, 8))
        self.y = self.x[:, :6] + 0.2 * self.rng.normal(size=(75, 6))

    def test_change_and_level_use_same_scale(self):
        z, d = prepare(self.x, self.y, False)
        a, b = prepare(self.x, self.y, True)
        np.testing.assert_allclose(a, z)
        np.testing.assert_allclose(z[:, :6] + d, b)
        np.testing.assert_allclose(prepare(self.x * 2 + 1, self.y * 2 + 1, True)[1], b)

    def test_hidden_inputs_ignored(self):
        f = Forecaster(self.x, self.y, True)
        for quad in (True, False):
            with self.assertRaises(ValueError):
                f.model(2, (2, 3), quad)
            m = f.model(2, (1, 3), quad)
            z = f.z.copy()
            z[:, 2] = self.rng.normal(size=len(z))
            np.testing.assert_array_equal(m.project(z), m.project(f.z))

    def test_invalid_baseline(self):
        for data in (self.x[:, :5], np.ones_like(self.x), self.x * np.nan):
            with self.assertRaises(ValueError):
                calibrate(data)

    def test_training_folds(self):
        m = Forecaster(self.x, self.y, False)
        for a, _, v, _ in m.folds:
            np.testing.assert_allclose(a.mean(0), 0, atol=1e-12)
            np.testing.assert_allclose(a.std(0), 1)
            self.assertEqual(len(a) + len(v), len(self.x))
            self.assertFalse(np.allclose(v.mean(0), 0))

    def test_window_prioritizes_spacing_then_earliest(self):
        self.assertEqual(window([0, 138, 180, 360, 540, 720]), (0, 180, 360, 540))
        self.assertIsNone(window([0, 89, 180, 360]))

    def test_static_ignores_all_future_and_own_history(self):
        x = np.c_[np.ones(75), self.x, self.y[:, :4], self.y[:, 2:]]
        m = x.T @ x / 75
        a, b, c = masked_maps(m, 4)
        x[:, 9:] += 300
        u, v, _ = masked_maps(x.T @ x / 75, 4)
        np.testing.assert_array_equal(a, u)
        np.testing.assert_allclose(v[:, 0] - b[:, 0], 300)
        for j in range(8):
            for d in [a, b, c]:
                self.assertFalse(np.any(d[j, 1 + j % 4 :: 4]))
                np.testing.assert_allclose(a[j], a[j % 4])

    def test_static_matches_independent_fit(self):
        x = np.c_[np.ones(75), self.x]
        coef = static_fit(x.T @ x / 75, 4)
        a = x[:, [0, 1, 2, 4, 5, 6, 8]]
        manual = np.linalg.lstsq(
            np.vstack([a, np.sqrt(0.1 * 75) * np.eye(7)[1:]]),
            np.r_[x[:, 7], np.zeros(6)],
            rcond=None,
        )[0]
        np.testing.assert_allclose(a @ manual, x @ coef[2])

    def test_point_identity(self):
        m = self.x.T @ self.x / len(self.x)
        v = np.eye(8)
        score, gain, start, change = account(m, *v[:5])
        self.assertAlmostEqual(gain, start + change)
        parts = separate(*[self.x[:, i] for i in [3, 4, 0, 1]])
        self.assertAlmostEqual(
            change / start, parts["change"].mean() / parts["starting"].mean()
        )
        self.assertGreater(score, 0)

    def test_mean_drift_does_not_improve_centered_score(self):
        e = self.x[:, :3]
        p, _ = compare(
            {"reference": e, "ridge": e, "group": e + 3},
            np.ones((4, 75)),
            ["a", "b", "c"],
        )
        np.testing.assert_allclose(p["centered"]["ridge"], p["centered"]["group"])
        self.assertLess(p["observed"]["group"][0], 50)

    def test_panel_omission_renormalizes(self):
        g = {
            s: {"x": int(s == "trajectory")}
            for s in ("trajectory", "vitals", "mobility", "systems")
        }
        self.assertEqual(aggregate(g)["x"], 25 / 80)
        self.assertEqual(aggregate(g, "trajectory")["x"], 0)

    def test_history_only_normalization(self):
        rows = self.x.reshape(-1, 4, 2)
        a = rows[:, :2].reshape(-1, 2)
        x = np.c_[np.ones(75), ((rows - a.mean(0)) / a.std(0)).reshape(-1, 8)]
        m = x.T @ x / 75
        np.testing.assert_allclose(vectors(rows, m), x)
        with self.assertRaises(ValueError):
            vectors(rows, np.eye(9))

    def test_channels_are_equally_weighted(self):
        a = np.array([[3.0, 40.0]] * 4)
        b = np.array([[4.0, 80.0]] * 4)
        self.assertAlmostEqual(comparison(a, b, np.eye(4))["gain"], 37.5)

    def test_replay(self):
        verify_points()
        self.assertEqual(render(), (HERE / "demo.html").read_text())
        self.assertNotIn("%%", render())
        self.assertNotIn("<script", render())
        self.assertFalse(
            any(json.loads((HERE / "drift.json").read_text())["passes"].values())
        )
