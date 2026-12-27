"""Unit tests for telomere_hayflick simulator, direct verifier, and archive replay."""

import unittest

import numpy as np

from biotwinbench.simulators import telomere_hayflick as m
from studies.telomere.hayflick import direct, evaluate, replay, view


class TestHayflick(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(640)

    def test_origin_slope_clips_and_matches_direct(self):
        steps = np.array([3.0, 7.0, 12.0, 18.0])
        changes = -0.0148 * steps + np.array([0.01, -0.005, 0.004, -0.008])
        self.assertAlmostEqual(
            m.origin_slope(steps, changes),
            direct.direct_origin_slope(steps, changes),
            places=12,
        )
        self.assertEqual(m.origin_slope(steps, 0.02 * steps), 0.0)
        with self.assertRaises(ValueError):
            m.origin_slope(steps, changes, weights=np.array([1.0, -0.5, 1.0, 1.0]))

    def test_hayflick_params_fit_and_forecasts(self):
        trajs = [
            {
                "line": "F1",
                "tert": 0,
                "arrested": False,
                "points": [
                    [0.0, 1.0, 2.0, 1.50],
                    [10.0, 3.0, 7.0, 1.38],
                    [30.0, 7.0, 16.0, 1.21],
                ],
            },
            {
                "line": "IMM",
                "tert": 1,
                "arrested": False,
                "points": [
                    [0.0, 1.0, 5.0, 1.10],
                    [20.0, 5.0, 25.0, 1.12],
                    [60.0, 13.0, 65.0, 1.15],
                ],
            },
        ]
        p = m.HayflickParams.fit(trajs)
        self.assertLess(p.beta_div, 0.0)
        self.assertGreater(p.d_max, 10.0)

        ft = np.array([10.0, 40.0, 200.0])
        sat, r0 = p.project_divisions(
            0.0, 10.0, 2.0, 7.0, ft, tert_gate=0, saturate=True
        )
        lin, _ = p.project_divisions(
            0.0, 10.0, 2.0, 7.0, ft, tert_gate=0, saturate=False
        )
        self.assertAlmostEqual(r0, 0.5)
        self.assertAlmostEqual(sat[0], 0.0)
        self.assertLess(sat[2], lin[2])

        tert_proj, _ = p.project_divisions(
            0.0, 10.0, 2.0, 7.0, ft, tert_gate=1, saturate=True
        )
        np.testing.assert_allclose(tert_proj, lin)

        y_tert = p.forecast_from_prefix(
            0.0, 10.0, 2.0, 7.0, 1.5, 1.5, ft, tert_gate=1, denoised=False
        )
        np.testing.assert_allclose(y_tert, np.log(1.5))

        with self.assertRaises(ValueError):
            p.forecast_from_prefix(0.0, 10.0, 2.0, 7.0, 0.0, 1.2, ft)
        with self.assertRaises(ValueError):
            p.project_divisions(10.0, 10.0, 2.0, 7.0, ft)

    def test_ridge_matches_direct_augmented_lstsq(self):
        xt = self.rng.normal(size=(36, 7))
        yt = xt @ np.array([0.3, -0.2, 0.1, -0.15, 0.05, 0.0, 0.1]) + self.rng.normal(
            0.0, 0.08, 36
        )
        xe = self.rng.normal(size=(9, 7))
        w = self.rng.uniform(0.3, 2.0, size=36)
        for pen in m.PENALTIES:
            got = m.ridge_predict(xt, yt, xe, pen, w)
            want = direct.direct_ridge(xt, yt, xe, pen, w)
            np.testing.assert_allclose(got, want, atol=1e-10)

    def test_three_term_identity_exact(self):
        y0 = 2.4
        beta = -0.015
        dd_true = np.array([4.0, 9.0, 13.0])
        dd_hat = np.array([7.5, 15.0, 22.0])
        yk = np.array([2.25, 2.05, 1.92])
        y_star = y0 + beta * dd_true
        y_hat = y0 + beta * dd_hat
        e_div = beta * (dd_hat - dd_true)
        e_rate = y_star - yk
        lhs = float(np.mean((y_hat - yk) ** 2))
        rhs = float(
            np.mean(e_div**2) + np.mean(e_rate**2) + 2.0 * np.mean(e_div * e_rate)
        )
        self.assertAlmostEqual(lhs, rhs, places=15)

    def test_omission_must_strictly_improve(self):
        us = replay.check()["results"]["usa_sturm"]
        values = us["single_line_omission_min"]
        self.assertEqual(values["hayflick_ungated"], 0)
        self.assertFalse(evaluate.usa_passes(us))
        values["hayflick_ungated"] = 1e-6
        self.assertTrue(evaluate.usa_passes(us))
        for k in values:
            old = values[k]
            values[k] = 0
            self.assertFalse(evaluate.usa_passes(us))
            values[k] = old

    def test_view_and_replay_archives(self):
        with self.assertRaises(ValueError):
            view.coords([10.0, 20.0, 30.0])
        saved = replay.check()
        self.assertFalse(saved["results"]["passes"])
        self.assertFalse(saved["results"]["usa_sturm"]["passes"])
        self.assertTrue(saved["results"]["two_country_known_divisions"]["passes"])


if __name__ == "__main__":
    unittest.main()
