"""Unit tests for telomere_gate simulator, direct solver, and archive replay."""

import unittest

import numpy as np

from biotwinbench.simulators import telomere_gate as m
from studies.telomere.gate import direct, replay, view


class TestGate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(630)

    def test_fit_rate_clips_positive_and_matches_direct(self):
        c = np.array([2.0, 5.0, 10.0, 20.0])
        y = -0.015 * c + np.array([0.01, -0.01, 0.005, -0.005])
        self.assertAlmostEqual(
            m.fit_rate(c, y), direct.direct_origin_slope(c, y), places=12
        )
        self.assertEqual(m.fit_rate(c, 0.05 * c), 0.0)
        with self.assertRaises(ValueError):
            m.fit_rate(c, y, weights=np.array([1.0, -1.0, 1.0, 1.0]))

    def test_project_divisions_and_hayflick_saturation(self):
        ft = np.array([10.0, 50.0, 250.0])
        lin, r = m.project_divisions(0.0, 10.0, 5.0, 10.0, ft, arrested=False)
        self.assertAlmostEqual(r, 0.5)
        np.testing.assert_allclose(lin, [0.0, 20.0, 120.0])

        arr, r_arr = m.project_divisions(0.0, 10.0, 5.0, 10.0, ft, arrested=True)
        self.assertEqual(r_arr, 0.0)
        np.testing.assert_allclose(arr, [0.0, 0.0, 0.0])

        hay, _ = m.project_hayflick(0.0, 10.0, 5.0, 10.0, ft, d_max=50.0, tert_gate=0)
        self.assertAlmostEqual(hay[0], 0.0)
        self.assertLess(hay[1], lin[1])
        self.assertLess(hay[2], 40.0)
        self.assertGreater(hay[2], 35.0)

        hay_tert, _ = m.project_hayflick(
            0.0, 10.0, 5.0, 10.0, ft, d_max=50.0, tert_gate=1
        )
        np.testing.assert_allclose(hay_tert, lin)

        with self.assertRaises(ValueError):
            m.project_divisions(10.0, 10.0, 5.0, 6.0, ft)
        with self.assertRaises(ValueError):
            m.project_divisions(0.0, 10.0, 5.0, 6.0, np.array([9.0]))

    def test_forecast_trajectory_gate_and_anchor(self):
        steps = np.array([5.0, 15.0])
        p_neg = m.forecast_trajectory(
            6.0, 5.8, 10.0, steps, rate=-0.02, tert_gate=0, denoised=True
        )
        np.testing.assert_allclose(p_neg, [5.8 - 0.1, 5.8 - 0.3])
        p_pos = m.forecast_trajectory(
            6.0, 5.8, 10.0, steps, rate=-0.02, tert_gate=1, denoised=True
        )
        np.testing.assert_allclose(p_pos, [5.9, 5.9])
        p_single = m.forecast_trajectory(
            6.0, 5.8, 10.0, steps, rate=-0.02, tert_gate=1, denoised=False
        )
        np.testing.assert_allclose(p_single, [5.8, 5.8])

    def test_ridge_matches_augmented_least_squares(self):
        xt = self.rng.normal(size=(30, 5))
        yt = xt @ np.array([0.4, -0.3, 0.1, 0.0, 0.2]) + self.rng.normal(0, 0.1, 30)
        xe = self.rng.normal(size=(8, 5))
        w = self.rng.uniform(0.5, 2.5, size=30)
        for pen in (0.01, 1.0, 25.0):
            got = m.ridge_fit_predict(xt, yt, xe, pen, w)
            want = direct.direct_ridge(xt, yt, xe, pen, w)
            np.testing.assert_allclose(got, want, atol=1e-10)

    def test_view_bounds_and_archive(self):
        with self.assertRaises(ValueError):
            view.coords([5.0, 10.0, 20.0])
        saved = replay.check()
        self.assertFalse(saved["results"]["passes"])


if __name__ == "__main__":
    unittest.main()
