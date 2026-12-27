"""Timing and leakage checks on synthetic histories and aggregate-only archives."""

import io
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_series as m
from studies.telomere.series import check_order as standalone
from studies.telomere.series import evaluate, order, predict, replay, sources, target


class SeriesTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(215)
        self.y = rng.normal(size=(60, 4))
        self.x = rng.normal(size=(60, 3))
        self.t = np.arange(4) + rng.uniform(50, 70, (60, 1))
        self.g = np.repeat(np.arange(30), 2)
        self.w = np.ones((1, len(self.g)))

    def test_equal_intervals(self):
        v = standalone.check([([1, 2, 3, 4], a.tolist()) for a in self.y], verify=True)
        self.assertAlmostEqual(v["shared"]["shuffle_gain_pct"], 23.79)
        self.assertAlmostEqual(v["separate"]["shuffle_gain_pct"], -15.21)
        self.assertAlmostEqual(m.timing(np.diff(self.t, axis=1), self.w)[0], -0.5)

    def test_arbitrary_intervals_same_permutation_result(self):
        t = np.cumsum(abs(self.y) + 0.25, axis=1)
        for gap, v in zip(t, self.y, strict=True):
            np.testing.assert_allclose(
                standalone.moments(gap, v),
                standalone.enumerate_orders(gap, v),
                atol=1e-10,
            )
        with self.assertRaises(ValueError):
            standalone.gaps([1, 2, 2, 4])

    def test_shuffle_ignores_original_order(self):
        t = [1, 3, 4, 8]
        v = standalone.check([(t, a.tolist()) for a in self.y])
        w = standalone.check([(t, a[::-1].tolist()) for a in self.y])
        self.assertEqual(v, w)

    def test_invalid_csv(self):
        h = ",".join(standalone.FIELDS) + "\n"
        for raw in [
            "",
            h,
            h + "1,2,3,4,5,6,7,8\n",
            h + "1,2,3,4,5,6,7,nan\n",
            h + "x,y,z,0,1,2,3,4\n",
        ]:
            with self.assertRaises(ValueError):
                standalone.check(standalone.records(io.StringIO(raw)))

    def test_counts_and_ties(self):
        for data in [
            [([1, 2, 3, 4], [1] * 4)] * 12,
            [([1, 2, 3, 4], [1, 2, 3, 4])] * 9,
        ]:
            with self.assertRaises(ValueError):
                standalone.check(data)
        with self.assertRaises(ValueError):
            m.timing(np.zeros((3, 2)), np.ones(3))

    def test_age_correlation(self):
        w = evaluate.weights(self.g, 3, 31)
        z = m.age_correlation(self.t[:, 0] - 62, self.y, w)
        for i, row in enumerate(w):
            idx = np.repeat(np.arange(len(self.g)), row.astype(int))
            a = self.t[idx, 0]
            x = np.c_[a, np.ones(len(a))]
            values = self.y[idx]
            residual = values - x @ np.linalg.pinv(x) @ values
            np.testing.assert_allclose(z[i], np.corrcoef(residual.T)[0, 1:], atol=1e-10)

    def test_slope_identity(self):
        slope = self.x[:, 0]
        y = slope[:, None] * self.t
        b, d = m.paired_moments(self.t, y, self.w)
        self.assertAlmostEqual(b[0], slope.var())
        self.assertAlmostEqual(d[0], 0.0)

    def test_family_partition(self):
        z = predict.fold(self.g, 44)
        self.assertEqual(set(z), set(range(5)))
        np.testing.assert_array_equal(z[0::2], z[1::2])
        w = evaluate.weights(self.g, 199, 123)
        np.testing.assert_array_equal(w[:, ::2], w[:, 1::2])

    def test_final_measurement_has_no_path_to_inputs(self):
        y = self.y.copy()

        def features():
            a, b = target.build(self.t, self.t, self.g % 2, y)
            return np.column_stack([*a.values(), *b.values()])

        x = features()
        y[:, 3] = np.nan
        np.testing.assert_array_equal(x, features())
        self.assertTrue(np.isfinite(features()).all())

    def test_timing_horizon(self):
        z = self.t.copy()
        z[:, 3] += 77
        np.testing.assert_array_equal(
            m.block(self.t, self.g, self.t, 3), m.block(z, self.g, z, 3)
        )

    def test_training_only(self):
        w = self.w.copy()
        w[:, ::3] = 0
        f = predict.fold(self.g, 12)
        y = self.y[:, 0].copy()
        b = predict.fit(self.x, y, w, f)
        y[::3] += 10
        np.testing.assert_allclose(b, predict.fit(self.x, y, w, f))

    def test_weighted_fit(self):
        w = evaluate.weights(self.g, 4, 321)
        z = predict.fit_path(self.x, self.y[:, 0], w)
        for i, row in enumerate(w):
            idx = np.repeat(np.arange(len(row)), row.astype(int))
            predicted = order.solve(self.x[idx], self.y[idx, :1], self.x)
            np.testing.assert_allclose(
                np.c_[np.ones(len(row)), self.x] @ z[i], predicted[:, :, 0], atol=1e-10
            )

    def test_two_implementations(self):
        families = np.unique(self.g)
        p = (np.arange(60), self.g, self.t, self.t, self.g % 2, self.y)
        d = target.compute(p, families, self.w, 5890)
        rng = np.random.default_rng(333)
        q = order.permutation(p, families, rng.random((2, 60, 4)).argsort(axis=2))
        np.testing.assert_allclose(
            q[:, 0], [d["first_base"][0], d["middle_base"][0]], atol=1e-9
        )

    def test_cache_guard(self):
        with self.assertRaises(ValueError):
            sources.read(Path(__file__).parent)
        with self.assertRaises(ValueError):
            order.rancho(Path(__file__).parent, False)

    def test_archive(self):
        a = replay.check()
        self.assertFalse(a["forecasts"]["linked_separate"]["meets"])
        for k in ("sweden", "california"):
            self.assertEqual(
                [v["positive"] for v in a["order"][k]["average"]], [0, 199]
            )
