"""Time ordering, held-out fits, null forecasts and the endpoint counterexample."""

import json
import unittest
from dataclasses import replace

import numpy as np

from biotwinbench.simulators.telomere_infancy import Infant, slope
from studies.telomere.infancy import demo, evaluate, path, smoothing


class InfancyTests(unittest.TestCase):
    def setUp(self):
        self.m = Infant(-0.2, -0.1, 0.6)
        self.t = np.random.default_rng(321).normal(size=(14, 3))

    def test_slope(self):
        x = np.arange(10.0)
        self.assertAlmostEqual(slope(np.column_stack((x, 3 * x - 1))), 3)
        for bad in [
            np.ones((4, 2)),
            self.t,
            self.t[:2, :2],
            np.array([[1, 2], [3, 4], [np.nan, 6]]),
        ]:
            with self.assertRaises(ValueError):
                slope(bad)

    def test_one_reading(self):
        x = self.t[:, 0]
        y = x.mean() + 0.6 * (x - x.mean())
        np.testing.assert_allclose(self.m.predict(x), y - 0.3)
        np.testing.assert_allclose(self.m.predict(x, until_term=True), y - 0.2)
        np.testing.assert_allclose(self.m.predict(x, after_term=True), y - 0.1)
        np.testing.assert_allclose(replace(self.m, memory=0).predict(x), x.mean() - 0.3)

    def test_two_readings(self):
        a = self.t[:, :2]
        ref = (a[:, 0] - 0.2 + a[:, 1]) / 2
        np.testing.assert_allclose(
            self.m.predict(a, after_term=True), self.m.predict(ref, after_term=True)
        )
        with self.assertRaises(ValueError):
            self.m.predict(a)
        with self.assertRaises(ValueError):
            self.m.predict(a[:, 0], until_term=True, after_term=True)
        with self.assertRaises(ValueError):
            self.m.predict([np.nan])

    def test_path(self):
        y = self.t[:, 2]
        for fraction in np.linspace(0, 1, 101):
            p = path.allocate(y, -0.3, fraction)
            np.testing.assert_array_equal(p[:, 1], y)
            np.testing.assert_allclose(p[:, 0], y + 0.3 * (1 - fraction))
        for f in [-1.0, 1.01, np.nan]:
            with self.assertRaises(ValueError):
                path.allocate(y, -0.3, f)

    def test_frozen(self):
        first, updated, last = path.forecast(self.t, self.m)
        self.t[:, 2] *= 6
        for a, b in zip((first, updated, last), path.forecast(self.t, self.m)):
            np.testing.assert_allclose(a, b)
        self.t[:, 1] += 4
        np.testing.assert_allclose(first, path.forecast(self.t, self.m)[0])

    def test_origin_keeps_baselines(self):
        before = path.forecast(self.t, self.m)[0]
        self.t[-1, 2] = np.nan
        np.testing.assert_allclose(before[:-1], path.forecast(self.t, self.m)[0])
        self.t[-1, 0] += 10
        np.testing.assert_allclose(
            before[:-1] + 0.4 * 10 / len(self.t), path.forecast(self.t, self.m)[0]
        )

    def test_local_holdout(self):
        for q in [False, True]:
            x, y = self.t[:, :2], self.t[:, 2].copy()
            v = evaluate.local(x, y, q)[4]
            y[4] += 900
            self.assertAlmostEqual(evaluate.local(x, y, q)[4], v)

    def test_pair_holdout(self):
        x, y = self.t[:, :2], self.t[:, 2].copy()
        for p in [0.0, 0.1]:
            v = smoothing.refit(x, y, 2, 7, p)
            y[[2, 7]] += 80
            self.assertAlmostEqual(smoothing.refit(x, y, 2, 7, p), v)
            self.assertAlmostEqual(smoothing.refit(x, y, 7, 2, p), -v)

    def test_difference_score(self):
        r = smoothing.study(self.t, 0.6)
        delta = self.t[:, :2].mean(1) * 0.75 - self.t[:, 2]
        self.assertAlmostEqual(r["mse"], 2 * delta.var(ddof=1))
        other = smoothing.study(self.t + [1, 2, 6], 0.6)
        self.assertAlmostEqual(r["mse"], other["mse"])
        for k in r["against"]:
            self.assertAlmostEqual(r["against"][k]["gain"], other["against"][k]["gain"])

    def test_aggregate(self):
        r = json.loads((demo.HERE / "path.json").read_text())["main"]
        self.assertAlmostEqual(
            r["first_error"] + r["later_error"], r["total_error"], places=5
        )
        self.assertEqual(r["n"], 16)
        self.assertLess(r["paths"]["constant"]["mse"], r["paths"]["original"]["mse"])
        self.assertEqual(demo.build(), (demo.HERE / "demo.html").read_text())
        self.assertNotIn("<script src", demo.build())
