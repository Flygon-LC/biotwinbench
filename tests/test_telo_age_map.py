"""No source data required."""

from hashlib import sha256
from itertools import product
from unittest import TestCase

import numpy as np

from biotwinbench.simulators.telomere_age_map import (
    PENALTIES,
    fit,
    fractional,
    predict,
    shuffles,
)
from studies.telomere.age_map import audit, demo, evaluate, pairs, stress


class AgeMap(TestCase):
    def setUp(self):
        self.c = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5])
        self.x = np.array([1, 2, 7, 4, 3, 2, 5, 1, 4.0])
        self.y = np.array([1, 1, 4, 3, 2, 3, 5, 2, 5.0])
        self.a = np.c_[np.arange(9) % 2, np.arange(9) + 1, self.c]

    def test_proportional(self):
        np.testing.assert_allclose(fractional(self.x, 2 * self.x, self.c), 2 * self.x)
        expected = [
            l * self.y[self.c != k].sum() / self.x[self.c != k].sum()
            for l, k in zip(self.x, self.c, strict=True)
        ]
        np.testing.assert_allclose(fractional(self.x * 8, self.y, self.c), expected)

    def test_invalid(self):
        for x in (self.x[:-1], self.x * 0, [np.inf] * 9, [np.nan] * 9):
            with self.assertRaises(ValueError):
                fractional(x, self.y, self.c)
        with self.assertRaises(ValueError):
            fractional(self.x, self.y, self.c * 0)

    def test_outer_exclusion_including_tuning(self):
        def forecasts(y):
            return predict(self.c, self.x, self.a, self.a[:, :2], y)

        first = forecasts(self.y)
        perturbed = forecasts(self.y + 10000 * (self.c == 2))
        self.assertEqual(len(first), 11)
        for k in first:
            np.testing.assert_allclose(first[k][2:4], perturbed[k][2:4])

    def test_ridge_normal_equations(self):
        m = self.c != 1
        x = self.a.astype(float)
        z = (x - x[m].mean(0)) / x[m].std(0)
        truth = self.y[m]
        b = fit(x, self.y, m, False)
        for j, p in enumerate(PENALTIES):
            w = np.linalg.solve(
                z[m].T @ z[m] + np.eye(3) * m.sum() * p, z[m].T @ (truth - truth.mean())
            )
            np.testing.assert_allclose(b[:, j], truth.mean() + z @ w)

    def test_exchange(self):
        perm = shuffles(self.x, self.a, 20)
        for side in (0, 1):
            m = self.a[:, 0] == side
            big = self.a[:, 1] > np.median(self.a[m, 1])
            for s in (big, ~big):
                for row in perm:
                    np.testing.assert_array_equal(
                        np.sort(row[m & s]), np.sort(self.x[m & s])
                    )

    def test_exact_swap_distribution(self):
        out = pairs.swaps(self.x, self.y, self.c)
        loss = []
        for rev in product([False, True], repeat=4):
            x = self.x.copy()
            for i, k in enumerate(rev):
                if k:
                    x[i * 2 : i * 2 + 2] = x[i * 2 : i * 2 + 2][::-1]
            loss.append(np.sum((fractional(x, self.y, self.c) - self.y) ** 2))
        self.assertEqual(out["assignments"], 16)
        self.assertEqual(out["as_good"], sum(t <= loss[0] + 1e-10 for t in loss))

    def test_cluster(self):
        w = evaluate.weights(self.c)
        np.testing.assert_array_equal(w[:, 0:8:2], w[:, 1:8:2])
        self.assertTrue(np.all(w[:, ::2].sum(1) == 5))

    def test_archived(self):
        for module, key, doc in [
            (evaluate, "results", "PLAN"),
            (stress, "stress", "STRESS"),
            (pairs, "pairs", "PAIR"),
        ]:
            self.assertEqual(
                sha256((demo.HERE / (doc + ".md")).read_bytes()).hexdigest(),
                module.PLAN,
            )
            self.assertEqual(demo.read(key)["plan"], module.PLAN)
        a = demo.read("results")["primary"]
        self.assertTrue(a["information"])
        self.assertFalse(a["coverage"])
        self.assertFalse(a["advantage"])
        plot = np.array(list(demo.read("pairs")["plot"].values()))
        self.assertEqual(plot.shape, (39, 5))
        for j, k in enumerate(("fractional", "anatomy2", "line", "mean"), 1):
            self.assertAlmostEqual(
                a["rmse"][k], np.sqrt(np.mean((plot[:, j] - plot[:, 0]) ** 2)), places=4
            )
        self.assertLess(
            demo.read("stress")["reverse"]["difference"]["aou"]["range"][1], 0
        )

    def test_source_audit(self):
        a = demo.read("audit")
        self.assertEqual(len(set(audit.ORDER)), 39)
        self.assertEqual([a["by_end"][k]["n"] for k in audit.ORDER], audit.COUNTS)
        self.assertAlmostEqual(audit.critical(380), 1.966227, places=5)
        self.assertEqual(a["identical_unadjusted_triples"], 39)
        self.assertEqual(a["figure_within_0.002"], 39)

    def test_html(self):
        self.assertEqual((demo.HERE / "demo.html").read_text(), demo.render())


class TimeTests(TestCase):
    def test_only_previous(self):
        from biotwinbench.simulators.telomere_age_map import time_forecasts

        t = np.array([1, 2, 4.0])
        x = np.array([1, 3, 5])
        y = 100 - t[:, None] * x
        pred = time_forecasts(y, t, [5, 9], {"profile": x})
        np.testing.assert_allclose(pred["own"], [[1, 3, 5], [5, 15, 25]])
        np.testing.assert_allclose(pred["profile"], pred["own"])
        np.testing.assert_allclose(pred["uniform"], [[3] * 3, [15] * 3])
        with self.assertRaises(ValueError):
            time_forecasts(y, t, [4], {})
        with self.assertRaises(ValueError):
            time_forecasts(y, t, [5], {"uniform": x})

    def test_series(self):
        from studies.telomere.age_map.timecourse import PLAN

        self.assertEqual(PLAN, sha256((demo.HERE / "TIME.md").read_bytes()).hexdigest())
        r = demo.read("timecourse")
        self.assertEqual(PLAN, r["plan"])
        self.assertEqual(r["shared"]["ends"], r["optical"]["ends"])
        for method in ("child", "age"):
            self.assertLess(r["mean"][method]["range"][0], 0)
            self.assertGreater(r["mean"][method]["range"][1], 0)
        self.assertLess(r["median"]["local"]["horizons"][0], 0)
