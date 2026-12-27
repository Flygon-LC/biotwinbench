"""Synthetic audits and published summary checks for the two tracking studies."""

import json
import unittest
from itertools import permutations

import numpy as np

from biotwinbench.simulators.telomere_tracking import (
    PENALTIES,
    curve,
    fixed_forecast,
    precision_factor,
    predict_guarded,
    refit,
    ridge,
    shared,
    tissue_fit,
    tune,
)
from studies.telomere.tracking import demo
from studies.telomere.tracking.evaluate import HERE, low
from studies.telomere.tracking.stress import all_fits, assignments


class Tracking(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(314)
        self.x = rng.normal(size=(8, 2))
        self.x[:2, 0] = self.x[4:6, 1] = self.x[6:, :] = np.nan
        self.z = rng.normal(size=(8, 3))
        self.y = rng.normal(size=8)

    def test_trajectory(self):
        baseline = np.arange(5.0)
        fit = np.array([[0, 1], [1, 1.5], [2, 2.0]])
        shift = curve(11.2, 10.0, -126)
        self.assertAlmostEqual(shift, np.log(9.874 / 10.9))
        np.testing.assert_allclose(
            fixed_forecast(baseline, fit, shift), 1 + baseline / 2 + shift
        )

    def test_nested(self):
        # A separate scalar normal-equation implementation with fresh imputation.
        x = np.c_[self.z, self.x, np.ones(8)]

        def fitted(train, test, penalty, quad):
            a = x[train]
            mean = np.nanmean(a, axis=0)
            b = np.nan_to_num(x - mean)
            z = b / np.where(b[train].std(0) > 1e-10, b[train].std(0), 1.0)
            if quad:
                i, j = np.triu_indices(z.shape[1])
                z = np.c_[z, z[:, i] * z[:, j]]
            z -= z[train].mean(0)
            a = z[train]
            beta = np.linalg.solve(
                a.T @ a + len(train) * penalty * np.eye(a.shape[1]), a.T @ self.y[train]
            )
            return self.y[train].mean() + z[test] @ beta

        train = np.arange(1, 8)
        for q in (False, True):
            loss = [
                sum(
                    (self.y[h] - fitted(train[train != h], h, p, q)) ** 2 for h in train
                )
                for p in PENALTIES
            ]
            p = PENALTIES[np.argmin(loss)]
            self.assertEqual(tune(x, self.y, 0, q), p)
            self.assertAlmostEqual(refit(x, self.y, 0, q), fitted(train, 0, p, q))

    def test_no_held_out_response(self):
        z, x, y = self.z, self.x, self.y
        alt = y.copy()
        alt[2] += 1e5
        for tuned in (True, False):
            np.testing.assert_allclose(
                predict_guarded(z, x, y, 2, 0.18, tuned=tuned),
                predict_guarded(z, x, alt, 2, 0.18, tuned=tuned),
            )
        self.assertEqual(
            tissue_fit(z, x, y, 2, 0.18)[0], tissue_fit(z, x, alt, 2, 0.18)[0]
        )

    def test_missing(self):
        z, x, y = self.z, self.x, self.y
        values = predict_guarded(z, x, y, 7, 0.2, tuned=True)
        np.testing.assert_allclose(values, refit(np.c_[z, np.isfinite(x)], y, 7, False))
        np.testing.assert_allclose(
            shared(np.array([[1, np.nan], [1, 1], [np.nan, np.nan]]), 0.25),
            [0.25, 0.4, 0],
        )

    def test_extreme_input(self):
        x = self.x.copy()
        x[0, 1] = 1e6
        base, raw, scaled, bounded = predict_guarded(self.z, x, self.y, 0, 0.3)
        train = np.arange(1, 8)
        a = np.c_[self.z, np.isfinite(x)]
        s = (
            (ridge(a[train], self.y[train], a[train], [0.1])[:, 0] - self.y[train]) ** 2
        ).mean() ** 0.5
        self.assertAlmostEqual(bounded - base, 0.6 * s)
        self.assertGreater(raw, scaled)
        self.assertGreater(scaled, bounded)

    def test_smoother(self):
        train = np.arange(5) != 0
        h = np.full((5, 4), 0.25)
        self.assertAlmostEqual(precision_factor(h, train, 0), np.sqrt(3 / 5))
        with self.assertRaises(ValueError):
            precision_factor(h, train, 1)

    def test_assignments(self):
        x = self.x
        order, groups = assignments(x)
        self.assertEqual(order.shape, (8, 8))
        np.testing.assert_array_equal(order[0], np.arange(8))
        self.assertEqual(len(set(map(tuple, order))), 8)
        for g in groups:
            self.assertEqual(set(map(tuple, order[:, g])), set(permutations(g)))
        for o in order:
            np.testing.assert_array_equal(np.isfinite(x[o]), np.isfinite(x))
            np.testing.assert_array_equal(o[6:], [6, 7])

    def test_permutation_refits(self):
        z, x, y = self.z, self.x, self.y
        order, _ = assignments(x)
        exact = np.array(
            [[predict_guarded(z, x[o], y, j, 0.17) for j in range(8)] for o in order]
        )
        for i, k in enumerate((None, "scaled", "bounded"), 1):
            base, pred = all_fits(z, x, y, 0.17, order, guard=k)
            np.testing.assert_allclose(pred, exact[:, :, i], atol=1e-10)
            np.testing.assert_allclose(base, exact[0, :, 0], atol=1e-10)

    def test_ties(self):
        np.testing.assert_allclose(
            low(np.array([2, 4, 1, 5, 2, 2, 7, 8.0])),
            [1 / 3, 0, 1, 0, 1 / 3, 1 / 3, 0, 0],
        )

    def test_primary(self):
        r = json.loads((HERE / "results.json").read_text())
        self.assertEqual(
            r["dutch"]["passed"],
            {"timing": True, "tracking": False, "superiority": False},
        )
        for k in ("blood", "cortex", "two"):
            self.assertFalse(any(r[k]["passed"].values()))

    def test_guard(self):
        p, t = demo.read("precision"), demo.read("tuning")
        for a in (p, t):
            pair = a["blood"]["pairs"]
            self.assertGreater(pair["raw"]["nonpositive"], 0)
            self.assertEqual(pair["scaled"]["nonpositive"], 0)
            self.assertLess(a["blood"]["refits"]["scaled_vs_joint"]["paired"][0], 0)
        self.assertEqual(p["passed"]["scaled"], {"guard": True, "reverse": False})
        for k in ("blood", "cortex", "two"):
            self.assertEqual(
                t[k]["scores"]["base"], demo.read("results")[k]["scores"]["local"]
            )

    def test_local_explorer(self):
        page = demo.render()
        self.assertEqual(page, (HERE / "demo.html").read_text())
        self.assertNotIn("<script", page)
        self.assertEqual(page.count("<circle "), 4 * 276)


class SampleIdentity(unittest.TestCase):
    def setUp(self):
        self.g = np.repeat(np.arange(5), 4)
        self.z = np.random.default_rng(31).normal(size=(20, 2))
        self.x = np.random.default_rng(124).normal(size=20)
        self.y = 0.6 * self.x + np.random.default_rng(948).normal(size=20)

    def test_unseen_batch(self):
        from studies.telomere.tracking.split import split_fit

        y = self.y.copy()
        y[self.g == 2] = np.nan
        first, m = split_fit(self.z, self.x, self.y, self.g, 2, 0.17)
        second, other = split_fit(self.z, self.x, y, self.g, 2, 0.17)
        for key in first:
            np.testing.assert_allclose(first[key], second[key])
            self.assertTrue(np.isfinite(first[key]).all())
        np.testing.assert_allclose(m, other)
        np.testing.assert_allclose(m.diagonal(), first["joint"])

    def test_no_self_or_family_substitution(self):
        from studies.telomere.tracking.swap import contributions

        m = np.array([[2, 100, 3], [100, 1, 5], [1, 3, 0]])
        values = contributions(np.zeros(3), m, np.zeros(3), np.array([1, 1, 2]))
        np.testing.assert_allclose(values, [[0, 4, 9], [0, 1, 25], [0, 0, 5]])

    def test_overlap_fails_closed(self):
        from studies.telomere.tracking.batch import panel
        from studies.telomere.tracking.swap import score

        with self.assertRaises(ValueError):
            score(self.z, self.x, self.y, self.g, np.zeros(20))
        with self.assertRaises(ValueError):
            panel(self.z, self.x, self.y, self.g, np.zeros(20), 0.17)

    def test_matrix_swaps_source_only(self):
        from studies.telomere.tracking.batch import fit, joint_matrix

        g = self.g
        matrix = joint_matrix(self.z, self.x, self.y, g, 2)
        for j in range(4):
            x = self.x.copy()
            x[g == 2] = x[g == 2][j]
            expected = fit(np.c_[self.z, x], self.y, g, 2, False)
            np.testing.assert_allclose(matrix[:, j], expected)

    def test_archives_and_labels(self):
        from studies.telomere.tracking.identity import render

        d = demo.read("swap")
        for source in ("RGc", "adjusted"):
            for target in ("blood", "cheek"):
                s = d[source][target]
                self.assertEqual((s["n"], s["groups"]), (68, 15))
                local, fit, swap = s["mse"]
                self.assertAlmostEqual(s["matched"]["gain"], 100 * (1 - fit / local), 3)
                self.assertAlmostEqual(
                    s["correct_vs_wrong"]["gain"], 100 * (1 - fit / swap), 3
                )
                self.assertGreater(s["correct_vs_wrong"]["paired"][0], 0)
        self.assertEqual(render(), (HERE / "identity.html").read_text())
        self.assertNotIn("<script", render())
