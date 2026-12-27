"""Regression and pairing checks for the unranked paired transcript forecasts."""

import unittest

import numpy as np

from biotwinbench.simulators.telomere_interval import (
    design,
    neighborhood_matrix,
    predict,
    profile,
    shared_features,
)
from studies.telomere.interval import evaluate, shared, sources


class TestInterval(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(375)
        self.g = [str(i) for i in range(122)]
        self.coords = {
            k: ("Xq" if int(k) < 50 else "1q", int(k) * 1000000) for k in self.g
        }
        self.x = self.rng.normal(size=(20, 122))
        self.y = self.rng.normal(size=(15, 122))

    def test_ties(self):
        r = sources.ranks(np.array([[np.nan, 1, 2, 1], [1, 1, 1, 1.0]]))
        np.testing.assert_allclose(r[0, 1:], np.array([-1, 2, -1]) / np.sqrt(2))
        self.assertTrue(np.isnan(r[1]).all() and np.isnan(r[0, 0]))

    def test_duplicate_visit(self):
        with self.assertRaises(ValueError):
            list(sources.pairs([("x", 1, 0)] * 2))

    def test_pairing(self):
        entries = [("x", 1, 1), ("x", 2, 0), ("x", 1, 0), ("y", 1, 2), ("x", 2, 2)]
        short, long = list(sources.pairs(entries))
        np.testing.assert_array_equal(short[1], [[2], [0]])
        np.testing.assert_array_equal(long[1], [[1], [4]])

    def test_no_target_leakage(self):
        a = self.x[:4, :16].copy()
        first = np.arange(8)
        second = first + 8
        symbols = np.array(["a", "a", "b", "c"])
        before = sources.aggregate(symbols, a, [first, second], ["a"])[0]
        a[:, second] = self.rng.normal(size=(4, 8))
        after = sources.aggregate(symbols, a, [first, second], ["a"])[0]
        for g in before:
            np.testing.assert_array_equal(before[g], after[g])

    def test_location_exclusion(self):
        a, b = neighborhood_matrix(self.g, self.coords)
        for kernel in a, b:
            self.assertFalse(kernel.diagonal().any())
            self.assertFalse(kernel.toarray()[:50, 50:].any())
            np.testing.assert_allclose(kernel.toarray().sum(1), 1.0)
        np.testing.assert_array_equal(np.flatnonzero(b.toarray()[0]), np.arange(1, 21))

    def test_primal_solve(self):
        x = self.x
        n = len(self.y)
        rows = self.rng.integers(n, size=n)
        j = 6
        idx = profile(x, j, rows)
        self.assertNotIn(j, idx)
        u, k = design(x, n, self.g, self.coords, "6", "6", idx, x @ x[:n].T)
        w = [0.1, 0.2, 0.4, 0.6]
        pred = predict(u, k, self.y[:, j], rows, w)
        z = [u]
        for sub, v in zip(
            [
                np.delete(np.arange(x.shape[1]), j),
                idx,
                np.delete(np.arange(50), j),
                np.delete(np.arange(17), j),
            ],
            w,
            strict=True,
        ):
            z.append(x[:, sub] * np.sqrt(v / len(sub)))
        z = np.hstack(z)
        penalty = np.eye(z.shape[1])
        penalty[:2] = 0
        direct = z @ np.linalg.solve(
            z[rows].T @ z[rows] + penalty, z[rows].T @ self.y[rows, j]
        )
        np.testing.assert_allclose(pred, direct, atol=1e-10)

    def test_free_effect(self):
        n = len(self.y)
        x = self.x
        features = shared_features(x[:n], self.y, x[n:])
        for j in [0, 49, 72]:
            u = np.column_stack((np.ones(len(x)), x[:, j]))
            w = [1.0, 0.0, 0.0, 0.0]
            k = x @ x[:n].T / x.shape[1]
            expected = predict(u, [k] * 4, self.y[:, j], np.arange(n), w)
            np.testing.assert_allclose(features[:, j, 4], expected[n:], atol=1e-10)

    def test_held_out_person(self):
        y = self.rng.normal(size=(20, 122))
        a = shared.first_stage(self.x, y, 15)
        y[15:] = np.nan
        y[3] = 200
        b = shared.first_stage(self.x, y, 15)
        np.testing.assert_allclose(a[3], b[3])
        self.assertFalse(np.allclose(a[15:], b[15:]))

    def test_equal_gene_error(self):
        a = self.x[:, :4].copy()
        a[0, 0] = np.nan
        a[:6, 1] = np.nan
        w, count = shared.weights(a, np.ones(4, bool))
        self.assertEqual(count, 3)
        stats = shared.moments(np.zeros((len(a), 4, 1)), a, w)
        expected = np.nanmean(a[:, [0, 2, 3]] ** 2, axis=0).mean()
        self.assertAlmostEqual(shared.errors(stats, [0]).mean(), expected)

    def test_plan(self):
        for name, mod in [("SHARED", shared), ("PLAN", evaluate)]:
            self.assertEqual(sources.digest(mod.ROOT / (name + ".md")), mod.PLAN)


class TestQuickReplay(unittest.TestCase):
    def test_replay(self):
        from studies.telomere.interval.replay import replay

        d = replay()
        self.assertAlmostEqual(d["153470"][1], 0.598928917, 6)
        self.assertAlmostEqual(d["87411"][1], 0.764379142, 6)
        for row in d.values():
            self.assertEqual(row[0], 0.0)
            self.assertLess(row[-1], 0.0)

    def test_demo(self):
        from studies.telomere.interval.view import render

        self.assertEqual(render(), (shared.ROOT / "demo.html").read_text())
