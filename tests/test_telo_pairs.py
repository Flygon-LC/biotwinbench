"""Synthetic controls for the disjoint pairing study."""

import unittest
from itertools import permutations

import numpy as np

from biotwinbench.simulators import telomere_pairs as model
from studies.telomere.pairs import bounds, evaluate, margin


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((6, 3))
        self.g = np.zeros(6)
        self.h = np.arange(6) < 3
        self.y = np.array([2, 4, 6, 1, 3, 5])

    def test_extrema(self):
        opts = [sum(self.y[:3] > o) for o in permutations(self.y[3:])]
        r = bounds.extreme(self.x, self.y, self.g, self.h, 1)
        self.assertEqual([r["fewest"][0], r["most"][0]], [min(opts), max(opts)])
        self.assertFalse(r["unique"])
        self.assertEqual(r["n"], 3)

    def test_cardinality_before_cost(self):
        self.x[:, 0] = [0, 1, 2, 0.75, 2, 3]
        p = model.match(self.x, self.g, self.h, 1.1)
        self.assertEqual(len(p), 3)
        self.assertEqual(len(np.unique(p)), 6)

    def test_no_matches(self):
        self.assertEqual(model.match(self.x, self.h, self.h).shape, (0, 2))
        self.assertEqual(model.match(self.x, self.g, np.zeros(6, bool)).shape, (0, 2))

    def test_balance(self):
        r, p = bounds.balance(self.x, self.y, self.g, self.h)
        self.assertEqual((r["fewest"], r["most"]), (1, 3))
        self.assertEqual(p.size, 6)
        self.x[:, 0] = [0, 1, 2, 0, 1, 2.5]
        r, p = bounds.balance(self.x, self.y, self.g, self.h)
        self.assertEqual(len(p), 2)
        self.assertLessEqual(r["imbalance"], 0.1)

    def test_bad_inputs(self):
        self.x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.match(self.x, self.g, self.h)

    def test_no_leak(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(40, 4))
        p = np.arange(30).reshape(-1, 2)
        y = rng.normal(size=40)
        f = model.folds(40, p, 410)
        np.testing.assert_array_equal(*f[p].T)
        a = model.crossfit(x, y, p, 410)[0]
        bounds.direct(x, y, p)
        y[f == 0] += 1000
        b = model.crossfit(x, y, p, 410)[0]
        np.testing.assert_allclose(a[f == 0], b[f == 0])

    def test_ordinary_ridge(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(28, 5))
        y = rng.normal(size=25)
        pred = model.candidates(x[:25], y, x[25:])
        self.assertEqual(pred.shape, (3, 26))
        u = (x - x[:25].mean(0)) / x[:25].std(0)
        for j, p in enumerate(model.PENALTY):
            w = np.linalg.solve(
                u[:25].T @ u[:25] + 25 * p * np.eye(5), u[:25].T @ (y - y.mean())
            )
            np.testing.assert_allclose(pred[:, 1 + j], y.mean() + u[25:] @ w)

    def test_margin(self):
        x = np.column_stack([self.x, [0, 0.4, 0.8, 0.1, 0.35, 0.7]])
        a = margin.curve(x, self.y, self.g, self.h, 3, 1, 3)
        for record in a:
            costs = [
                np.sum(((x[:3] - x[list(j)]) / model.scale(x)) ** 2) / 4
                for j in permutations(range(3, 6))
                if sum(self.y[:3] > self.y[list(j)]) <= record["at_most"]
            ]
            self.assertAlmostEqual(min(costs), record["cost"])
        self.assertGreater(a[0]["extra_pct"], 0)
        self.assertEqual(a[-1]["extra_pct"], 0)

    def test_ties(self):
        out = evaluate.summarize(np.array([1.0, np.nan, 0.0, -1.0]))
        self.assertEqual(
            (out["wins"], out["pairs"], out["ties"], out["rate"][0]), (1, 3, 1, 0.5)
        )
