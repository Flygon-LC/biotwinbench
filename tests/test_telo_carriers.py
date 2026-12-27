import unittest

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from biotwinbench.simulators import telomere_carriers as m
from studies.telomere.carriers.robust import independent


class TestTransport(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.x = rng.normal(size=(18, 12))
        self.o = logit(np.linspace(0.001, 0.2, 18))
        self.y = rng.integers(1, 9, 18)
        self.f = np.repeat(list("abcdef"), 3)

    def test_no_leakage(self):
        held = self.f == "b"
        p, t = m.nested(self.x, self.o, self.y, 100, self.f)
        y = self.y.copy()
        y[held] += 3
        q, u = m.nested(self.x, self.o, y, 100, self.f)
        for k in p:
            np.testing.assert_allclose(p[k][held], q[k][held])
            if k in t:
                self.assertEqual(t[k]["b"], u[k]["b"])

    def test_gradient_solution(self):
        tr = self.f != "a"
        x = self.x[:, :4]
        p = m.fit_predict(x, self.o, self.y, 100, tr, np.array([1.0]))[0]
        X = np.column_stack(
            [np.ones(len(x)), (x - x[tr].mean(axis=0)) / x[tr].std(axis=0)]
        )

        def objective(w):
            eta = (self.o + X @ w)[tr]
            return (100 * np.logaddexp(0, eta) - self.y[tr] * eta).sum() + 0.5 * np.sum(
                w[1:] ** 2
            )

        optimum = minimize(objective, np.zeros(X.shape[1]), method="BFGS")
        np.testing.assert_allclose(p, expit(self.o + X @ optimum.x)[~tr], atol=1e-6)

    def test_equal_is_zero(self):
        np.testing.assert_allclose(
            m.deviance(np.array([0, 20, 100]), 100, np.array([0, 0.2, 1.0])),
            0,
            atol=1e-8,
        )

    def test_direct_reverses(self):
        a = m.odds(self.y, 100)
        restored = expit(self.o + a - self.o)
        np.testing.assert_allclose(restored, (self.y + 0.5) / 101)

    def test_zero_borrowing(self):
        np.testing.assert_allclose(
            m.borrow(self.o, self.y, 100, self.o, 0.0), expit(self.o)
        )

    def test_bayes(self):
        pred = m.borrow(
            logit(np.array([0.01, 0.01])),
            np.array([0, 15]),
            100,
            logit(np.array([0.02, 0.02])),
        )
        for i, y in enumerate([0, 15]):
            self.assertAlmostEqual(pred[i], independent(0.01, y, 100, 0.02), places=8)
        self.assertGreater(pred[1], pred[0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.odds(np.array([3]), 2)
        with self.assertRaises(ValueError):
            m.borrow(self.o, self.y, 100, self.o, -0.1)
        with self.assertRaises(ValueError):
            m.nested(self.x, self.o, self.y, 100, np.zeros(18))

    def test_permutation_constant(self):
        x = self.x.copy()
        x[:, 5] = 0.05
        x[:, 2] = np.arange(len(x)) % 2
        t = {"source": {k: 1.0 for k in self.f}}
        vals = m.scramble(
            x, self.o, self.y, 100, self.f, t, "source", np.random.default_rng(25), 20
        )
        np.testing.assert_allclose(vals, np.full_like(vals, vals[0]))


class TestGeneHoldout(unittest.TestCase):
    def test_batched_refit(self):
        x = np.random.default_rng(12).normal(size=(3, 10, 4))
        y = np.random.default_rng(13).normal(size=10)
        x[:, :, 1] = 1
        pred = m.gene_holdout(x, y, 0.5)
        for i in range(10):
            for j in range(3):
                mask = np.arange(10) != i
                z = x[j, mask]
                scale = z.std(axis=0)
                scale[1] = 1
                centered = (z - z.mean(axis=0)) / scale
                beta = np.linalg.lstsq(
                    np.vstack([centered, np.sqrt(0.5) * np.eye(4)]),
                    np.r_[y[mask], np.zeros(4)],
                    rcond=None,
                )[0]
                expected = y[mask].mean() + ((x[j, i] - z.mean(axis=0)) / scale) @ beta
                self.assertAlmostEqual(expected, pred[j, i])

    def test_gene_no_leak(self):
        x = np.random.default_rng(87).normal(size=(10, 3))
        y = np.arange(10, dtype=float)
        first = m.gene_holdout(x, y)
        y[3] = 500
        self.assertEqual(first[3], m.gene_holdout(x, y)[3])
        with self.assertRaises(ValueError):
            m.gene_holdout(x, y[:-1])
