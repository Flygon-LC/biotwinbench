"""Synthetic transfer cases. Aggregate replay reads no participant records."""

import unittest

import numpy as np

from biotwinbench.simulators import telomere_culture as m
from studies.telomere.culture import (
    direct,
    gap,
    inputs,
    limit,
    replay,
    stress,
    units,
    view,
)


class TestCulture(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(417)
        self.x = self.rng.normal(size=(44, 4))
        self.p = self.x[:, 0] + self.rng.normal(size=44)
        self.y = self.x[:, 1] + 0.3 * self.p + self.rng.normal(size=44)
        self.w = self.rng.integers(1, 4, size=44)
        self.z = np.column_stack([self.x, self.y, self.p])
        self.f = m.Splits.create(len(self.y))

    def test_nonnegative_spectrum(self):
        v = m.mixture(np.eye(4), np.array([[1, 2, 0, 1]]))
        np.testing.assert_allclose(v, [[0.25, 0.50, 0, 0.25]])
        for a in [np.zeros((1, 4)), np.array([[0, 2, -1, 3]])]:
            with self.assertRaises(ValueError):
                m.mixture(np.eye(4), a)

    def test_molecules(self):
        def row(k, start=-5, end=5, length=10):
            return (
                "a\t1\ts\t-\t0\t0\t"
                + k
                + f"\tx\tx\t{start}\t{end}\t{length}\tignored\n"
            ).encode()

        data = [row("a"), row("b"), row("b"), row("c", 1, 11), row("d", -8, 2, 9)]
        self.assertEqual(inputs.measures(data), [((b"a", b"1"), 5, 10)])

    def test_equal_end_weight(self):
        d = [(i, 3000, 13000) for i in range(22) for _ in range(6)] + [
            (32, 8000, 25000)
        ] * 160
        v = inputs.summary(d)
        np.testing.assert_allclose(np.exp(v[:2]), [3000, 8000])
        self.assertIsNone(inputs.summary(d[:170]))
        np.testing.assert_allclose(np.exp(inputs.summary(d, True)[:2]), [3000, 3000])

    def test_empirical_ties(self):
        x = np.array([[1], [1], [3], [4]])
        np.testing.assert_allclose(
            m.ranks(x, np.array([1, 2, 0, 1])).ravel(), [0.375, 0.375, 0.75, 0.875]
        )

    def test_family_splits(self):
        for k in range(5):
            self.assertTrue(np.array_equal(self.f.inner[k] == -1, self.f.outer == k))
        with self.assertRaises(ValueError):
            m.Splits.create(7)

    def test_ridge_holds_out(self):
        mask = self.f.outer == 2
        y = self.y.copy()
        y[mask] += 231
        for q in (False, True):

            def predict(v, q=q):
                return m.predict(self.x, v, self.f, q, self.w)[0][mask]

            np.testing.assert_allclose(predict(y), predict(self.y))

    def test_external_association_does_not_access_test(self):
        held = self.f.outer == 1
        alt = self.z.copy()
        alt[held, -2] += 100
        for rank in (False, True):

            def evaluate(z, rank=rank):
                e, beta = m.visit(z, self.w, self.f, [0.252], rank)
                w = self.w * ~held
                t = m.ranks(z, w) if rank else z
                return t[held, -2, None] - e[held], beta[held]

            for x, y in zip(evaluate(self.z), evaluate(alt), strict=True):
                np.testing.assert_allclose(x, y, atol=1e-8)

    def test_local_equals_independent_linear_regression(self):
        errors, _ = m.visit(self.z, self.w, self.f, [0])
        for j in range(5):
            test = self.f.outer == j
            a = np.column_stack([np.ones(len(self.x)), self.x, self.p])
            repeated = np.repeat(np.arange(len(a)), self.w * ~test)
            fitted = np.linalg.lstsq(a[repeated], self.y[repeated], rcond=None)[0]
            np.testing.assert_allclose(
                errors[test, 1], self.y[test] - a[test] @ fitted, atol=1e-9
            )
        np.testing.assert_allclose(errors[:, 0], errors[:, 2])

    def test_dimensionless_invariance(self):
        e, b = m.visit(self.z, self.w, self.f, [0.351])
        z = self.z.copy()
        z[:, -1] = 0.04 * z[:, -1] + 10
        z[:, -2] = 2 * z[:, -2] + 14
        e2, b2 = m.visit(z, self.w, self.f, [0.351])
        np.testing.assert_allclose(e2, 2 * e, atol=1e-8)
        np.testing.assert_allclose(b2, 50 * b, atol=1e-8)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.visit(self.z, self.w, self.f, [1.1])
        with self.assertRaises(ValueError):
            m.predict(self.x, self.y, self.f, counts=-self.w)
        with self.assertRaises(ValueError):
            m.background(np.ones((44, 3)), self.w)
        with self.assertRaises(ValueError):
            view.coords([1, 4, 2])

    def test_stress_multioutcome(self):
        e = stress.estimates(self.x, self.y, self.p, self.f, self.w)
        for j, t in enumerate(stress.BETAS):
            pred = m.predict(self.x, self.y, self.f, counts=self.w, shift=t * self.p)[0]
            np.testing.assert_allclose(pred - self.y, e[:, j], atol=1e-7)

    def test_limit(self):
        out = limit.audit(self.x, self.y, self.p, False)
        for k in ["hindsight", "frozen"]:
            c = out[k]
            for root in (c["high"], c["low"]):
                self.assertAlmostEqual(limit.ratio(c, root), 1)
            self.assertLess(limit.ratio(c, c["best"]), 1)
        self.assertLessEqual(limit.ratio(out["hindsight"], 0), 1)

    def test_paired_gap(self):
        ds = [self.z, self.z[::-1], self.z * 2, self.z * 0.4]
        w = [self.w] * 4
        f = [self.f] * 4
        for rank in [False, True]:
            a = gap.measure(ds, w, f, rank)
            b = units.one(ds[:3], w[:3], f[:3], rank)
            self.assertAlmostEqual(a[0, 0], b["spain"]["uk"]["gain"])
            self.assertAlmostEqual(a[1, 1], b["lines"]["spain"]["gain"])
            np.testing.assert_allclose(a[:, 3:], a[:, :1] - a[:, 1:3])

    def test_direct_solver(self):
        d = np.round(self.z, 1)
        other = self.z[3:].copy()
        other[:, -2:] *= [0.7, 3]
        for rank in [True, False]:
            rho = m.background(d, np.ones(len(d)), rank)[0]
            e, _ = m.visit(
                other, np.ones(len(other)), m.Splits.create(len(other)), [rho], rank
            )
            expected = 100 * (1 - np.sum(e[:, 2] ** 2) / np.sum(e[:, 0] ** 2))
            self.assertAlmostEqual(direct.gain(d, other, rank), expected)

    def test_archive(self):
        self.assertFalse(replay.check()["results"]["passes"])
