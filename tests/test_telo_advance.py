"""Numerical cross-checks on synthetic states, without publication graphics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_advance as m
from studies.telomere.advance import audit, limit, replay, sources


def brute(x, y, w):
    """Rebuild each inner and outer training set and solve the augmented regression."""
    n = len(x)
    x = np.column_stack([np.ones(n), x])

    def fit(train, test, lam):
        if np.isinf(lam):
            return np.average(y[train], axis=0, weights=w[train])
        rows = np.repeat(np.flatnonzero(train), w[train])
        reg = np.eye(x.shape[1]) * np.sqrt(len(rows) * lam)
        reg[0, 0] = 0
        coef = np.linalg.lstsq(
            np.vstack([x[rows], reg]),
            np.vstack([y[rows], np.zeros((len(reg), y.shape[1]))]),
            rcond=None,
        )[0]
        pred = x[test] @ coef
        # Simplex projection via an independent active set.
        active = np.ones(len(pred), bool)
        for _ in range(len(pred)):
            pred[active] += (1 - pred.sum()) / active.sum()
            if pred.min() >= 0:
                return pred
            active[pred < 0] = False
            pred[~active] = 0
        raise ValueError("Projection failed")

    out = []
    for i in range(n):
        use = np.arange(n) != i
        best = np.inf
        for lam in [np.inf, *m.GRID[::-1]]:
            cost = sum(
                w[j] * np.sum((fit(use & (np.arange(n) != j), j, lam) - y[j]) ** 2)
                for j in np.flatnonzero(use)
            )
            if cost < best - 1e-12:
                pred = fit(use, i, lam)
                best = cost
        out.append(pred)
    return np.array(out)


class TestAdvance(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(37)
        self.x = r.normal(size=(13, 4))
        self.start = r.integers(0, 4, 13)
        self.end = r.integers(0, 4, 13)
        self.y = m.encode(self.end, 4)
        self.w = r.integers(0, 4, 13)

    def test_nested(self):
        np.testing.assert_allclose(
            m.nested(self.x, self.y),
            brute(self.x, self.y, np.ones(len(self.x), int)),
            atol=1e-8,
        )

    def test_weighted(self):
        np.testing.assert_allclose(
            m.by_state(self.start, self.end, self.w),
            brute(m.encode(self.start, 4), self.y, self.w),
            atol=1e-8,
        )

    def test_holdout(self):
        altered = self.y.copy()
        altered[4] = np.roll(self.y[4], 1)
        np.testing.assert_allclose(
            m.nested(self.x, self.y)[4], m.nested(self.x, altered)[4], atol=1e-10
        )
        v = m.encode(self.start, 4)
        a = m.pooled_retention(v, self.y, self.w)
        b = m.pooled_retention(v, altered, self.w)
        np.testing.assert_allclose(a[0][4], b[0][4])

    def test_chart_order(self):
        rev = np.arange(len(self.x))[::-1]
        np.testing.assert_allclose(
            m.nested(self.x, self.y), m.nested(self.x[rev], self.y[rev])[rev], atol=1e-8
        )

    def test_fit_by_state(self):
        x = m.encode(self.start, 4)
        np.testing.assert_allclose(
            m.nested(x, self.y),
            m.by_state(self.start, self.end, np.ones(len(x))),
            atol=1e-8,
        )

    def test_pooled(self):
        v = m.encode(self.start, 4)
        p, base = m.pooled_retention(v, self.y, self.w)
        for i in range(len(v)):
            weights = self.w.copy()
            weights[i] = 0
            b = np.average(self.y, 0, weights=weights)
            delta = v - b
            r = np.sum(weights[:, None] * delta * (self.y - b)) / np.sum(
                weights[:, None] * delta**2
            )
            np.testing.assert_allclose(
                p[i], b + np.clip(r, 0, 1) * delta[i], atol=1e-10
            )
            np.testing.assert_allclose(base[i], b)

    def test_extremes(self):
        p, _ = m.retain(self.y, self.y, np.full_like(self.y, 0.25))
        np.testing.assert_allclose(p, self.y)
        np.testing.assert_allclose(
            m.independent(np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])), np.eye(4)
        )
        np.testing.assert_allclose(
            m.simplex(np.array([[-2, 1.1, 0.9, 0]])), [[0, 0.6, 0.4, 0]]
        )
        with self.assertRaises(ValueError):
            m.simplex([0, np.nan])
        with self.assertRaises(ValueError):
            m.encode(np.array([-1]), 4)

    def test_lookup(self):
        groups = np.array([0, 0, 0, 1, 1])
        z = np.array([0, 0, 1, 2, 3])
        expected = np.array([[2 / 3, 1 / 3, 0, 0], [0, 0, 0.5, 0.5]])[groups]
        l, wrong = limit.loss(groups, z)
        self.assertEqual(wrong, 2)
        self.assertAlmostEqual(l, m.brier(m.encode(z, 4), expected).mean())
        self.assertAlmostEqual(l, audit.bound(groups, z)["brier"])

    def test_color_runs(self):
        color = np.repeat([1, 0, 3, 2], [45, 34, 36, 12])
        color[10] = 2
        np.testing.assert_array_equal(
            audit.boundaries(color, [1, 0, 3, 2]), [45, 79, 115]
        )

    def test_arrow(self):
        a = np.full((55, 566, 3), 255, np.uint8)
        a[16:22, 361:395] = 0
        a[14:25, 387:390] = 0
        sources.check_arrow(a, 19, 0, 1)
        with self.assertRaises(ValueError):
            sources.check_arrow(a, 19, 1, 0)

    def test_contingency(self):
        p, q = m.external(np.eye(4, dtype=int), np.arange(4))
        np.testing.assert_allclose(p, np.full((4, 4), 0.25))
        np.testing.assert_allclose(q, (1 + np.eye(4)) / 5)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "article.pdf").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                sources.verify(root)

    def test_archive(self):
        archives = replay.check()
        self.assertFalse(archives["results"]["passed"])
        self.assertEqual(archives["limit"]["second"]["wrong"], 31)
        self.assertEqual(archives["audit"]["s3_range"]["settings"], 19683)
