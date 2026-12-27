"""Independent small checks of the blood-cell link and its failure bounds."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from biotwinbench.simulators import telomere_plasma as m
from studies.telomere.plasma import sources


def partitions(n):
    if n == 1:
        yield [0]
    else:
        for tail in partitions(n - 1):
            for k in range(max(tail) + 2):
                yield [*tail, k]


class TestPlasma(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(335)
        self.x = self.rng.normal(size=(9, 3))
        self.y = self.rng.normal(size=9)
        self.d = self.rng.normal(size=9)

    def test_ridge_and_constant(self):
        x = np.column_stack([self.x, np.ones(9)])
        w = np.array([0, 0, 2, 1, 1, 2, 0, 1, 1])
        pred, _ = m.ridge(x, self.y, w, x)
        a = np.repeat(self.x, w, axis=0)
        b = np.repeat(self.y, w)
        z = (a - a.mean(0)) / a.std(0)
        beta = np.linalg.lstsq(
            np.vstack([z, np.eye(3)]), np.r_[b - b.mean(), np.zeros(3)], rcond=None
        )[0]
        np.testing.assert_allclose(
            pred, b.mean() + (self.x - a.mean(0)) / a.std(0) @ beta
        )

    def test_hold_out_every_copy(self):
        counts = np.array([3, 1, 1, 2, 0, 1, 0, 1, 0])
        out = m.errors(self.x, self.y, self.d[None], counts[None])[0]
        x = np.column_stack([self.x, self.d])
        errors = []
        for i in range(9):
            w = counts.copy()
            w[i] = 0
            p, _ = m.ridge(x, self.y, w, x[i : i + 1])
            errors.extend([self.y[i] - p[0]] * counts[i])
        self.assertAlmostEqual(out[1], np.sqrt(np.mean(np.square(errors))))

    def test_positive_fallback(self):
        out = m.errors(np.empty((9, 0)), -self.d, self.d[None], np.ones((1, 9)))[0]
        self.assertEqual(out[0], out[2])
        self.assertLess(out[1], out[0])

    def test_family_leak(self):
        a = np.column_stack([np.arange(9), np.arange(9) % 2, self.d, self.y])
        ids = np.arange(9) // 2
        source = {"shared": self.d[None], "copy": self.d[None]}

        def run():
            return m.adjusted(a, ids, np.array([[1, 2, 1, 1, 1, 2, 2, 1, 2]]), source)

        before = run()
        a[:2, -1] += 19
        for name, value in run().items():
            np.testing.assert_allclose(value[0, :2], before[name][0, :2])

    def test_exact_permutation(self):
        groups = np.arange(9) // 3
        targets = [
            np.mean((self.y + self.d[i] - self.d) ** 2) for i in m.reassignment(groups)
        ]
        a = m.exact(groups, self.d, self.y)
        self.assertEqual(a["assignments"], 216)
        self.assertEqual(
            a["as_good"], sum(v <= np.mean(self.y**2) + 1e-12 for v in targets)
        )

    def test_exchange_ties(self):
        a = m.exact(np.array([0, 1, 1, 0]), np.ones(4), np.arange(4))
        self.assertEqual(a, {"assignments": 4, "as_good": 4})

    def test_family_ceiling_brute(self):
        for e in [
            np.array([8.0, 3.0, -4.0, -1.0, 2.0, 1.0, 9.0]),
            self.y[:7],
            np.ones(7),
        ]:
            best = np.zeros(6)
            for code in partitions(7):
                g = np.array(code)
                if g.max() == 0:
                    continue
                ex = 6 - g.max()
                err = [v - e[g != g[i]].mean() for i, v in enumerate(e)]
                best[ex:] = np.maximum(best[ex:], np.sqrt(np.mean(np.square(err))))
            np.testing.assert_allclose(best, [m.family_ceiling(e, j) for j in range(6)])

    def test_corners(self):
        gen = list(itertools.product([-1.0, 1.0], repeat=3))
        a, p, y = self.x[:3].T
        low = min(
            np.mean((a - y + u) ** 2 - (p - y + u + v) ** 2)
            for u in np.array(gen)
            for v in np.array(gen)
        )
        self.assertAlmostEqual(m.worst_margin(a, p, y, 1.0), low)
        d = m.radius(a, y, y)
        self.assertLess(m.worst_margin(a, y, y, d + 0.0001), 0.0)
        self.assertGreater(m.worst_margin(a, y, y, d - 0.0001), 0.0)

    def test_nearest_pairs(self):
        a = np.arange(9)
        row = m.pairs(a, self.d, self.d, self.y, self.d)
        self.assertEqual(row["non_ties"], 4)
        self.assertEqual(row["wins"], 4)
        self.assertEqual(row["tail"], 1 / 16)

    def test_polynomial(self):
        r = m.curve(self.y, self.d)
        a, b, c = r["mse"]
        for w in np.linspace(0, 1, 15):
            direct = np.mean((self.y + w * self.d) ** 2)
            self.assertAlmostEqual(a + b * w + c * w * w, direct)
            self.assertLessEqual(r["floor_rmse"] ** 2, direct + 1e-12)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            m.family_ceiling(self.y, 8)
        with self.assertRaises(ValueError):
            m.exact(self.x, self.y, self.d)
        with self.assertRaises(ValueError):
            m.bootstrap(2, self.rng)
        with self.assertRaises(ValueError):
            sources.validate([[0, 1, 0, 2]], 1)

    def test_private_cache(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "bad").write_bytes(b"not a table")
            with self.assertRaisesRegex(ValueError, "checksum"):
                sources.verify(tmp, files={"bad": ("unused", "0" * 64)})

    def test_equal_age_independent_enumeration(self):
        groups = np.array([1, 1, 2, 2, 2, 3, 3, 3, 3])
        a = np.column_stack([groups, np.zeros(9), self.d, self.y])
        # Every permutation within each age. Score pair errors directly.
        idx = [np.flatnonzero(groups == k) for k in [1, 2, 3]]

        def loss(u):
            diff = self.d[u] - self.y
            return np.mean(
                [
                    np.mean(
                        [
                            (diff[i] - diff[j]) ** 2
                            for i, j in itertools.combinations(z, 2)
                        ]
                    )
                    for z in idx
                ]
            )

        vals = np.array([loss(v) for v in m.reassignment(groups)])
        result = m.equal_age({}, a, 333)
        self.assertEqual(
            result["exact"]["as_good"], int((vals <= vals[0] + 1e-12).sum())
        )
        self.assertAlmostEqual(result["scores"]["full"]["rmse"], np.sqrt(vals[0]))

    def test_bound_polynomial_and_weights(self):
        a = np.column_stack([np.arange(9), np.zeros(9), self.d, self.y])
        ref = {"fresh": a + np.array([0, 0, 1, 1]), "frozen": a}
        out = m.envelope(ref, a, np.arange(9), 23)
        vals = []
        for ref in ("fresh", "frozen"):
            b, c, d = out["curves"][ref]["mse"]
            vals.extend(np.sqrt([b + w * c + w * w * d for w in (0.4, 0.6)]))
        self.assertAlmostEqual(out["corners"]["rmse"], max(vals))

    def test_tie_order_brute(self):
        groups = np.array([1, 1, 2, 2, 2, 3, 3, 3, 3])
        score = []
        for v in m.reassignment(groups):
            left, right = v[:8:2], v[1::2]
            score.append(
                int(
                    (
                        (self.y[left] - self.y[right]) * (self.d[left] - self.d[right])
                        > 1e-12
                    ).sum()
                )
            )
        self.assertEqual(
            m.order_limits(groups, self.d, self.y), [min(score), max(score)]
        )
