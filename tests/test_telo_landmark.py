import tempfile
import unittest
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_landmark import VisitBounds, forecast, unlinked
from studies.telomere.landmark import linked, order, shrink, source, verify


class TestOrder(unittest.TestCase):
    def test_certificates(self):
        a = [1, 1, 3, 4, 7]
        b = [1, 2, 2, 5]
        for m in range(1, 5):
            all_scores = [
                sorted(np.subtract(i, j), reverse=True)
                for i in combinations(a, m)
                for j in permutations(b, m)
            ]
            for eps in [0, 0.3, 0.5]:
                expected = np.min(all_scores, axis=0) - 2 * eps
                np.testing.assert_allclose(
                    [r["lower"] for r in order.certificate(a, b, m, eps)], expected
                )
                np.testing.assert_allclose(
                    verify.check(np.array(a), np.array(b), m, eps), expected
                )
                t = order.summary(a, b, m, eps)
                self.assertEqual(
                    t["minimum_falls"],
                    min(np.sum(np.array(v) > 2 * eps) for v in all_scores),
                )
                self.assertEqual(
                    t["maximum_falls"],
                    max(np.sum(np.array(v) > -2 * eps) for v in all_scores),
                )

    def test_bad(self):
        for args in [
            ([], [], 1),
            ([1], [1], 2),
            ([0], [2], 1, -0.1),
            ([1], [np.nan], 1),
        ]:
            with self.assertRaises(ValueError):
                order.certificate(*args)

    def test_prediction(self):
        self.assertAlmostEqual(forecast(6, 5, "linked"), 5.407)
        self.assertEqual(forecast(6, 5, "continue"), 4)

    def test_missing(self):
        with self.assertRaises(ValueError):
            VisitBounds([1, 2], [1, 2], [3, 4], 1)
        with self.assertRaises(ValueError):
            unlinked([1], [1], 0)

    def test_opt(self):
        x = np.array([2, 3, 4, 6])
        y = [1, 3.4, 5]
        z = [3.2, 4.4, 5.8]
        for n in (2, 3):
            for margin in (0.0, 0.096):
                scores = []
                for a in permutations([*y, None]):
                    if (
                        sum(
                            q is not None and q > p - margin
                            for q, p in zip(a, x, strict=True)
                        )
                        != 2
                    ):
                        continue
                    for b in permutations([*z, None]):
                        if any(
                            q is not None and q <= p - 2 * margin
                            for p, q in zip(x, b, strict=True)
                        ):
                            continue
                        triples = [
                            row for row in zip(x, a, b, strict=True) if None not in row
                        ]
                        if len(triples) != n:
                            continue
                        e, f, g = np.array(triples).T
                        scores.append(
                            [
                                (g - f).mean(),
                                (f > g).sum(),
                                np.mean(
                                    (0.5 * e + 0.5 * f - 0.093 - g) ** 2
                                    - (g + e - 2 * f) ** 2
                                ),
                            ]
                        )
                pb = VisitBounds(x, y, z, n, 2, margin=margin)
                a = np.array(scores)
                np.testing.assert_allclose(
                    [pb.mean(), pb.drops(), pb.difference("linked", "continue")],
                    np.column_stack([a.min(0), a.max(0)]),
                    atol=1e-8,
                )

    def test_equality(self):
        b = VisitBounds([1, 2], [1, 2], [1, 2], 2, 2, margin=0.096)
        self.assertEqual(b.mean()[0], 0)
        with self.assertRaises(ArithmeticError):
            VisitBounds([1, 2], [1, 2], [1, 2], 2, 2).mean()

    def test_noise(self):
        x = np.array([1, 2, 3])
        y = x + 0.6
        z = y - 0.3
        b = VisitBounds(x, y, z, 3, 3, 0.05)
        a = b.difference("linked", "continue")
        for dx in [-0.05, 0.05]:
            c = VisitBounds(x + dx, y + 0.05, z - 0.05, 3, 3)
            l, h = c.difference("linked", "continue")
            self.assertGreaterEqual(l, a[0] - 1e-8)
            self.assertLessEqual(h, a[1] + 1e-8)

    def test_source_reject(self):
        with tempfile.TemporaryDirectory() as f:
            path = Path(f)
            (path / source.FILE).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                source.read(path)

    def test_no_future_features(self):
        rng = np.random.default_rng(77)
        v = rng.normal(size=(41, 3, 8))
        d = linked.design(v)
        v[:, 2, 3:] = np.nan
        for k, z in linked.design(v).items():
            np.testing.assert_array_equal(d[k], z)

    def test_groups(self):
        f = np.repeat(np.arange(20), 2)
        a = linked.folds(f, 5, 428)
        np.testing.assert_array_equal(a[::2], a[1::2])

    def test_inner(self):
        rng = np.random.default_rng(71)
        x = rng.normal(size=(60, 17))
        y = rng.normal(size=60)
        w, b = linked.fit(x[:, :9], y, 10.0 ** np.arange(-3, 3))
        np.testing.assert_allclose(shrink.candidates(x, y, x)[:, :6], x[:, :9] @ w + b)

    def test_fixed_folds(self):
        rng = np.random.default_rng(912)
        fam = np.repeat(np.arange(50), 2)
        v = rng.normal(size=(100, 3, 8))
        f = linked.folds(fam, 5, 1) == 0
        v[:, 2, 3] = 0.0
        before = linked.predict(v, fam, 1)[0]
        v[f, 2, 3] = 4.0
        after = linked.predict(v, fam, 1)[0]
        for k in before:
            np.testing.assert_array_equal(before[k][f], 0.0)
            np.testing.assert_array_equal(after[k][f], 16.0)
