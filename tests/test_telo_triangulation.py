import tempfile
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_triangulation import (
    REPORT,
    order_bound,
    ridge_fit,
    standard,
    us_weights,
)
from studies.telomere.triangulation.audit import verify
from studies.telomere.triangulation.checks import nested, refit
from studies.telomere.triangulation.source import FILE, load


class TestTriangulation(unittest.TestCase):
    def test_no_source_mutation(self):
        old = REPORT.copy()
        self.assertEqual(us_weights(True).shape, (4096, 5, 3))
        self.assertEqual(us_weights()[1, 2], 0)
        np.testing.assert_array_equal(REPORT, old)

    def test_order_strict(self):
        q = np.arange(4.0)[:, None]
        self.assertAlmostEqual(order_bound(q, [1, 3, 2, 4])["lower"], 0.125)
        self.assertEqual(order_bound(q, [1, 3, 2, 4], separation=2)["upper"], 0)

    def test_order_partial(self):
        q = np.array([[0, 1], [1, 0], [1, 1]])
        self.assertAlmostEqual(order_bound(q, [2, 0, 1])["upper"], 0.5 / 3)

    def test_ties(self):
        q = [[1], [1], [1]]
        self.assertAlmostEqual(order_bound(q, [1, 2, 3])["lower"], 2 / 3)
        self.assertAlmostEqual(order_bound(q, [1, 2, 3], separation=1)["upper"], 0)

    def test_order_vs_pava(self):
        from scipy.optimize import isotonic_regression

        rng = np.random.default_rng(914)
        for n in range(5, 31):
            y = rng.normal(size=n)
            oracle = np.mean((y - isotonic_regression(y).x) ** 2)
            self.assertAlmostEqual(
                order_bound(np.arange(n)[:, None], y)["lower"], oracle
            )

    def test_audit_threshold(self):
        r = verify([0.1, 0.2, 0.4], [3, 1, 4], [3, 1, 4])
        self.assertAlmostEqual(r["needs_radius_above"], 0.05)
        self.assertGreater(r["at_radius"], 0)
        self.assertEqual(r["just_above"], 0)

    def test_zero_radius(self):
        self.assertEqual(
            verify([0.2, 0.2, 0.4], [3, 1, 4], [3, 1, 4])["needs_radius_above"], 0
        )
        self.assertTrue(
            verify([0.1, 0.2, 0.4], [3, 1, 4], [2, 2, 4])["already_possible"]
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            verify([0.023, 0.2, 0.4], [3, 1, 4], [3, 1, 4])
        with self.assertRaises(ValueError):
            order_bound([[np.nan]], [1])
        with self.assertRaises(ValueError):
            standard([[2], [2]])

    def test_refit(self):
        t = np.random.default_rng(1422).normal(size=(40, 4))
        t[:, 3] = t[:, 2] + 0.6 * t[:, 3]
        w, raw, _ = ridge_fit(t, [0, 1, 2])
        np.testing.assert_allclose(refit(t, np.ones((1, 40)))[0], w)
        self.assertAlmostEqual(nested(t, t[0, :3]), raw[:3] @ t[0, :3] + raw[3])

    def test_group_duplicates(self):
        x = np.random.default_rng(432).normal(size=(24, 4))
        x[:, 3] += x[:, 2]
        # Explicitly delete whole blocks, including identical copies.
        counts = np.arange(24) % 4
        t = np.repeat(x, counts, axis=0)

        def fit(v, p):
            z = standard(v)
            return np.linalg.solve(
                z[:, :3].T @ z[:, :3] + np.eye(3) * len(z) * p, z[:, :3].T @ z[:, 3]
            )

        def loss(p):
            s = 0
            for i, c in enumerate(counts):
                if not c:
                    continue
                v = t[t[:, 0] != x[i, 0]]
                pred = ((x[i] - v.mean(0)) / v.std(0))[:3] @ fit(v, p)
                s += c * (v[:, 3].mean() + pred * v[:, 3].std() - x[i, 3]) ** 2
            return s

        p = min([0, 0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10], key=loss)
        np.testing.assert_allclose(refit(x, counts[None])[0], fit(t, p))

    def test_bad_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / FILE).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load(Path(tmp))


class TestLabs(unittest.TestCase):
    def test_amalgamation(self):
        from studies.telomere.triangulation.labs import scan

        r = scan(
            [
                ["A", 1, 1, 1, *([2] * 6), None],
                ["A*", 1, 1, 1, *([4] * 6), None],
                ["B", 2, 2, 2, *([2] * 6), None],
                ["C", None, 1, 1, *([1] * 6), None],
            ]
        )
        self.assertEqual(r["pairs"], 1)
        self.assertEqual(r["conflicts"][0]["q_ratio"], [1.5] * 6)
