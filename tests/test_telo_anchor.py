"""Offline algebra, held-out information and replay checks."""

import unittest
from fractions import Fraction
from itertools import combinations

import numpy as np

from biotwinbench.simulators import telomere_anchor as a
from studies.telomere.anchor import check, demo, evaluate, pairs, pattern, replay, tail


class TestAnchor(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(477)
        self.x = rng.normal(size=(14, 5))
        self.s = rng.normal(size=(90, 7))
        self.c = a.scatter(self.s)

    def test_recovery(self):
        u = np.array([1, 0, 0, 1, 0])
        v = np.array([0, 0, 1, 0, 1])
        private = np.diag(np.arange(1, 6))
        total = private + 0.7 * np.outer(u, u) + 0.9 * np.outer(v, v)
        cov, coef = a.link(total + 70.0)
        np.testing.assert_allclose(coef, [1, 2, 3, 4, 5, 0.7, 0.9])
        np.testing.assert_allclose(cov, total)

    def test_active(self):
        c = np.stack([self.c, np.ones((5, 5)), np.diag([0.3, 0.1, 0.4, 0.5, 0.6])])
        for edges in [(), ("MB",), ("NK", "BG"), ("MB", "BG")]:
            fitted, theta = a.link(c, edges)
            _, i, j, design, floor = a.system(5, edges)
            self.assertTrue(np.all(theta >= floor))
            rhs = c[:, i, i] + c[:, j, j] - 2 * c[:, i, j]
            grad = (theta @ design.T - rhs) @ design
            self.assertTrue((grad >= -1e-10).all())
            np.testing.assert_allclose(grad * (theta - floor), 0, atol=1e-10)
            for k, v in enumerate(c):
                np.testing.assert_allclose(fitted[k], a.link(v, edges)[0], atol=1e-10)

    def test_four(self):
        c = self.c[:4, :4]
        np.testing.assert_allclose(
            a.rule(a.link(c, ("NK",))[0]), a.rule(a.link(c, ("MB",))[0]), atol=1e-12
        )
        with self.assertRaises(ValueError):
            a.link(c, ("NK", "MB"))

    def test_five(self):
        u = np.array([1, 0, 0, 1, 0])
        c = np.eye(5) + np.outer(u, u)
        self.assertGreater(
            np.linalg.norm(
                a.rule(a.link(c, ("NK",))[0]) - a.rule(a.link(c, ("MB",))[0])
            ),
            0.01,
        )

    def test_offsets(self):
        z = self.s.copy()
        z[:, :5] += z[:, 5:] @ np.arange(10).reshape(2, 5) + 8
        np.testing.assert_allclose(a.scatter(z), self.c)
        with self.assertRaises(ValueError):
            a.scatter(z[:, :6])

    def test_inverse(self):
        b = a.rule(self.c)
        np.testing.assert_allclose(np.diag(b), 0)
        np.testing.assert_allclose(b.sum(1), 1)
        for j in range(5):
            i = [k for k in range(5) if k != j]
            gram = self.c[np.ix_(i, i)]
            beta = np.linalg.solve(
                np.block(
                    [[gram, np.ones((4, 1))], [np.ones((1, 4)), np.zeros((1, 1))]]
                ),
                np.r_[self.c[i, j], 1],
            )
            np.testing.assert_allclose(beta[:-1], b[j, i], atol=1e-12)

    def test_no_leakage(self):
        z = self.x.copy()
        z[0, 1] += 80
        for b in evaluate.rules(self.c).values():
            self.assertEqual(float((z @ b.T)[0, 1]), float((self.x @ b.T)[0, 1]))
            self.assertAlmostEqual(
                a.predict(dict(zip("NBKG", z[0, [0, 2, 3, 4]], strict=True)), b, "M"),
                float((self.x @ b.T)[0, 1]),
            )
        for ratio in [True, False]:

            def forecast(x, ratio=ratio):
                return a.template_rule(x, np.arange(1, 6), ratio)[0, 1]

            self.assertEqual(forecast(z), forecast(self.x))
        self.assertAlmostEqual(
            a.local(z)["local"][0, 1], a.local(self.x)["local"][0, 1]
        )

    def test_double_omit(self):
        x = self.x[:7].copy()
        pred = pairs.double_omit(x)[0, 2]
        x[0, 2] += 4
        x[1, 2] -= 5
        self.assertAlmostEqual(pairs.double_omit(x)[0, 2], pred - 9)

    def test_contrasts(self):
        err = self.x
        raw = np.array([err[i] - err[j] for i, j in combinations(range(len(err)), 2)])
        self.assertAlmostEqual(evaluate.loss(err), np.mean(raw**2))
        self.assertAlmostEqual(evaluate.loss(err), evaluate.loss(err + np.arange(5)))
        self.assertEqual(len(set(evaluate.assignments())), 15)

    def test_fraction(self):
        e = [[Fraction(i, 7), Fraction(i * i, 11)] for i in range(8)]
        z = check.parts(e)
        self.assertEqual(z["raw"], z["bias"] + z["scatter"])
        self.assertEqual(z["pair"], z["scatter"] * 16 / 7)

    def test_group_mask(self):
        z = self.x[:4].copy()
        v = np.arange(5) * 0.1
        pred = tail.predict(z, v)
        z[3, 2] += 60
        self.assertEqual(tail.predict(z, v)[3, 2], pred[3, 2])
        self.assertTrue(np.all(np.isfinite(tail.probit(np.array([0, 10]), 10))))

    def test_report(self):
        r = evaluate.report([self.s[:40], self.s[40:]], self.x, n=4)
        self.assertEqual(r["n"], 14)
        self.assertFalse(replay.matches(r, {}))
        self.assertEqual(len(r["assignment_mse"]), 15)

    def test_template(self):
        profiles = {"carrier": np.arange(1, 6)}
        x = pattern.analyze([self.s], self.x, profiles, n=4)
        self.assertAlmostEqual(x["fixed_difference"][0], 0)

    def test_demo(self):
        page = demo.render()
        self.assertEqual(page, (demo.HERE / "demo.html").read_text())
        self.assertNotIn("@@", page)
        self.assertNotIn("<script src", page)
