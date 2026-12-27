"""Independent numerical checks on generated data, no network or human records."""

import unittest

import numpy as np

from biotwinbench.simulators import telomere_profiles as p
from studies.telomere.profiles import demo, evaluate, replay, specificity


class TestProfile(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.x = rng.standard_normal((42, 5)) + rng.normal(size=(42, 1))
        self.y = rng.standard_normal((13, 5))
        self.c = p.covariance(self.x)

    def test_offset_invariance(self):
        np.testing.assert_allclose(p.covariance(self.x + 3, self.x - 8), self.c)
        b = p.weights(self.c)
        np.testing.assert_allclose(b.sum(1), 1)
        np.testing.assert_allclose(b.diagonal(), 0)
        np.testing.assert_allclose(b[:, 4], 0)

    def test_ordinary(self):
        b = p.weights(self.c, 0, False)
        for j in range(5):
            cols = [i for i in range(4) if i != j]
            x = np.column_stack([self.x[:, cols], np.ones(len(self.x))])
            np.testing.assert_allclose(
                b[j, cols], np.linalg.lstsq(x, self.x[:, j], rcond=None)[0][:-1]
            )

    def test_constrained(self):
        b = p.weights(self.c, 0)
        for j in range(5):
            cols = [i for i in range(4) if i != j]
            ref = self.x[:, cols[-1]]
            x = self.x[:, cols[:-1]] - ref[:, None]
            x -= x.mean(0)
            beta = np.linalg.lstsq(x, self.x[:, j] - ref, rcond=None)[0]
            np.testing.assert_allclose(b[j, cols[:-1]], beta)

    def test_mask(self):
        b = p.weights(self.c)
        self.assertAlmostEqual(p.predict({"M": 0.5, "K": 0.5, "B": 0.5}, b, "N"), 0.5)
        with self.assertRaises(KeyError):
            p.predict({"N": 3, "L": 5, "K": 2}, b, "M")

    def test_covariance_validation(self):
        with self.assertRaises(ValueError):
            p.covariance(self.x[:, :4])
        with self.assertRaises(ValueError):
            p.covariance(np.full((2, 5), np.nan))
        with self.assertRaises(ValueError):
            p.weights(self.c, 1.1)

    def test_outer(self):
        a = self.y.copy()
        b = p.controls(a)
        a[0, 0] += 100
        a[0, 4] -= 300
        altered = p.controls(a)
        for k in b:
            self.assertAlmostEqual(b[k][0, 0], altered[k][0, 0])

    def test_recovery(self):
        v = np.array([0.15, 0.4, 0.5, 0.6, 1])
        diag = np.diag(v) + 2.4
        var, w = p.reliability(diag)
        np.testing.assert_allclose(var, v[:4])
        np.testing.assert_allclose(w, p.weights(diag, 0)[:4, :4])

    def test_dual(self):
        u = np.array([1, 0, 0, 1, 0])
        c = np.diag(np.arange(1, 6)) + np.outer(u, u) * 0.22 + 4.5
        components, rules, norm = p.dual(c)
        self.assertAlmostEqual(norm, 0)
        np.testing.assert_allclose(components, [1, 2, 3, 4, 0.22])
        for r in rules:
            np.testing.assert_allclose(r, p.weights(c, 0)[:4, :4])
        np.testing.assert_allclose(
            self.x[:, :4] @ rules[0].T, self.x[:, :4] @ rules[1].T
        )

    def test_anchor(self):
        for z in [None, self.y[:, :2]]:
            a = p.anchor(self.x[:13], z)
            self.assertAlmostEqual(a[0] + a[1], a[4])
            self.assertAlmostEqual(a[2] + a[3], a[4])

    def test_disjoint(self):
        t, m, var = p.opposing(self.c)
        np.testing.assert_allclose((m - t) * t, 0)
        np.testing.assert_allclose(np.var(self.x[:, :4] @ t.T, axis=0), var)
        np.testing.assert_allclose(m.sum(1), 0, atol=1e-12)

    def test_batch(self):
        z = np.stack([self.y, self.y[::-1] * 3])
        batched = specificity.loss(p.covariance(z), z)
        for i in range(2):
            single = specificity.loss(p.covariance(z[i]), z[i])
            for k in single:
                self.assertAlmostEqual(single[k], batched[k][i])

    def test_resample(self):
        fixed = {"mean": np.square(self.y)}
        sims = evaluate.bootstrap([self.x], self.y, fixed, n=3)
        for k in sims:
            self.assertEqual(sims[k].shape, (3, 13, 5))

    def test_demo(self):
        self.assertEqual(demo.render(), (demo.HERE / "demo.html").read_text())
        self.assertNotIn("@@", demo.render())
        self.assertNotIn("<script src", demo.render())

    def test_replay(self):
        self.assertFalse(replay.matches([1], [True]))
        self.assertFalse(replay.matches({"x": 1.0}, {"x": 1.0001}))
        self.assertTrue(replay.matches([1.0], [1.0 + 1e-13]))
