import unittest

import numpy as np

from biotwinbench.simulators import telomere_lung as sim
from studies.telomere.lung import audit, evaluate, sources


class BiopsyChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(191)
        n = 17
        self.a = np.c_[
            np.arange(1, n + 1) * 4,
            np.arange(n) % 3 != 0,
            np.exp(rng.normal(size=(n, 4))),
        ]

    def test_ties_and_censoring(self):
        p = sim.Pairs([4, 4, 5, 6, 61, 70], [1, 1, 0, 1, 1, 0], np.ones(6))
        self.assertEqual(
            set(zip(p.i, p.j)),
            {
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 2),
                (1, 3),
                (1, 4),
                (1, 5),
                (3, 4),
                (3, 5),
            },
        )
        self.assertEqual(sources.med(np.array([2, 2, 8, 9]), np.array([1, 1, 0, 1])), 2)

    def test_constant(self):
        p = sim.Pairs(self.a[:, 0], self.a[:, 1], np.ones(len(self.a)))
        flat = p.predict(np.ones(p.n))
        self.assertAlmostEqual(p.score(flat)["error"], 0.25)
        self.assertAlmostEqual(p.score(flat)["concordance"], 0.5)
        self.assertAlmostEqual(
            sim.risk_gain(self.a[:, 0], self.a[:, 1], np.ones(p.n), np.zeros(p.n)), 0
        )

    def test_invalid(self):
        with self.assertRaises(sim.NoComparisons):
            sim.Pairs([1, 2], [0, 0], [1, 1])
        with self.assertRaises(ValueError):
            sim.burden(np.array([1.0, 2.0]), np.array([1.0, -1.0]))
        with self.assertRaises(ValueError):
            sim.power_link([1, 0, 2])
        with self.assertRaises(ValueError):
            sim.relative(np.ones(2), [0], [1], -1)
        with self.assertRaises(sim.NoComparisons):
            sim.Pairs([1, 2], [1, 1], [1, 1]).fit(np.ones((2, 1)))

    def test_complement_and_scale(self):
        for h in (0.35, 1.55):
            u = self.a[:, 2]
            a, b = sim.power_link(u, h), sim.power_link(u * 71, h)
            p = sim.relative(a, 1, 2, np.e)
            self.assertAlmostEqual(p + sim.relative(b, 2, 1, np.e), 1)

    def test_weighted_ranks(self):
        w = np.array([1, 3, 2])
        v = np.array([3.0, 2.0, 2.0])
        np.testing.assert_allclose(sim.burden(v, w), [0.5 / 6, 3.5 / 6, 3.5 / 6])

    def test_weighted_training_exclusion(self):
        a = self.a
        counts = (np.arange(len(a)) % 4) + 1
        p = sim.Pairs(a[:, 0], a[:, 1], counts)
        x = a[:, 2:4]
        d = x[p.i] - x[p.j]
        actual = p.fit(x)
        expanded = np.repeat(np.arange(len(d)), p.weights.astype(int))
        for h, (i, j) in enumerate(zip(p.i, p.j, strict=True)):
            tr = expanded[
                ~np.isin(p.i[expanded], [i, j]) & ~np.isin(p.j[expanded], [i, j])
            ]
            z = d[tr]
            b = np.linalg.solve(z.T @ z + 0.1 * len(z) * np.eye(2), 0.5 * z.sum(0))
            self.assertAlmostEqual(actual[h], np.clip(0.5 + d[h] @ b, 0, 1))

    def test_explicit_control(self):
        for name, n in (("lung", 3), ("paired", 4), ("cells", 6)):
            a = self.a[:, :n]
            _, models = sim.forecasts(a, np.ones(len(a)), name)
            for k, ref in audit.reference(a, name)[0].items():
                np.testing.assert_allclose(models[k], ref, atol=1e-10)

    def test_label_change(self):
        a = self.a.copy()

        def fit():
            p, d = sim.forecasts(a, np.ones(len(a)), "lung")
            return d["local"][(p.i == 1) & (p.j == 8)].item()

        old = fit()
        a[8, 1] = 0
        a[1, 0] = 3
        self.assertAlmostEqual(fit(), old)

    def test_order(self):
        a = self.a[:, :3]

        def run(a):
            return evaluate.evaluate(a, "lung")["gain"]["lung vs local"]

        self.assertAlmostEqual(run(a), run(a[::-1]))
