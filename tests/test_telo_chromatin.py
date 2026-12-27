"""Local synthetic checks and archived aggregate invariants. No study inputs required."""

import itertools
import json
import unittest
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_chromatin as m
from studies.telomere.chromatin import distance, evaluate, power, replay
from studies.telomere.chromatin import sources as s


class Extraction(unittest.TestCase):
    def test_coverage_union(self):
        np.testing.assert_allclose(
            s.coverage(np.array([-5, 100, 230, 500]), np.array([130, 190, 310, 1010])),
            [0.84, 0.24, 1, 1],
        )
        with self.assertRaises(ValueError):
            s.coverage(np.array([1]), np.array([-1]))

    def test_orientation(self):
        score, ix, nt, shift = s.recover(b"CCGACCCGACCCGA", 3, np.array([1, 6, 11]))
        self.assertEqual((score, nt, shift), (1, b"A", -1))
        np.testing.assert_array_equal(ix, [0, 5, 10])

    def test_run_edges(self):
        intact, core = s.track(b"C" * 12 + b"TTAGGG" * 3 + b"C" * 1100, 12)
        self.assertEqual((intact.sum(), core.sum()), (18, 6))
        self.assertTrue(core[6:12].all())

    def test_order(self):
        x = s.order(b"AC" * 500, 0)
        self.assertEqual(x.shape, (4, 27))
        np.testing.assert_allclose(x[:, 1], 125 / 249)
        np.testing.assert_allclose(x[:, :16].sum(1), 1)

    def test_thin(self):
        for n in range(4, 11):
            label = np.arange(n) < 3
            for k in range(2, n + 1):
                means = [np.mean(x) for x in itertools.combinations(label, k)]
                self.assertAlmostEqual(np.var(means), power.variance(3 / n, n, k))

    def test_rotation(self):
        labels = np.arange(23) % 3 == 0
        mask = np.arange(23) % 2 == 0
        self.assertAlmostEqual(
            s.cyclic_variance(labels, mask),
            np.var([labels[np.roll(mask, i)].mean() for i in range(23)]),
        )

    def test_duplicates(self):
        self.assertEqual(s.unique({b"r": 2}, [(b"r", 1, np.ones(2))]), {})


class Forecast(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        g, c = np.indices((6, 4))
        x = rng.normal(size=(24, 70))
        self.panel = m.Panel(x, x[:, 9].copy(), g.ravel(), np.arange(24), c.ravel())

    def test_double_exclusion(self):
        p = self.panel

        def score():
            return m.predict(p, True, {"local": [9]})["local"][0]

        a = score()
        self.assertAlmostEqual(a, p.y[0], delta=0.001)
        p.y[(p.sample == 0) | (p.chromosome == 0)] += 80
        self.assertEqual(a, score())

    def test_transfer_exclusion(self):
        p = self.panel

        def slope():
            return distance.train(p, [p], {"x": [9]})[0][0, 0]["x"][0]

        a = slope()
        p.y[(p.sample == 0) | (p.chromosome == 0)] -= 500
        self.assertEqual(a, slope())

    def test_weight(self):
        p = self.panel
        p.end[:4] = [0, 1, 1, 1]
        e = np.zeros((24, 1))
        e[0] = 4
        a = evaluate.group_loss(p, e, np.ones(24, bool))
        self.assertAlmostEqual(a[0, 0], 2)
        self.assertAlmostEqual(a.mean(), 1 / 3)

    def test_conditioning(self):
        p = self.panel
        block, n, *_ = m.moments(p)
        k = m.candidates(block.sum((0, 1)) / n.sum(), [9])
        np.testing.assert_allclose(k[:, 0], 1 / (1 + m.PENALTIES))

    def test_no_oracle(self):
        for cols in [
            m.MODELS["linked"],
            *power.MODELS.values(),
            *distance.MODELS.values(),
        ]:
            self.assertFalse(set(cols) & set(m.ORACLE[-4:]))


class Results(unittest.TestCase):
    def test_documents(self):
        for file, k in [("PLAN", evaluate), ("POWER", power), ("DISTANCE", distance)]:
            self.assertEqual(
                sha256((s.HERE / (file + ".md")).read_bytes()).hexdigest(), k.PLAN
            )

    def test_invariants(self):
        study = json.loads((s.HERE / "power.json").read_text())
        for v in study["results"]:
            self.assertEqual(v["samples"], 21)
            for method in ("circular", "thin"):
                np.testing.assert_allclose(
                    v[method]["pairs"]["saved"], v["full"]["pairs"]["saved"]
                )
            self.assertAlmostEqual(
                v["advantage"][0],
                v["full"]["pairs"]["saved"][0] - v["interior"]["pairs"]["saved"][0],
            )

    def test_replay_schema(self):
        self.assertFalse(replay.matches({"n": 0}, {"n": False}))
        self.assertFalse(replay.matches([1.0], [1.0001]))
        self.assertTrue(replay.matches([1.0], [1.0 + 1e-12]))
