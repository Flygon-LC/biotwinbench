"""Direct checks against explicit colony pairs and the archived comparisons."""

import itertools
import json
import unittest

import numpy as np

from biotwinbench.simulators import telomere_colony as sim
from studies.telomere.colonylink import evaluate, mixture


class ColonyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(91)
        self.data = self.rng.normal(size=(10, 4))

    def test_pairs(self):
        x = sim.expand(self.data)
        differences = np.array([a - b for a, b in itertools.combinations(x, 2)])
        np.testing.assert_allclose(
            sim.pair_moment(self.data),
            differences.T @ differences / len(differences),
            atol=1e-14,
        )

    def test_sign_refits(self):
        self.data[:, 3] = self.data[:, 2]
        m = sim.pair_moment(self.data)
        self.assertGreater(sim.estimate(m, "free", 0.2)[2], 0)
        np.testing.assert_array_equal(
            sim.estimate(m, "linked", 0.2), sim.estimate(m, "total", 0.2)
        )
        null = evaluate.scramble(np.stack([m] * 4), [[self.data]], 31)
        self.assertEqual(null["fraction_worse"], 0)
        self.assertAlmostEqual(null["null_median"], null["observed"])

    def test_held_outcome(self):
        train = sim.donors([[self.rng.normal(size=(6, 4))] for _ in range(6)])
        a = sim.pair_moment(self.data)
        b = self.data.copy()
        b[:, 3] += b[:, 1] * 3
        for name in sim.MODELS:
            # Last donor's predictions use precisely the other six people.
            w, _ = sim.fit(train, name)
            for held in (a, sim.pair_moment(b)):
                errors = sim.within(np.concatenate((train, held[None])), name)
                self.assertAlmostEqual(errors[-1], w @ held @ w)

    def test_split(self):
        g = {"a": self.data[:1], "b": self.data[1:5], "c": self.data[5:]}
        t, w, b, s, d, f = mixture.parts(g)
        x = sim.expand(self.data)
        means = np.vstack(
            [
                np.tile(x[k].mean(0), (len(x[k]), 1))
                for k in (slice(0, 1), slice(1, 5), slice(5, 10))
            ]
        )
        i, j = np.triu_indices(len(x), 1)
        delta = means[i] - means[j]
        same = np.array(list("abbbbccccc"))
        pairs = (x[i] - x[j])[same[i] == same[j]]
        np.testing.assert_allclose(t, w + b, atol=1e-14)
        np.testing.assert_allclose(t, s + d, atol=1e-14)
        np.testing.assert_allclose(b, delta.T @ delta / len(i), atol=1e-14)
        np.testing.assert_allclose(s, pairs.T @ pairs / len(i), atol=1e-14)
        self.assertAlmostEqual(f, len(pairs) / len(i))

    def test_singletons(self):
        t, w, b, s, d, f = mixture.parts({i: self.data[i : i + 1] for i in range(3)})
        for m in (s, w):
            np.testing.assert_array_equal(m, np.zeros_like(t))
        for m in (b, d):
            np.testing.assert_array_equal(m, t)
        self.assertEqual(f, 0)
        with self.assertRaises(ValueError):
            sim.pair_moment(self.data[:1])
        with self.assertRaises(ValueError):
            sim.fit([t], "linked")

    def test_archive(self):
        a, b = [
            json.loads((evaluate.HERE / f"{file}.json").read_text())
            for file in ("results", "mixture")
        ]
        self.assertFalse(a["signal"])
        self.assertFalse(a["superior"])
        for name in evaluate.STUDIES:
            self.assertEqual(
                a[name]["test"]["colonies"], b["primary_inventory"][name]["colonies"]
            )
            linked = b["all_states"][name]["linked"]
            self.assertEqual(
                a[name]["sensitivity"]["no_state"]["gain"], linked["total"]["gain"]
            )
            self.assertLess(linked["zero"]["gain"], 0)
            self.assertGreater(linked["total"]["interval"][0], 0)
            self.assertLess(a[name]["within"]["linked_vs_total"]["gain"], 0)
