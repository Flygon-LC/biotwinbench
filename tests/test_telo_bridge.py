"""All generated observations below are synthetic. Tests require no network."""

import unittest
from dataclasses import replace
from itertools import permutations

import numpy as np

from biotwinbench.simulators import telomere_bridge as m
from studies.telomere.bridge import align, cross, inputs, pool, replay, weight


def sample(seed, n):
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(n), 1 + np.arange(n) % 3)
    times = 50 + np.cumsum(rng.uniform(1, 6, (len(who), 4)), axis=1)
    x = rng.uniform(0.01, 0.04, times.shape)
    group = who % 6
    x[:, 3] = x[:, 2] + (group + 1) * 0.001 * (times[:, 3] - times[:, 2])
    return m.Panel(who, group, times, x, rng.normal(size=(len(who), 3)))


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.a = sample(172, 24)
        self.b = sample(102, 16)
        self.z = np.arange(6, dtype=float) / 4

    def test_weights(self):
        q = self.a
        counts = np.arange(q.size)
        np.testing.assert_allclose(
            np.bincount(q.person, q.weights(counts)), counts / counts.sum()
        )
        for bad in [-counts, counts[:-1], counts * 0]:
            with self.assertRaises(ValueError):
                q.weights(bad)

    def test_reject_invalid(self):
        a = self.a
        for kw in [
            {"person": a.person.astype(float)},
            {"person": a.person + 1},
            {"group": -a.group},
            {"times": a.times[:, ::-1]},
            {"values": a.values + 1},
        ]:
            with self.assertRaises(ValueError):
                replace(a, **kw)

    def test_forecast_independent_of_future(self):
        a, b, z = self.a, self.b, self.z
        t = b.times.copy()
        t[:, 2:] += 5
        y = b.values.copy()
        y[:, 2:] = 0
        other = replace(b, times=t, values=y)
        for k, u in a.designs(z).items():

            def fit(q, u=u, k=k):
                return m.predict(
                    u, q.designs(z)[k], a.rates()[:, 2], a.person, a.weights()
                )[0]

            np.testing.assert_array_equal(fit(b), fit(other))

    def test_other_markers_do_not_need_follow_up(self):
        val = lambda x: (x, 0, x)
        main = {i: val(0.03) for i in range(5)}
        other = {0: val(0.02), 1: val(0.04)}
        person = {("a", 1): main, ("b", 2): other, ("c", 3): {4: val(0.4)}}
        q = inputs.panel([person], ["a"])
        np.testing.assert_array_equal(q.times, [[0, 1, 3, 4]])
        np.testing.assert_allclose(q.others, [[1, 0.04, 0.02]])
        other[4] = val(0.6)
        np.testing.assert_array_equal(inputs.panel([person], ["a"]).others, q.others)

    def test_split_cannot_separate_same_person(self):
        a = self.a
        u = a.designs(self.z)["history"]
        for bad in [np.arange(len(a.person)) % 5, a.person % 4]:
            with self.assertRaises(ValueError):
                m.predict(u, u, a.rates()[:, 2], a.person, a.weights(), fixed=bad)

    def test_independent_least_squares(self):
        a, b, z = self.a, self.b, self.z
        for raw in [False, True]:
            for k in ["history", "identity"]:
                y = weight.truth(a, "change" if raw else "transformed")
                pred, _ = m.predict(
                    a.designs(z, raw)[k], b.designs(z, raw)[k], y, a.person, a.weights()
                )
                compare = weight.reference(
                    a,
                    b,
                    z,
                    "change" if raw else "transformed",
                    align.split(a),
                    k == "identity",
                )
                np.testing.assert_allclose(pred, compare, atol=1e-9)

    def test_omit_both_matches_physical_subsets(self):
        a, b, z = self.a, self.b, self.z
        direct = align.test_subset(a, b, z, False, a.person != 1, b.person != 3)
        for x, y, i, j, v in [(a, b, 1, 3, direct[0]), (b, a, 3, 1, direct[1])]:
            self.assertAlmostEqual(align.deletions(x, y, z, False)[i, j], v)

    def test_mappings(self):
        a, b, z = self.a, self.b, self.z
        p = np.array(list(permutations(range(6))))
        scores = align.mappings(a, b, z, False, np.arange(6), p)
        self.assertEqual(scores.shape, (720,))
        self.assertAlmostEqual(
            scores[0],
            align.advantage(align.refit(a, b, z, False, align.split(a)), b.weights()),
        )

    def test_maximin(self):
        out = weight.envelope(np.array([[1.0, 1.0], [2.0, 1.0]]))
        self.assertAlmostEqual(out["best_minimum"], 0.25)
        self.assertAlmostEqual(out["weight"], 0.5)
        self.assertEqual(
            weight.envelope(np.array([[-1.0, 1.0], [2.0, 0.5]]))["weight"], 0
        )

    def test_pool_predictions(self):
        a, b, z = self.a, self.b, self.z
        pred, choice = pool.ensemble(a, b, z)
        scores = pool.refit(a, b, z, choice, np.ones(a.size))
        for k in pool.NAMES:
            self.assertAlmostEqual(choice[k].sum(), 1.0)
            np.testing.assert_allclose(pred[k], scores[k], atol=1e-9)

    def test_crossed_indexing(self):
        x = np.array([[1, 3, 5], [6, 8, 10.0]])
        y = np.array([[2, 4, 6], [7, 9, 11.0]])
        d = cross.describe(x, y)
        self.assertEqual(d["one_both"]["count"], 3)
        self.assertEqual(d["pair_both"]["count"], 2)
        self.assertEqual(d["pair_both"]["minimum"], 1.5)
        self.assertEqual(d["pair_test"]["minimum"], 6.0)
        self.assertEqual(d["one_test"]["minimum"], 8.0)

    def test_offline_archive(self):
        self.assertFalse(any(replay.check()["results"]["passes"].values()))
