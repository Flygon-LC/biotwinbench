"""Offline synthetic controls for the Swedish twin forecast."""

import unittest
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from biotwinbench.simulators import telomere_forward as sim
from studies.telomere.forward import check, demo, evaluate, identity, replay, sources


class RegressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(314)
        self.g = np.repeat(np.arange(40), 2)
        self.b = np.column_stack([np.ones(80), rng.normal(size=(80, 3))])
        self.m = rng.normal(size=80).reshape(40, 2).repeat(2, axis=0)
        self.m[1::2] = self.m[1::2, ::-1]
        self.y = self.b[:, 1] + 0.3 * self.m[:, 0] + rng.normal(size=80)
        self.f = sim.folds(self.g)
        self.count = np.ones((1, 80))

    def test_covariance(self):
        for k in (0, sim.K, 0.9):
            slopes = np.linalg.solve([[1, k], [k, 1]], [0.4, k])
            assert_allclose(sim.family_update(*self.m.T, 0.4, k), self.m @ slopes)
        with self.assertRaises(ValueError):
            sim.family_update(1, 1, 0.3, 1)

    def test_keep_families(self):
        assert_array_equal(self.f[::2], self.f[1::2])
        count = evaluate.samples(self.g, np.random.default_rng(1), 12)
        assert_array_equal(count[:, ::2], count[:, 1::2])
        assert_array_equal(count.sum(1), 80)
        with self.assertRaises(ValueError):
            sim.folds([1, 2, 3])

    def test_ols_against_direct_design(self):
        out, scale = sim.forecasts(self.b, self.m, self.y, self.f, self.count)
        for kind, n in [("own", 1), ("paired", 2), ("trend", 0)]:
            x = np.column_stack([self.b, self.m[:, :n]])
            for i in range(5):
                t = self.f != i
                w = np.linalg.lstsq(x[t], self.y[t], rcond=None)[0]
                assert_allclose(out[kind][0, ~t], x[~t] @ w, atol=1e-11)
        m = self.m.copy()
        m[self.f == 1, 1] += 2
        alt, _ = sim.forecasts(self.b, m, self.y, self.f, self.count)
        ix = self.f == 1
        assert_allclose((alt["imported"] - out["imported"])[:, ix], 2 * scale[:, ix])

    def test_future_blind(self):
        y = self.y.copy()
        test = self.f == 2
        y[test] += 300

        def simulate(y):
            out, _ = sim.forecasts(self.b, self.m, y, self.f, self.count)
            return np.column_stack(
                [
                    *(v[0] for v in out.values()),
                    sim.paired_ridge(
                        self.b, self.m, y, self.g, self.f, "paired", True, True
                    ),
                ]
            )

        assert_allclose(simulate(y)[test], simulate(self.y)[test])

    def test_frequency_weights(self):
        x = np.column_stack([self.b, self.m])
        freq = np.random.default_rng(71).integers(0, 4, size=(2, len(x)))
        beta, intercept = sim.weighted(x, self.y, freq)
        for i, w in enumerate(freq):
            ids = np.repeat(np.arange(len(x)), w)
            expected = sim.ridge(x, self.y, ids, np.arange(len(x)))
            assert_allclose(x @ beta[i].T + intercept[i], expected, atol=1e-11)

    def test_tuning(self):
        x = sim.state_design(self.b, self.m, "paired")
        tune = sim.tune(x, self.y, self.g, self.f)
        hat = sim.bootstrap_ridge(x, self.y, self.g, self.f, self.count)
        assert_allclose(hat[0], tune)
        plain = sim.paired_ridge(self.b, self.m, self.y, self.g, self.f, "paired")
        assert_allclose(plain[:, 0], tune)
        for i in range(5):
            t = self.f != i
            alt = x.copy()
            alt[~t, -2:] = x[~t, :-3:-1]
            pred = sim.ridge(alt, self.y, t, ~t)
            self.assertLess(np.min(np.abs(pred - plain[~t, 1, None]).max(0)), 1e-10)

    def test_mean_invariant(self):
        a = sim.paired_ridge(self.b, self.m, self.y, self.g, self.f, "mean")
        assert_allclose(a[:, 0], a[:, 1])


class SourceTests(unittest.TestCase):
    def setUp(self):
        def series(start):
            return np.array(
                [[age, 1, i, ts, 2, 3, 4, 5] for i, (age, ts) in enumerate(start)],
                float,
            )

        self.data = {
            10: {
                1: series([(60, 1), (65, 2), (65.9, 3), (66, 4), (70, 5)]),
                2: series([(61, 2), (67, 3)]),
            }
        }

    def test_elapsed_after_both(self):
        panel = sources.build(self.data)
        assert_allclose(panel.target, np.log([4, 3]))
        assert_allclose(panel.gap, [5, 6])
        assert_allclose(panel.markers, np.log([[1, 2], [2, 1]]))

    def test_different_followup(self):
        self.data[10][2][1, 0] += 0.1
        self.assertEqual(len(identity.aligned(self.data)), 0)
        self.assertEqual(len(sources.build(self.data).family), 2)

    def test_missing(self):
        self.data[10][2][1, 3] = np.nan
        self.assertEqual(len(sources.build(self.data).family), 1)
        self.assertEqual(len(sources.build(self.data, True).family), 2)
        self.assertEqual(len(identity.aligned(self.data)), 0)

    def test_aligned(self):
        out = identity.aligned(self.data)
        assert_allclose(out[0, :, 0], np.log([0.5, 4 / 3]))
        self.assertEqual(len(identity.aligned(self.data, excluded={10})), 0)

    def test_order(self):
        for a, b, c, d in product(range(3), repeat=4):
            v = identity.scores(np.array([[a - b, c - d]]))
            self.assertEqual(v[0] * 2, check.order((a, c), (b, d)))
        self.assertIsNone(check.order((None, 0), (1, 2)))

    def test_two_sided(self):
        d = np.array([2, -2, 0, 1, 1, 2, 1])
        p = np.mean(
            [abs(np.dot(d, s)) >= abs(sum(d)) for s in product([-1, 1], repeat=len(d))]
        )
        self.assertEqual(check.two_sided(d.tolist()), p)

    def test_source_identity(self):
        self.assertEqual(sources.DIGEST, check.DIGEST)
        self.assertEqual(
            sources.PLAN,
            sha256(
                Path(sources.__file__).with_name("PLAN.md").read_bytes()
            ).hexdigest(),
        )

    def test_replay_tolerance(self):
        self.assertFalse(replay.matches({"a": 1}, {"a": True}))
        self.assertFalse(replay.matches([1.0], [1.01]))
        self.assertTrue(replay.matches([1.0], [1.0 + 1e-12]))

    def test_demo(self):
        page = demo.render()
        self.assertNotIn("@@", page)
        self.assertEqual(page.count('class="case"'), 4)
        self.assertEqual(page, (demo.HERE / "demo.html").read_text())


class FamilyStateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(343)
        self.x, self.y = rng.normal(size=(2, 50, 2))
        self.b = rng.normal(size=(50, 3))
        self.f = sim.folds(np.arange(50))

    def fit(self, x, y):
        return sim.shared_gap(x, y, self.b, self.f, np.ones((1, 50)))

    def test_exchangeable(self):
        a = self.fit(self.x, self.y)
        mask = np.arange(50) % 3 == 0

        def swap(z):
            q = z.copy()
            q[mask] = z[mask, ::-1]
            return q

        alt = self.fit(swap(self.x), swap(self.y))
        for k, v in a.items():
            assert_allclose(swap(v[0]), alt[k][0], atol=1e-11)
        assert_allclose(a["both"].mean(2), a["no_gap"][:, :, 0])
        assert_allclose(a["no_gap"][:, :, 1], a["no_gap"][:, :, 0])

    def test_gap_leakage(self):
        a = self.fit(self.x, self.y)
        y = self.y.copy()
        y[self.f == 0] += np.array([-51, 69])
        b = self.fit(self.x, y)
        for k in a:
            assert_allclose(a[k][:, self.f == 0], b[k][:, self.f == 0])

    def test_different_families(self):
        from studies.telomere.forward import match

        a = np.zeros((50, 2, 2, 4))
        a[:, 0, :, 3] = self.x
        a[:, 1, :, 3] = self.y
        out = match.match(a, np.ones((20, 50)))
        total = 0
        for i in range(50):
            for j in range(i):
                for l, r in product(range(2), repeat=2):
                    total += (
                        check.order(
                            (self.x[i, l], self.y[i, l]), (self.x[j, r], self.y[j, r])
                        )
                        / 2
                    )
        self.assertEqual(out["comparisons"], 4900)
        self.assertAlmostEqual(out["unrelated"][0], total / 4900)
        self.assertAlmostEqual(
            out["twins"][0],
            identity.scores(
                np.stack([np.diff(self.x).ravel(), np.diff(self.y).ravel()], 1)
            ).mean(),
        )
