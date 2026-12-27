"""Synthetic checks and public aggregate invariants for TeloBench renewal."""

import itertools
import unittest
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_renew as m
from studies.telomere.renew import ceiling, evaluate, offset, replay, sources


class TestRenew(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.x = rng.normal(size=(50, 3))
        self.z = rng.uniform(size=50)
        self.y = self.x[:, 1] + 2 * self.z + rng.normal(size=50)
        self.f = m.partition(50, 57)

    def test_ties(self):
        np.testing.assert_allclose(
            m.ranks(np.array([7.0, 5.0, 5.0, 9.0])), [0.625, 0.25, 0.25, 0.875]
        )
        np.testing.assert_allclose(m.ranks(np.ones(3)), 0.5)

    def test_finite(self):
        with self.assertRaises(ValueError):
            m.ranks(np.array([0, np.nan]))
        with self.assertRaises(ValueError):
            m.features(self.x, self.z + 1)

    def test_rank_transport(self):
        a = m.features(self.x, self.z)
        b = m.features(self.x + 5, self.z**2)
        p = m.transfer(a, self.y, self.f, a)
        q = m.transfer(a, self.y, self.f, b)
        np.testing.assert_allclose(q["signal"], p["signal"] + 5)
        np.testing.assert_allclose(q["noOffset"], p["signal"])

    def test_import_no_target_labels(self):
        d = {"x": self.x, "z": self.z, "y": self.y}
        dest = {"x": self.x, "z": self.z}
        indices = np.arange(50)
        p = offset.imports(d, dest, indices, indices, self.f)
        dest["y"] = self.y * 9
        q = offset.imports(d, dest, indices, indices, self.f)
        for k, v in p.items():
            np.testing.assert_array_equal(v, q[k])

    def test_local_holdout(self):
        a = m.local(self.x, self.z, self.y, self.f)
        changed = self.y.copy()
        changed[self.f == 2] += 20
        b = m.local(self.x, self.z, changed, self.f)
        for k, v in a.items():
            np.testing.assert_array_equal(v[self.f == 2], b[k][self.f == 2])

    def test_refit(self):
        for p in (1, 3, 9):
            x = np.tile(self.x[:10], (1, 3))[:, :p].copy()
            if p > 1:
                x[:, 1] = 1.0
            y = self.y[:10]
            np.testing.assert_allclose(
                offset.loo(x, y, x), m.predict(x, y, x, np.arange(10)), atol=1e-10
            )

    def test_distinct(self):
        with self.assertRaises(ValueError):
            m.predict(self.x, self.y, self.x, np.zeros(50))

    def test_enumerate_every_panel(self):
        y = self.y[:7]
        p = self.z[:7]
        for n in range(1, 7):
            losses = []
            for cal in itertools.combinations(range(7), n):
                keep = np.isin(np.arange(7), cal)
                e = m.recalibrate(p[~keep], p[keep] - y[keep]) - y[~keep]
                losses.append(np.mean(e**2))
            self.assertAlmostEqual(
                m.expected_error(p - y, n), np.mean(losses), places=12
            )
        self.assertAlmostEqual(m.expected_error(p - y, 0), np.mean((p - y) ** 2))

    def test_calibrated_loss_ignores_offsets(self):
        self.assertAlmostEqual(
            m.expected_error(self.y, 10), m.expected_error(self.y + 7, 10)
        )
        self.assertNotAlmostEqual(
            m.expected_error(self.y, 0), m.expected_error(self.y + 7, 0)
        )

    def test_invalid_budget(self):
        for n in (0.1, -1, len(self.y)):
            with self.assertRaises(ValueError):
                m.expected_error(self.y, n)
        with self.assertRaises(ValueError):
            m.recalibrate(self.y, np.array([]))

    def test_order(self):
        self.assertEqual(evaluate.accuracy(self.y, self.y), 100)
        self.assertEqual(evaluate.accuracy(self.y, -self.y), 0)
        self.assertEqual(evaluate.accuracy(self.y, self.y * 0), 50)

    def test_cache_location(self):
        with self.assertRaises(ValueError):
            sources.read(Path(__file__).parent)

    def test_archive(self):
        d = replay.check()
        self.assertFalse(d["results"]["cll"])
        self.assertFalse(d["results"]["germany"])
        self.assertEqual(d["results"]["tests"]["spain_uk"]["n"], 460)
        self.assertEqual(d["results"]["tests"]["uk_spain"]["n"], 90)

    def test_hindsight(self):
        loss, rank = ceiling.oracle(self.x, self.y)
        full = np.column_stack((np.ones(len(self.x)), self.x))
        prediction = full @ np.linalg.pinv(full) @ self.y
        self.assertAlmostEqual(loss, np.mean((prediction - self.y) ** 2))
        self.assertEqual(rank, 4)
        self.assertLessEqual(ceiling.oracle(m.expand(self.x), self.y)[0], loss)

    def test_raw_scores_ignore_batch_size(self):
        a = m.features(self.x, self.z)
        b = m.features(self.x[:12], self.z[:12])
        p = m.transfer(a, self.y, self.f, a)
        q = m.transfer(a, self.y, self.f, b)
        np.testing.assert_allclose(p["rawSignal"][:12], q["rawSignal"])
