"""Synthetic and aggregate invariants for the replication timing transfer."""

import hashlib
import json
import unittest

import numpy as np

from biotwinbench.simulators import telomere_timing as m
from studies.telomere.timing import age, evaluate, replay
from studies.telomere.timing import sources as s


class Timing(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(12, 4))
        self.h = rng.normal(size=(2, 12))

    def test_ranks(self):
        x = np.array([3, 1, 1, 9])
        np.testing.assert_allclose(m.relative(x, x), [0.625, 0.25, 0.25, 0.875])

    def test_exclusion(self):
        a = m.forecast(self.x, self.h)
        self.h[:, :2] = 1000
        b = m.forecast(self.x, self.h)
        np.testing.assert_allclose(a[:2], b[:2])

    def test_prior_swap(self):
        a = m.forecast(self.x, self.h, True, exchange=True)
        self.h[:, :2] = self.h[:, 1::-1].copy()
        b = m.forecast(self.x, self.h, True)
        np.testing.assert_allclose(a[:2], b[:2])

    def test_unseen_slope(self):
        b = age.holdout(self.x, self.h[0])
        self.h[0, :2] *= -100
        np.testing.assert_allclose(b[:2], age.holdout(self.x, self.h[0])[:2])

    def test_train_scale(self):
        a = m.grid(self.x[:8], self.h[0, :8], self.x[8:])
        self.x[:] *= 12
        b = m.grid(self.x[:8], self.h[0, :8], self.x[8:])
        np.testing.assert_allclose(a, b)

    def test_balance(self):
        # Replicating every control column equally rescales the Gram matrix.
        # The first five grid values shift by a decade except the first jump.
        x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float)
        a = m.grid(x, x[:, 1], x, True)
        z = x[:, [0] * 10 + [1]]
        b = m.grid(z, x[:, 1], z, True)
        np.testing.assert_allclose(a[:, 1:5], b[:, 2:6])

    def test_singularity(self):
        self.x[:, 2:] = 1
        self.x[:, 0] = self.x[:, 1]
        self.assertTrue(
            np.isfinite(m.forecast(self.x, self.h, True, balanced=True)).all()
        )

    def test_direct_only(self):
        self.h[1] = self.h[0]
        a = m.forecast(self.x[:, :0], self.h, True)
        self.assertGreater(np.corrcoef(a, self.h[1])[0, 1], 0.85)
        with self.assertRaises(ValueError):
            m.forecast(self.x, self.h, exchange=True)

    def test_arm_roster(self):
        self.assertEqual(len(s.ARMS), 34)
        with self.assertRaises(ValueError):
            s.order(s.SECOND + " 1p")
        self.assertEqual(len(s.order(s.FIRST)), 34)

    def test_sources(self):
        for name, digest in [
            ("PLAN", evaluate.PLAN),
            ("AGE", age.PLAN),
            (
                "PENALTY",
                "9f3f37b9a2a73aec47e11c0337ba43bf10ca54e56551f5afec4f24f89c1a2c80",
            ),
        ]:
            self.assertEqual(
                hashlib.sha256((s.HERE / (name + ".md")).read_bytes()).hexdigest(),
                digest,
            )

    def test_archive(self):
        load = lambda k: json.loads((s.HERE / (k + ".json")).read_text())
        a, b = load("checks"), load("results")
        rows = a["earlier"]
        resolved = [row for row in rows if row[2] != "tie"]
        self.assertEqual(len(resolved), b["direction_n"])
        self.assertTrue(all(len(set(row)) == 1 for row in resolved))
        self.assertEqual(b["models"]["copy"]["permutation"], 2 ** -len(resolved))
        self.assertFalse(replay.matches([1.0], [1.01]))

    def test_fair_pairs(self):
        targets = np.array([1.0, 2.0, 2.0, 1.0, 1.0, 1.0])
        predictions = m.relative(targets, targets)
        np.testing.assert_allclose(predictions.mean(), 0.5)
        np.testing.assert_allclose(m.relative(-targets, -targets), 1 - predictions)
