"""Identification tests independent of latent-class names and row order."""

import json
import unittest
from itertools import combinations
from math import fsum
from random import Random
from unittest.mock import patch

from biotwinbench.challenge import paired_blind
from biotwinbench.challenge.paired_blind import cases, operators, recover, _mul
from biotwinbench.challenge.rounds import check, task_for


class TestPairs(unittest.TestCase):
    def test_linear_recovery_of_lost_pairs(self):
        rng = Random(312)

        # Independent model with 8 classes and NO diagonally preferred batches.
        def distribution(n):
            xs = [rng.uniform(0.02, 1.0) for _ in range(n)]
            return [x / fsum(xs) for x in xs]

        profiles = [distribution(11) for _ in range(8)]
        coeff = [distribution(8) for _ in range(8)]
        pairs = [(i, j) for i, j in combinations(range(11), 2) if 3 <= j - i <= 8]
        rng.shuffle(pairs)

        def prob(row, i, j):
            return fsum(x * p[i] * p[j] for x, p in zip(row, profiles))

        batches = []
        for row in coeff:
            raw = [prob(row, i, j) for i, j in pairs]
            batches.append([x / fsum(raw) for x in raw])
        ps, w = operators({"pairs": pairs, "batches": batches})
        for i in range(11):
            for j in range(i, min(i + 3, 11)):
                recovered = _mul(ps[i], _mul(ps[j], w))
                for b, row in enumerate(coeff):
                    self.assertAlmostEqual(
                        recovered[b][0] / w[b][0], prob(row, i, j), places=9
                    )

    def test_prediction_ignores_small_panels_and_is_stable(self):
        for seed in (7, 19, 125):
            (case,) = cases(seed)
            obs = json.loads(json.dumps(case.observations))
            del obs["small_panels"]
            obs["batches"] = [[round(v, 14) for v in row] for row in obs["batches"]]
            prediction = recover(obs)
            for key, gold in case.values.items():
                self.assertAlmostEqual(
                    prediction[key], gold, delta=case.tolerances[key] / 10
                )
            results = check(case, task_for("reconstruction", case))
            self.assertTrue(results.pop("oracle"))
            self.assertEqual(len(results), 9)
            self.assertFalse(any(results.values()))

    def test_nonidentifiable_batches_rejected(self):
        (case,) = cases(8)
        obs = case.observations
        obs["batches"][3] = obs["batches"][1]
        with self.assertRaises(ValueError):
            recover(obs)

    def test_retry_uses_next_candidate_from_same_seed(self):
        rng = Random(42)
        paired_blind._generate(rng)
        second, gold = paired_blind._generate(rng)
        with patch.object(paired_blind, "recover", side_effect=[ValueError("Insufficient rank"), gold]):
            case, = cases(42)
        self.assertEqual(case.observations, second)
        self.assertEqual(case.values, gold)
        with patch.object(paired_blind, "recover", side_effect=ValueError("Insufficient rank")) as retry:
            with self.assertRaisesRegex(ValueError, "link_b1.*16 attempts"):
                cases(42)
            self.assertEqual(retry.call_count, 16)
