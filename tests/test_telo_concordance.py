import json
import unittest
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_concordance as m
from studies.telomere.concordance import evaluate

BASE = Path(__file__).resolve().parents[1] / "studies/telomere/concordance"


class Concordance(unittest.TestCase):
    def setUp(self):
        self.counts = np.array(
            [[[26, 1], [2, 3]], [[25, 1], [3, 3]], [[25, 2], [2, 3]]]
        )
        self.p = np.tile([0.15, 0.12, 0.14, 0.18, 0.18], (3, 1))
        self.archive = json.loads((BASE / "results.json").read_text())

    def test_pins(self):
        for name, signature in self.archive["plans"].items():
            self.assertEqual(sha256((BASE / name).read_bytes()).hexdigest(), signature)

    def test_probability(self):
        p = self.p[0, 1:]
        exact = sum(
            np.prod(np.where(hit, p, 1 - p))
            for hit in product([0, 1], repeat=4)
            if sum(hit) >= 3
        )
        self.assertAlmostEqual(m.independent(p), exact)
        self.assertAlmostEqual(m.independent(np.full(4, 0.5)), 5 / 16)

    def test_null(self):
        sample = m.no_link_null([[4, 6, 6, 6, 6]], [12], 8000)
        self.assertAlmostEqual(sample.mean(), 12 * 5 / 16, delta=0.06)
        self.assertTrue(np.all(m.no_link_null([[0, 0, 9, 9, 9]], [9], 80) == 9))

    def test_inputs(self):
        for p in [np.zeros(5), np.ones(5), np.array([0.1, 0.2]), np.full(5, np.nan)]:
            with self.assertRaises(ValueError):
                m.event(np.zeros((5, 3)), p)

    def test_conditional_bulk(self):
        a = m.just_bulk(m.exchangeable(0.7))
        self.assertAlmostEqual(a[1, 2], 0.49)
        self.assertAlmostEqual(a[0, 3], 0.7)
        self.assertTrue(np.linalg.eigvalsh(a).min() > 0)

    def test_out_of_group(self):
        changed = self.counts.copy()
        changed[0] = [[10, 17], [5, 0]]
        np.testing.assert_allclose(m.pooled(changed)[0], m.pooled(self.counts)[0])
        for c in (np.eye(5), m.exchangeable(0.5)):
            a, b = [m.shared(c, self.p, t, 10) for t in (self.counts, changed)]
            np.testing.assert_allclose(a["hits"][0], b["hits"][0])

    def test_integrator(self):
        z = m.shared(np.eye(5), self.p, self.counts, 14, 29, True)
        self.assertEqual(z["permutations"], 24)
        for i, w in enumerate(z["w"]):
            direct = m.project(m.exchangeable(w), self.p[i : i + 1], 17)
            np.testing.assert_allclose(
                direct[0], z["hits"][i] / self.counts[i].sum(axis=1), atol=0.008
            )

    def test_brier_direct(self):
        x = np.array(
            [
                [0, 0, 0, 1],
                [1, 0, 1, 0],
                [0, 1, 1, 0],
                [0, 1, 0, 0],
                [0, 1, 1, 1],
                [1, 1, 0, 1],
            ]
        )
        a = np.zeros((2,) * 4, int)
        for row in x:
            a[tuple(row)] += 1
        for group, rule in product([False, True], [0, 1]):
            errors = []
            for i, row in enumerate(x):
                same = x[:, 1 + rule] == row[1 + rule]
                if group:
                    same &= x[:, 0] == row[0]
                same[i] = False
                errors.append(
                    ((x[same, -1].sum() + 0.5) / (1 + same.sum()) - row[-1]) ** 2
                )
            self.assertAlmostEqual(m.brier(a, rule, stratify=group), np.mean(errors))

    def test_agreement(self):
        all_ = self.archive["rules"]["all"]
        self.assertEqual(all_["table"], [[[381, 5], [2, 0]], [[14, 0], [19, 18]]])
        self.assertEqual(all_["discordant"], [14, 2])
        self.assertEqual(self.archive["actual"], 25)
        self.assertEqual(self.archive["shared"]["main"]["fresh"]["rank"], 14)

    def test_sensitivity(self):
        a = np.array([self.archive["rules"]["all"]["table"]])
        z = evaluate.tipping(a, np.array([[11 / 127, 63 / 65], [7 / 127, 54 / 55]]))
        self.assertLess(z[2]["detail"], z[2]["bulk"])
        self.assertGreater(z[3]["detail"], z[3]["bulk"])
        self.assertEqual(z[6]["paired_p"], 1)
        self.assertEqual(a.sum(), 439)
