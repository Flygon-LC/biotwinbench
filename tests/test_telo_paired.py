"""Check the offset, nested controls, fold isolation and pair-score identity."""

import json
import unittest
from itertools import combinations

import numpy as np

from biotwinbench.simulators import telomere_paired as sim
from studies.telomere.paired import evaluate, state, transfer


class PairedTests(unittest.TestCase):
    def test_sign_and_gap(self):
        x = np.arange(7.0)
        d = np.column_stack((x, 5.0 - x))
        np.testing.assert_array_equal(sim.fit(d, "linked"), sim.fit(d, "mean"))
        np.testing.assert_allclose(
            sim.predict(sim.fit(d, "free"), x), 5 - x, atol=1e-12
        )
        d[:, 1] = x + 0.4
        for m in ("linked", "gap", "robust", "quadratic"):
            np.testing.assert_allclose(
                sim.predict(sim.fit(d, m), x), x + 0.4, atol=1e-10
            )
        with self.assertRaises(ValueError):
            sim.fit(np.ones((9, 2)), "gap")

    def test_holdout(self):
        rng = np.random.default_rng(109)
        x = rng.normal(size=(62, 3))
        y = x[:, 0] + rng.normal(size=len(x))
        fold = np.arange(len(x)) % 5
        for q in (False, True):
            base = sim.crossfit(x, y, fold, q)
            z = y.copy()
            z[fold == 2] *= 1000
            also = sim.crossfit(x, z, fold, q)
            np.testing.assert_allclose(base[fold == 2], also[fold == 2], atol=1e-10)
            shifted = sim.crossfit(x, y + 3, fold, q)
            np.testing.assert_allclose(shifted, base + 3, atol=1e-10)

    def test_pair_identity(self):
        y = np.arange(12.0) ** 2
        e = y - 3 * np.arange(12.0)

        def loss(a):
            return sum((i - j) ** 2 for i, j in combinations(a, 2))

        v = transfer.all_pairs(y, e)
        self.assertAlmostEqual(v["gain"], 100 * (1 - loss(e) / loss(y)))

    def test_exact_offset(self):
        status = np.arange(20) % 2
        fold = np.arange(20) % 5
        y = 3 + status * state.OFFSET
        errors = transfer.fold_errors(y, status, fold, {"fixed": state.OFFSET})
        self.assertAlmostEqual(errors["fixed"], 100.0)
        self.assertAlmostEqual(errors["free"], 100.0)

    def test_shuffle_preserves_groups(self):
        group = np.arange(100) % 2
        stats = evaluate.shuffle(group, group + 1, [0, 1, 0], group)
        self.assertEqual(stats["fraction_worse"], 0)

    def test_archive(self):
        a, b = [
            json.loads((evaluate.HERE / (s + ".json")).read_text())
            for s in ("results", "state")
        ]
        self.assertFalse(a["signal"])
        self.assertTrue(b["signal"])
        self.assertFalse(b["superior"])
        for k, d in b["studies"]["tumor"].items():
            self.assertGreater(d["increment"]["interval"][0], 0)
            self.assertLess(b["studies"]["saliva"][k]["increment"]["interval"][1], 0)
