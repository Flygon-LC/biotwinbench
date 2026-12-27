"""Population summaries, exact null distributions and site omission checks."""

import json
import unittest
from itertools import permutations
from math import factorial

import numpy as np

from biotwinbench.simulators.telomere_population import (
    exact,
    heldout,
    ranks,
    shrink,
    spearman,
)
from studies.telomere.populations import demo, evaluate, stress


class TransferTests(unittest.TestCase):
    def test_midrank(self):
        np.testing.assert_allclose(ranks(np.array([4, 1, 3, 3])), [4, 1, 2.5, 2.5])
        with self.assertRaises(ValueError):
            spearman([1, 1], [1, 2])

    def test_count_all_ties_and_negative(self):
        x = np.array([1.0, 4.0, 2.0, 3.0, 3.0, -5.0, 1.0])
        for y in (np.arange(len(x)), -x, x, x[::-1]):
            all_y = np.array(list(permutations(y)))
            a = spearman(x, all_y)
            observed = spearman(x, y)
            self.assertAlmostEqual(observed, np.corrcoef(ranks(x), ranks(y))[0, 1])
            rank = exact(x, y)
            self.assertEqual(rank["count"], sum(a >= observed - 1e-12))
            self.assertEqual(rank["total"], factorial(len(y)))
            cost = stress.count_errors(x, y)
            self.assertEqual(
                cost["count"],
                sum(np.square(all_y - x).sum(1) <= np.square(x - y).sum() + 1e-12),
            )

    def test_perfect_match(self):
        z = np.arange(11)
        self.assertEqual(exact(z, z)["count"], 1)
        self.assertEqual(exact(z, z[::-1])["count"], factorial(11))
        with self.assertRaises(ValueError):
            exact(z, z[:8])

    def test_fold_has_no_own_outcome(self):
        rng = np.random.default_rng(8)
        z = rng.normal(size=(11, 3))
        y = rng.normal(size=11)
        est, _ = heldout(z, y, 0.1)
        baseline, _ = heldout(z[:, :0], y, 0.1)
        np.testing.assert_allclose(baseline, (y.sum() - y) / 10)
        y[6] += 3
        other, _ = heldout(z, y, 0.1)
        self.assertAlmostEqual(est[6], other[6])

    def test_pooled(self):
        a, b, n = evaluate.pooled({"test": (1.0, 0.1, 10)}, {"test": (2.0, 0.2, 30)})[
            "test"
        ]
        self.assertAlmostEqual(a, 1.2)
        self.assertAlmostEqual(b, 125**-0.5)
        self.assertEqual(n, 40)
        self.assertEqual(np.ptp(shrink(np.arange(3.0), np.ones(3) * 10)), 0)

    def test_hindsight_constant(self):
        y = np.array([0.3, 0.5, 0.2, 0.7, -0.1])
        self.assertAlmostEqual(stress.delta(np.full_like(y, y.mean()), y), 0)
        self.assertAlmostEqual(stress.delta(y, y), 100)
        w = np.arange(1, 6)
        self.assertAlmostEqual(
            stress.delta(np.full_like(y, np.average(y, weights=w)), y, w), 0
        )

    def test_archive(self):
        r = json.loads((demo.HERE / "results.json").read_text())["comparisons"]
        for name in ["UK to KCPS", "UK to KoGES", "UK to Japan"]:
            self.assertFalse(r[name]["pass"])
        s = json.loads((demo.HERE / "stress.json").read_text())
        v = s["methods"]["IVW to IVW"]
        x, y, _ = np.array(list(s["profile"].values())).T
        self.assertAlmostEqual(spearman(x, y), r["Korea to Japan"]["rho"])
        self.assertAlmostEqual(
            100 * (1 - np.mean((x - y) ** 2) / np.var(y)), v["site"]["oracle"], 5
        )
        self.assertEqual(v["sign_agree"], 11)
        self.assertEqual(len(s["omissions"]), 66)
        self.assertEqual(s["permutations"]["count"], 4168)
        self.assertEqual(demo.render(), (demo.HERE / "demo.html").read_text())
