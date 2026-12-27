"""Small fixtures for the donor and batch comparisons. No source data required."""

import unittest
from dataclasses import replace
from itertools import combinations, combinations_with_replacement

import numpy as np

from biotwinbench.simulators.telomere_regions import (
    SITES,
    RegionalSignal,
    contrasts,
    infer,
    loadings,
    reserve_sources,
    sources,
)
from biotwinbench.simulators.tissue_telomeres import Calibration, Donor
from studies.telomere.regions.containers import Row, losses, records, weights
from studies.telomere.regions.crossfit import subsets
from studies.telomere.regions.demo import HERE, load, render
from studies.telomere.regions.evaluate import check, summarize


def donor(**data):
    return Donor(6, 1, "1", data)


def zero():
    return Calibration(dict.fromkeys(SITES, np.zeros(8)), {}, dict.fromkeys(SITES, 1.0))


class RegionalTests(unittest.TestCase):
    def test_weights_solve(self):
        for c, r in [(0, 0.2), (0.13, 0.22), (0.44, 0.44)]:
            model = RegionalSignal(c, r)
            for n in (1, 3, 7):
                a, b = model.weights(n)
                mat = np.eye(n) * (1 - c) + c
                np.testing.assert_allclose(
                    mat @ np.array([a] + [b] * (n - 1)), [r] + [c] * (n - 1)
                )
                if c == r:
                    self.assertAlmostEqual(
                        model.predict(3, [2, 1]), model.predict(1, [3, 2])
                    )

    def test_bounds(self):
        for c, r in [(-1, 0), (0.7, 0.6), (0, 1), (0, float("nan"))]:
            with self.assertRaises(ValueError):
                RegionalSignal(c, r)
        with self.assertRaises(ValueError):
            RegionalSignal(0, 0).weights(0)

    def test_constrained_fit(self):
        d = donor(leg=("a", 2), suprapubic=("b", -2), blood=("c", 1))
        self.assertEqual(RegionalSignal.learn([d], zero()), RegionalSignal(0, 0))
        d.readings["suprapubic"] = ("a", 1)
        with self.assertRaises(ValueError):
            RegionalSignal.learn([d], zero())

    def test_separation(self):
        d = donor(
            leg=("a", 9),
            suprapubic=("b", 4),
            colon=("a", 5),
            sigmoid=("d", 7),
            lung=("b", 3),
            blood=("e", 1),
            nerve=("e", 0),
        )
        self.assertEqual(sources(d, "leg"), ("suprapubic", "sigmoid", "blood"))
        d.readings["suprapubic"] = ("a", 10)
        self.assertFalse(sources(d, "leg"))

    def test_reserved(self):
        d = donor(
            new=("a", 9),
            other=("d", 2),
            colon=("a", 4),
            sigmoid=("b", 0),
            blood=("c", 10),
            lung=("e", 8),
        )
        self.assertEqual(reserve_sources(d, "new"), ("blood", "lung", "sigmoid"))
        del d.readings["lung"]
        self.assertFalse(reserve_sources(d, "new"))
        with self.assertRaises(ValueError):
            reserve_sources(d, "colon")

    def test_four_containers(self):
        d = donor(leg=("a", 2), suprapubic=("b", 4), colon=("c", 1), sigmoid=("d", 7))
        self.assertEqual(list(contrasts(d, zero())), [("skin", "colon", 1, -3)])
        d.readings["sigmoid"] = ("b", 7)
        self.assertFalse(list(contrasts(d, zero())))

    def test_gaussian(self):
        m = RegionalSignal(0.16, 0.16)
        x = [2, 4, -1]
        self.assertAlmostEqual(0.4 * infer(x, [0.4] * 3, False), m.predict(x[0], x[1:]))

    def test_robust(self):
        x = np.array([1, 1, -25])
        y = infer([x, -x], [0.5] * 3)
        self.assertAlmostEqual(y[0], -y[1])
        self.assertGreater(y[0], 0)
        self.assertLess(infer(x, [0.5] * 3, False), 0)
        for args in [([], []), ([1], [1]), ([1, 2], [0.2]), ([np.nan], [0.5])]:
            with self.assertRaises(ValueError):
                infer(*args)

    def test_loading_exclusions(self):
        d = donor(leg=("a", 1), suprapubic=("b", 100), blood=("a", -9), lung=("c", 2))
        cs = dict.fromkeys(d.readings, zero())
        self.assertAlmostEqual(loadings([d], cs, 0.25)["leg"], 24 / 41)


class MatchedTests(unittest.TestCase):
    def setUp(self):
        self.donors = [
            donor(leg=("a", 4), lung=("b", 2)),
            donor(leg=("a", 1), lung=("b", 3)),
        ]
        self.cal = dict.fromkeys(SITES, zero())

    def pair(self):
        return records(self.donors, self.cal, False)

    def test_additive_offsets(self):
        self.assertEqual(len(self.pair()), 1)
        for d in self.donors:
            d.readings["leg"] = ("a", d.readings["leg"][1] + 500)
        np.testing.assert_array_equal(self.pair()[0].residual, [3, -1])
        self.donors.reverse()
        np.testing.assert_array_equal(self.pair()[0].observed, [-3, 1])

    def test_require_two_shared_containers(self):
        self.donors[0].readings["leg"] = ("c", 4)
        self.assertFalse(self.pair())
        for d in self.donors:
            d.readings["leg"] = ("b", 2)
        self.assertFalse(self.pair())

    def test_equal_pair_weight(self):
        r = self.pair()[0]
        np.testing.assert_array_equal(
            weights([r, r, replace(r, donors=(2, 3))]), [0.5, 0.5, 1]
        )

    def test_holdout_is_complete_and_disjoint(self):
        folds = [0, 1, 1, 0, 2, 2, 3, 4]
        rows = [replace(self.pair()[0], donors=d) for d in combinations(range(8), 2)]
        seen = []
        for i, j in combinations_with_replacement(range(5), 2):
            training, src, dst = subsets(rows, folds, i, j)
            seen.extend(r.donors for r in dst)
            self.assertTrue(all(set(r.donors) <= set(training) for r in src))
            self.assertTrue(all(set(r.donors).isdisjoint(training) for r in dst))
        self.assertCountEqual(seen, [r.donors for r in rows])

    def test_order_is_symmetric_and_ties_are_split(self):
        def make(a, b):
            v = np.array([a, b])
            return Row(
                (0, 1), ("a", "b"), ("leg", "lung"), np.zeros(2), v, v, np.zeros(2)
            )

        src = [make(2, 3), make(5, 5)]
        for x, y, hit in [(1, 2, 1), (-4, 2, 0), (2, -4, 0), (1, 0, 0.5)]:
            pred, coef = losses(src, [make(x, y)], 0.1, direction=True)
            self.assertAlmostEqual(coef, 62 / 63)
            np.testing.assert_array_equal(pred[0], [0.5, hit, hit, hit, 0.5, hit])

    def test_donor_mean_before_comparison(self):
        r = summarize([[{"a": 1, "b": 2}] * 4, [{"a": 3, "b": 2}]], [("a", "b")])
        self.assertEqual(r["mse"]["a"], 2)
        self.assertFalse(check(r["gains"]["a_vs_b"]))

    def test_report(self):
        self.assertEqual(render(), (HERE / "demo.html").read_text())
        self.assertFalse(load("results")["adjusted"]["criteria"]["anatomy"])
        self.assertFalse(load("order")["model"])
        self.assertFalse(load("containers")["detectable"])
        for slot in ("all", "strict"):
            a = load("order")[slot]["donor"]
            self.assertAlmostEqual(
                a["accuracy"]["raw"][0] / 100,
                load("crossfit")["all" if slot == "all" else "age_sex"]["concordance"],
                6,
            )
