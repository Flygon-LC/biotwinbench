"""End-to-end checks of the paired life course and its population comparisons."""

import csv
import json
import math
import unittest
from statistics import fmean, median

from biotwinbench.loader import repo_root
from biotwinbench.simulators import (
    adult_validation,
    development_engine,
    growth,
    human_body_engine,
    lifecourse,
)
from biotwinbench.simulators import virtual_human as vh


class TestVirtualHuman(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = vh.simulate(seed=42)
        cls.reference = human_body_engine.run_human_body_experiment("wildtype_human_aging")["trajectory"]

    def test_paired_delivery_accounting(self):
        json.dumps(self.pair, allow_nan=False)
        activation = self.pair["activation"]
        self.assertAlmostEqual(activation["inputs"]["available"], sum(activation["outputs"].values()))
        first, second = (self.pair["arms"][name]["prenatal"] for name in ("original", "reciprocal"))
        self.assertNotEqual(first["marker_pair"], second["marker_pair"])
        self.assertEqual(first["marker_pair"], second["marker_pair"][::-1])
        for key in ("marks", "trophoblast", "syncytium"):
            self.assertEqual(first[key], second[key])
        capacity = 49.53 * activation["outputs"]["atp"] / 0.70
        self.assertAlmostEqual(first["syncytium"], development_engine.villi(first["trophoblast"], capacity)[10][1])
        for name, arm in self.pair["arms"].items():
            delivery = arm["delivery"]
            daily = arm["prenatal"]["daily"]
            self.assertEqual([row["day_pf"] for row in daily], list(range(84, 281)))
            self.assertEqual(delivery["late_mass"], daily[266 - 84]["mass_equivalent"])
            onset = [row["onset_cdf"] for row in daily]
            births = [row["delivered_cdf"] for row in daily]
            self.assertEqual(next(r["day_pf"] for r in daily if r["onset_cdf"]), 225)
            self.assertEqual(next(r["day_pf"] for r in daily if r["delivered_cdf"]), 226)
            self.assertEqual(onset, sorted(onset))
            self.assertEqual(births, sorted(births))
            for i in range(3, len(daily)):
                expected = 0.22 * onset[i - 1] + 0.53 * onset[i - 2] + 0.25 * onset[i - 3]
                self.assertAlmostEqual(births[i], expected, places=12)
            self.assertAlmostEqual(delivery["onset_free"], 1 - onset[-1])
            self.assertAlmostEqual(delivery["outputs"]["in_labor"], onset[-1] - births[-1])
            self.assertAlmostEqual(delivery["outputs"]["delivered"], births[-1])
            self.assertAlmostEqual(delivery["onset_free"] + sum(delivery["outputs"].values()), 1)
            mass = math.fsum((births[i] - births[i - 1]) * daily[i]["mass_equivalent"]
                             for i in range(1, len(daily))) / births[-1]
            self.assertAlmostEqual(mass, delivery["mean_mass"])
            self.assertAlmostEqual(arm["birth"]["nephron"], min(mass / 3100, 1))
            self.assertAlmostEqual(self.pair["summary"][name]["mean_birth_mass_equivalent"], mass)

    def test_growth_clock_and_handoff(self):
        heights = {i: fmean(growth.reference_growth(i, sex)["stature_cm"] for sex in ("female", "male"))
                   for i in range(2, 21)}
        weights = [1, 1] + [18 * (heights[i + 1] - heights[i]) / (heights[20] - heights[2])
                            for i in range(2, 20)]
        self.assertAlmostEqual(sum(weights), 20)
        self.assertTrue(all(w > 0 for w in weights))
        for arm in self.pair["arms"].values():
            years = arm["years"]
            self.assertEqual([row["age"] for row in years], list(range(116)))
            self.assertEqual([row["adult"]["age"] for row in years if "adult" in row], list(range(20, 116)))
            ends = arm["birth"]["ends"]
            self.assertEqual(len(ends), 92)
            nephron = arm["birth"]["nephron"]
            imprint = arm["delivery"]["imprinted_output"] / 2
            mosaic = arm["birth"]["mosaic"]
            follicle = 0.6 * nephron + 0.4 * imprint
            for age in range(21):
                row = years[age]
                self.assertEqual(row["stature_reference_cm"], heights.get(age))
                self.assertAlmostEqual(row["reserves"]["nephron_reserve"], nephron)
                self.assertAlmostEqual(row["reserves"]["somatic_mut"], 0.04 + mosaic)
                self.assertAlmostEqual(row["reserves"]["follicle_reserve"], follicle)
                self.assertAlmostEqual(row["reserves"]["nad_pool"], 0.9 + 0.1 * imprint)
                self.assertAlmostEqual(row["reserves"]["aec2_telo_reserve"],
                                       1 - 0.65 * row["reserves"]["telo_attrition"])
                self.assertAlmostEqual(row["mean_end_kb"], fmean(ends))
                short = sum(x < 5 for x in ends)
                self.assertEqual(row["short_end_count"], short)
                if age < 20:
                    gain = (1 - nephron) * 0.08 * weights[age]
                    nephron += gain
                    mosaic += 0.02 * (1 - mosaic) * (gain + short / 92)
                    follicle *= 1 - 0.004 - 0.03 * short / 92
                    cost = 0.045 * (1 + 25 * gain + short / 92)
                    ends = [max(0, x - cost * (1 + 0.05 * (i % 3))) for i, x in enumerate(ends)]
            handoff = years[20]
            self.assertEqual(len(handoff["applied_reserves"]), 6)
            for key, value in handoff["reserves"].items():
                self.assertAlmostEqual(handoff["applied_reserves"][key], value)
            self.assertAlmostEqual(handoff["reserves"]["telo_attrition"],
                                   max(0, 1 - fmean(sorted(ends)[:5]) / 6.5))
            self.assertEqual(len(handoff["adult"]["organ_reserves"]), 10)

    def test_fixed_survival_adjustment_and_horizon(self):
        train = adult_validation.training_survival()
        child = adult_validation.training_child_survival()
        reference = {row["age"]: row["survival"] for row in self.reference}
        adjusted = vh.adjust_survival(self.reference)
        self.assertEqual([row["age"] for row in adjusted], list(range(20, 101)))
        for row in adjusted[::5]:
            self.assertAlmostEqual(row["survival"], train[row["age"]], places=12)
        for name, arm in self.pair["arms"].items():
            years = arm["years"]
            for age in range(21):
                self.assertEqual(years[age]["survival_from_birth"], child[age])
            self.assertEqual(years[20]["adult"]["survival"], 1)
            # Compute the whole five-year change directly to check band boundaries
            # and that both arms use scales fixed on the unlinked reference.
            for age in range(20, 100, 5):
                scale = math.log(train[age + 5] / train[age]) / math.log(reference[age + 5] / reference[age])
                ratio = years[age + 5]["adult"]["survival"] / years[age]["adult"]["survival"]
                expected = years[age]["survival_from_birth"] * ratio**scale
                self.assertAlmostEqual(expected, years[age + 5]["survival_from_birth"], places=12)
            self.assertEqual(self.pair["summary"][name]["survival_from_birth_at_80"],
                             years[80]["survival_from_birth"])
            self.assertEqual(arm["raw_adult_summary"]["survival_at_80"], years[80]["adult"]["survival"])
            self.assertTrue(all(y["survival_from_birth"] is None for y in years[101:]))
            curve = [y["survival_from_birth"] for y in years[:101]]
            self.assertEqual(curve, sorted(curve, reverse=True))

    def test_sensitivity_is_stage_specific(self):
        limited = vh.simulate(supply_scale=0.85)
        flat = vh.simulate(catchup=0, loss=0)
        alternate = vh.simulate(protocol="pulmonary_ipf_short_telomere")
        for name, arm in self.pair["arms"].items():
            other = limited["arms"][name]
            self.assertEqual(arm["prenatal"]["syncytium"], other["prenatal"]["syncytium"])
            self.assertLess(other["delivery"]["mean_mass"], arm["delivery"]["mean_mass"])
            self.assertLess(other["years"][80]["survival_from_birth"], arm["years"][80]["survival_from_birth"])
            flat_arm = flat["arms"][name]
            self.assertEqual(flat_arm["birth"], arm["birth"])
            self.assertEqual(flat_arm["years"][20]["mean_end_kb"], arm["years"][0]["mean_end_kb"])
            self.assertEqual(flat_arm["years"][20]["reserves"]["nephron_reserve"], arm["birth"]["nephron"])
            alt = alternate["arms"][name]
            self.assertEqual(alt["delivery"], arm["delivery"])
            self.assertEqual(alt["years"][:20], arm["years"][:20])
            row = alt["years"][20]
            self.assertEqual(row["reserves"], arm["years"][20]["reserves"])
            for key, offset in (("telo_attrition", 0.19 * 0.82), ("aec2_telo_reserve", -0.25 * 0.82)):
                self.assertAlmostEqual(row["applied_reserves"][key], row["reserves"][key] + offset)
            self.assertAlmostEqual(row["adult"]["drivers"]["telomere_attrition"],
                                   row["applied_reserves"]["telo_attrition"], delta=1e-6)
            self.assertNotEqual(alt["years"][80]["adult"]["survival"], arm["years"][80]["adult"]["survival"])

    def test_cohort_aggregates_differences_within_seed(self):
        settings = {"supply_scale": 1.15, "loss": 0.1, "catchup": 0.2}
        cohort = vh.cohort(seed=81, size=3, **settings)
        self.assertEqual(cohort["parameters"], settings)
        members = [vh.simulate(seed=i, **settings)["summary"] for i in range(81, 84)]
        self.assertEqual(len({m["original"]["mean_birth_mass_equivalent"] for m in members}), 3)
        self.assertEqual(cohort["reciprocal_minus_original"].keys(), members[0]["original"].keys())
        for key, dist in cohort["reciprocal_minus_original"].items():
            xs = [member["reciprocal"][key] - member["original"][key] for member in members]
            self.assertEqual(dist, {"min": min(xs), "mean": fmean(xs), "max": max(xs), "median": median(xs)})

    def test_population_comparison_uses_normalized_shape(self):
        report = vh.validate(seed=42)
        who = repo_root() / "benchmarks/ontogenybench/data/22_who_efw.tsv"
        with who.open(encoding="utf-8") as stream:
            data = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([int(r["week_ga"]) for r in data], list(range(14, 41)))
        for name, arm in self.pair["arms"].items():
            # Week 14 GA is day 84 after fertilization. Take every seventh
            # mass through week 39, leaving the week 40 denominator out.
            samples = arm["prenatal"]["daily"][:182:7]
            self.assertEqual(len(samples), 26)
            errors = [abs(x["mass_equivalent"] / arm["delivery"]["late_mass"] - int(y["p50_g"]) / 3617)
                      for x, y in zip(samples, data[:-1], strict=True)]
            shape = report["prenatal_shape_vs_who_table_11"][name]
            self.assertEqual(shape["n"], len(errors))
            self.assertAlmostEqual(shape["mean_absolute_fraction_error"], fmean(errors))
        survival = report["conditional_survival_21_to_100"]
        self.assertAlmostEqual(survival["prior_table_only"]["mean_absolute_error"], 0.004741615, places=8)
        self.assertAlmostEqual(survival["unlinked_adjusted"]["mean_absolute_error"], 0.004073894, places=8)
        self.assertGreater(survival["reciprocal_adjusted"]["mean_absolute_error"],
                           survival["reciprocal_raw"]["mean_absolute_error"])
        self.assertEqual(report["stature"]["overall"]["n"], 36)

    def test_panel_counts_are_separate_for_each_arm(self):
        panel = vh.validate_panel(seed=42, size=1)
        self.assertEqual(panel["arms"]["original"]["improved_vs_raw"], 1)
        self.assertEqual(panel["arms"]["reciprocal"]["improved_vs_raw"], 0)
        for result in panel["arms"].values():
            self.assertEqual(result["improved_vs_prior_table"], 0)
            self.assertEqual(result["adjusted_mae"]["min"], result["adjusted_mae"]["mean"])
        for size in (False, 0, 257):
            with self.assertRaises(ValueError):
                vh.validate_panel(size=size)

    def test_negative_seeds_cannot_double_count_mirrored_draws(self):
        for fn in (vh.simulate, vh.cohort, vh.validate, vh.validate_panel):
            with self.subTest(function=fn.__name__), self.assertRaisesRegex(ValueError, "nonnegative"):
                fn(seed=-1)

    def test_invalid_parameters(self):
        for kwargs in ({"seed": True}, {"seed": 42.5}, {"protocol": "unknown"},
                       {"supply_scale": 1.16}, {"supply_scale": 0.84}, {"supply_scale": True},
                       {"catchup": -0.01}, {"catchup": 0.21}, {"loss": 0.11}, {"loss": -0.1},
                       {"loss": float("nan")}, {"loss": False}, {"catchup": "0.1"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                vh.simulate(**kwargs)
        for kwargs in ({"size": 0}, {"size": 257}, {"size": True}, {"seed": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                vh.cohort(**kwargs)
        birth = lifecourse.Endowment(**self.pair["arms"]["original"]["birth"])
        for weights in ([1] * 19, [1] * 21, [6] * 20, [-1] * 20):
            with self.assertRaises(ValueError):
                list(lifecourse.childhood(birth, growth_weights=weights))

    def test_survival_prefix_and_invalid_records(self):
        rows = [{"age": 20, "survival": 1}, {"age": 21, "survival": 0}, {"age": 22, "survival": 0}]
        self.assertEqual(vh.adjust_survival(rows), rows)
        for bad in ([], [{}], [{"age": 20, "survival": True}], [rows[1]], rows[::2],
                    rows + [{"age": 23, "survival": 0.1}],
                    [rows[0], {"age": 21, "survival": float("nan")}]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                vh.adjust_survival(bad)
