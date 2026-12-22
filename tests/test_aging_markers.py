"""Tests of the within-stain organ ordering and the age-only controls."""

import json
import unittest
from unittest.mock import patch

from biotwinbench.simulators import aging, aging_markers


class MarkerOrderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = aging.simulate()
        cls.report = aging_markers.compare(cls.baseline)
        cls.markers = cls.report["markers"]

    def test_complete_source_accounting(self):
        self.assertEqual(
            json.loads(json.dumps(self.report, allow_nan=False)), self.report
        )
        expected = {
            "p16": (
                {"2A", "3A", "4A", "5A", "6A", "7A", "8A"},
                {"2C", "9A", "9C"},
                {"1A", "1C"},
            ),
            "p21": (
                {"2B", "2D", "3B", "4B", "5B", "8B"},
                {"6B", "7B", "9B", "9D"},
                {"1B", "1D"},
            ),
        }
        for marker, (used, absent, unmapped) in expected.items():
            data = self.markers[marker]
            regions = [r for s in data["systems"].values() for r in s["regions"]]
            self.assertEqual(len(regions), len(used))
            self.assertEqual({r["panel"] for r in regions}, used)
            self.assertEqual(
                {r["panel"] for r in data["excluded"] if r["reason"] == "undetected"},
                absent,
            )
            self.assertEqual(
                {
                    r["panel"]
                    for r in data["excluded"]
                    if r["reason"] == "unmapped_tissue"
                },
                unmapped,
            )
        lung = self.markers["p16"]["systems"]["pulmonary"]
        self.assertIsNone(lung["regions"][0]["old_vs_middle_p_less_than"])
        self.assertEqual(lung["marker_ratio"], 1.37 / 1.43)
        self.assertLess(lung["marker_ratio"], 1)
        self.assertGreater(lung["model"]["ratio"], 1)

    def test_liver_kidney_reversal_and_simple_age_control(self):
        for name, liver_ratio, kidney_ratio in (
            ("p16", 2.16 / 0.37, 7.21 / 2.67),
            ("p21", 0.99 / 0.19, 10.97 / 3.89),
        ):
            systems = self.markers[name]["systems"]
            liver = systems["metabolic_hepatic"]
            kidney = systems["renal"]
            self.assertEqual(
                (liver["marker_ratio"], kidney["marker_ratio"]),
                (liver_ratio, kidney_ratio),
            )
            self.assertGreater(liver_ratio, kidney_ratio)
            self.assertAlmostEqual(liver["age_only"]["ratio"], 77 / 47.5)
            self.assertAlmostEqual(kidney["age_only"]["ratio"], 75 / 45.5)
            self.assertAlmostEqual(
                liver["model"]["ratio"], 0.014238378130533393 / 0.003916112349361492
            )
            self.assertAlmostEqual(
                kidney["model"]["ratio"], 0.013350247139246525 / 0.003605851134893129
            )
            self.assertLess(liver["model"]["ratio"], kidney["model"]["ratio"])
            self.assertGreater(
                liver["pooled_age_only"]["ratio"], kidney["pooled_age_only"]["ratio"]
            )

    def test_scores_and_order_do_not_follow_fixture_order(self):
        with patch.object(aging_markers, "_SITES", aging_markers._SITES[::-1]):
            reversed_report = aging_markers.compare(self.baseline)
        for name, pairs, matches in (("p16", 21, 20), ("p21", 10, 7)):
            data = self.markers[name]
            scores = data["scores"]
            self.assertEqual(reversed_report["markers"][name]["scores"], scores)
            self.assertEqual(
                reversed_report["markers"][name]["label_permutation"],
                data["label_permutation"],
            )
            for curve in ("model", "age_only", "pooled_age_only"):
                score = scores[curve]
                expected = matches + (curve == "pooled_age_only")
                self.assertEqual(score["pairs"], pairs)
                self.assertEqual(score["concordant"], expected)
                self.assertEqual(score["discordant"], pairs - expected)
                self.assertEqual(score["concordance"], expected / pairs)
                self.assertEqual(
                    score["age_sensitivity"]["always_concordant"],
                    int(curve != "pooled_age_only"),
                )
            self.assertEqual(
                scores["model"]["discordant_pairs_higher_marker_first"],
                scores["age_only"]["discordant_pairs_higher_marker_first"],
            )
            self.assertIn(
                ["metabolic_hepatic", "renal"],
                scores["model"]["discordant_pairs_higher_marker_first"],
            )

    def test_all_assignments_at_fixed_donor_ages(self):
        # Independent inversion counts with rows sorted by published marker ratios.
        histograms = {
            "p16": {18: 30, 19: 978, 20: 2514, 21: 1518},
            "p21": {6: 21, 7: 60, 8: 39},
        }
        for name, counts in histograms.items():
            data = self.markers[name]
            original = data["scores"]["model"]
            result = data["label_permutation"]
            total = sum(counts.values())
            score = original["concordant"]
            below = sum(n for k, n in counts.items() if k < score)
            self.assertEqual(result["identity_concordance"], original["concordance"])
            self.assertEqual(result["permutations"], total)
            self.assertEqual(result["equal_observed"], counts[score])
            self.assertEqual(result["below_observed"], below)
            self.assertEqual(result["at_least_observed"], total - below)
            self.assertEqual(
                result["mean_concordance"],
                sum(k * n for k, n in counts.items()) / (total * original["pairs"]),
            )

    def test_skin_is_one_system_and_both_layers_are_retained(self):
        data = self.markers["p21"]
        skin = data["systems"]["integumentary_sensory"]
        self.assertEqual(len(skin["regions"]), 2)
        self.assertAlmostEqual(
            skin["marker_ratio"], ((4.80 / 3.41) * (7.73 / 2.47)) ** 0.5
        )
        self.assertEqual(data["region_sensitivity"]["2B"]["model"], 0.7)
        self.assertEqual(data["region_sensitivity"]["2D"]["model"], 0.8)
        self.assertEqual(self.markers["p16"]["region_sensitivity"], {})

    def test_interior_extreme_and_ties(self):
        contrast = aging_markers._contrast(
            dict(enumerate([2, 5, 2, 9, 1, 8])), (0, 2), (3, 5)
        )
        self.assertEqual(
            contrast, {"ratio": 2.0, "min_ratio": 1 / 5, "max_ratio": 9 / 2}
        )

        def entry(reference, prediction):
            return {
                "marker_ratio": reference,
                "model": {
                    "ratio": prediction,
                    "min_ratio": prediction,
                    "max_ratio": prediction,
                },
            }

        examples = {"a": entry(1, 2), "b": entry(1, 3), "c": entry(2, 2 + 1e-13)}
        score = aging_markers._score(examples, "model")
        self.assertEqual(score["observed_ties_excluded"], 1)
        self.assertEqual(score["ties"], 1)
        self.assertEqual(score["age_sensitivity"]["always_discordant"], 1)
        self.assertEqual(score["concordance"], 0.25)

    def test_constant_model_has_no_order(self):
        rows = [
            {
                "age": row["age"],
                "tissues": {
                    k: {"transient": 0.05, "persistent": 0.15} for k in row["tissues"]
                },
            }
            for row in self.baseline["trajectory"]
        ]
        for marker in aging_markers.compare({**self.baseline, "trajectory": rows})[
            "markers"
        ].values():
            for key in ("model", "pooled_age_only"):
                score = marker["scores"][key]
                self.assertEqual(score["ties"], score["pairs"])
                self.assertEqual(score["concordance"], 0.5)
            self.assertGreater(marker["scores"]["age_only"]["concordance"], 0.5)
            assignments = marker["label_permutation"]
            self.assertEqual(assignments["mean_concordance"], 0.5)
            self.assertEqual(assignments["equal_observed"], assignments["permutations"])

    def test_invalid_run(self):
        rows = self.baseline["trajectory"]
        for change in (
            {"seed": 42.0},
            {"seed": 43},
            {"arm": "reciprocal"},
            {"scenario": "custom"},
            {"injury": {"age": 42}},
            {"trajectory": rows[:-1]},
            {"trajectory": rows + [rows[-1]]},
            {"trajectory": rows[:1] + rows[:-1]},
        ):
            with self.assertRaises(ValueError):
                aging_markers.compare({**self.baseline, **change})
        for value in (None, True, float("inf"), float("nan"), -1, 0, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                row = rows[21]
                tissues = {
                    **row["tissues"],
                    "renal": {"transient": 0, "persistent": value},
                }
                changed = rows[:21] + [{**row, "tissues": tissues}] + rows[22:]
                aging_markers.compare({**self.baseline, "trajectory": changed})
