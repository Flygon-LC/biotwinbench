"""Check the human marker fixture independently of the simulation dynamics."""

import copy
import json
import unittest

from biotwinbench.simulators.aging_evidence import compare


def _run(end_age=100):
    organs = (
        "integumentary_sensory",
        "metabolic_hepatic",
        "renal",
        "immune_hematopoietic",
    )
    return {
        "trajectory": [
            {
                "age": age,
                "tissues": {
                    organ: {
                        "persistent": age / 200,
                        "transient": 0.02,
                        "sasp": 1 - age / 100,
                    }
                    for organ in organs
                },
            }
            for age in range(20, end_age + 1)
        ]
    }


def _panels(run):
    return {item["panel"]: item for item in compare(run)["comparisons"]}


class TestAgingEvidence(unittest.TestCase):
    def test_source_and_pairwise_annotations(self):
        run = _run()
        before = copy.deepcopy(run)
        report = compare(run)
        self.assertEqual(run, before)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(
            report["source"]["url"], "https://doi.org/10.18632/aging.102903"
        )
        self.assertEqual(report["source"]["cores_per_tissue_per_age_group"], 5)
        self.assertEqual(len(report["comparisons"]), 24)
        self.assertNotIn("score", report)
        panels = _panels(run)
        self.assertEqual(len(panels), 24)
        self.assertEqual(
            {
                panel: item["old_vs_middle_p_less_than"]
                for panel, item in panels.items()
                if item["observed_direction"] is not None
            },
            {"1B": 0.01, "2A": 0.05, "2D": 0.01, "3B": 0.05, "4A": 0.01, "6A": 0.05},
        )
        self.assertEqual(
            {
                panel
                for panel, item in panels.items()
                if item["status"] == "same_direction"
            },
            {"2A", "2D", "3B", "4A", "6A"},
        )
        self.assertEqual(panels["2A"]["organ_id"], panels["2D"]["organ_id"])
        self.assertEqual(panels["3B"]["middle_ages"], [41, 50])
        self.assertEqual(panels["3B"]["old_ages"], [71, 79])
        self.assertEqual(panels["3B"]["middle_fold_vs_young"], 3.89)
        self.assertEqual(panels["3B"]["old_fold_vs_young"], 10.97)

    def test_unmapped_unannotated_and_undetected_are_distinct(self):
        panels = _panels(_run())
        self.assertEqual(panels["1B"]["reason"], "unmapped_tissue")
        self.assertEqual(panels["1B"]["observed_direction"], "higher")
        # Fig. 3A shows a young-to-old bracket only. Fig. 8A has a numerical decline.
        for panel in ("3A", "5B", "8A", "8B"):
            self.assertEqual(panels[panel]["reason"], "no_pairwise_annotation")
            self.assertIsNone(panels[panel]["observed_direction"])
        for panel in ("2C", "6B", "7B", "9A", "9B", "9C", "9D"):
            self.assertEqual(panels[panel]["reason"], "undetected")
            self.assertIsNone(panels[panel]["old_fold_vs_young"])
        for item in panels.values():
            if item["reason"]:
                self.assertEqual(item["status"], "not_compared")
                self.assertIsNone(item["model_direction"])

    def test_only_combined_state_and_matched_windows_matter(self):
        run = _run()
        for row in run["trajectory"]:
            age = row["age"]
            tissues = row["tissues"]
            # Persistent rises, transient falls faster, total falls.
            tissues["renal"]["transient"] = 0.8 - age / 125
            # One skin age reverses the otherwise strict separation of the two bands.
            if age == 90:
                tissues["integumentary_sensory"]["persistent"] = 0
            # Constant burden is inconclusive, even with a varying SASP signal.
            tissues["metabolic_hepatic"]["persistent"] = 0.1
            if age == 84:  # outside the spleen range
                tissues["immune_hematopoietic"]["persistent"] = 0
        panels = _panels(run)
        self.assertEqual(panels["3B"]["model_direction"], "lower")
        self.assertEqual(panels["3B"]["status"], "opposite_direction")
        for panel in ("2A", "2D", "4A"):
            self.assertEqual(panels[panel]["status"], "unresolved")
        self.assertEqual(panels["6A"]["status"], "same_direction")

    def test_incomplete_window_is_never_truncated(self):
        panels = _panels(_run(79))
        self.assertEqual(panels["3B"]["status"], "same_direction")
        for panel in ("2A", "2D", "4A", "6A"):
            self.assertEqual(panels[panel]["reason"], "incomplete_model_window")
            self.assertIsNone(panels[panel]["model_direction"])

    def test_perturbed_runs_keep_observations_but_skip_model_comparisons(self):
        for tags in (
            {"scenario": "custom"},
            {"scenario": "baseline", "injury": {"age": 42}},
        ):
            panels = _panels({**_run(), **tags})
            self.assertEqual(panels["3B"]["observed_direction"], "higher")
            self.assertEqual(panels["3B"]["reason"], "perturbed_run")
            self.assertTrue(
                all(row["status"] == "not_compared" for row in panels.values())
            )

    def test_invalid_trajectory_or_compared_fraction(self):
        for run in (None, {}, {"trajectory": []}, {"trajectory": [{"age": 20.0}]}):
            with self.assertRaises(ValueError):
                compare(run)
        run = _run()
        del run["trajectory"][5]
        with self.assertRaisesRegex(ValueError, "age 25"):
            compare(run)
        for value in (True, None, float("inf"), float("nan"), -0.1, 1.5, 0.99):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "renal"):
                run = _run()
                run["trajectory"][21]["tissues"]["renal"]["persistent"] = value
                compare(run)
        run = _run()
        del run["trajectory"][51]["tissues"]["renal"]
        with self.assertRaisesRegex(ValueError, "renal"):
            compare(run)
