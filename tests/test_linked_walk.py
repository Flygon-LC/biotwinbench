"""Checks for RESILIENT extraction on invented visits, without a workbook."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import build_linked_walk as walk


def baseline(person):
    return {
        "Record ID": person,
        "Event Name": "Baseline",
        "6MWT Validity: (choice=Test was valid)": "Checked",
        "Total distance at 6 minutes": "1010",
        "Recovery HR (5 Minutes Post Exercise)": 75,
        "If not, list age.": 70,
        "Sex": "Male",
        "BMI": 25,
        "Resting HR": 68,
        "End of Test HR (Immediately Post Exercise)": 104,
        "Creatinine results": "0.7",
        "Glucose results": 110,
    }


def followup(person):
    return {
        "Record ID": person,
        "Event Name": "3-Month Follow-Up",
        "6MWT Validity: (choice=Test was valid)": "Checked",
        "Total distance at 6 minutes": 1170,
        "Recovery HR (5 Minutes Post Exercise)": 72,
    }


class LinkedWalkTest(unittest.TestCase):
    def test_join_order_and_baseline_only(self):
        other = {**baseline("B"), "Sex": "Female", "Total distance at 6 minutes": 1200}
        visit = {**baseline("B"), **followup("B"), "Glucose results": 200, "BMI": 20}
        event = {"Record ID": "A", "Event Name": "Adverse Event"}
        rows = [
            visit,
            event,
            baseline("A"),
            other,
            followup("A"),
            baseline("C"),
            followup("D"),
        ]
        result = walk._walk(rows)
        self.assertEqual(result, walk._walk(reversed(rows)))
        self.assertEqual([r[0] for r in result], ["A", "B"])
        self.assertEqual(result[0][1], [1010, 75, 70, 0, 25, 68, 104])
        self.assertEqual(result[1][1], [1200, 75, 70, 1, 25, 68, 104])
        self.assertEqual(result[1][2], [math.log(0.7), math.log(110)])
        self.assertEqual(result[1][3], [1170, 72])
        schema = walk.PANELS["walk"]
        self.assertEqual(schema["clinical"][:2], schema["targets"])
        self.assertEqual(schema["extra"], ["ln_creatinine", "ln_glucose"])

    def test_invalid_or_incomplete_visits(self):
        for which in (0, 1):
            for label, value in (
                (walk._VALID, "Unchecked"),
                (walk._DISTANCE, 0),
                (walk._RECOVERY, -2),
                (walk._RECOVERY, None),
                (walk._DISTANCE, math.nan),
            ):
                with self.subTest(which=which, label=label, value=value):
                    rows = [baseline("A"), followup("A")]
                    rows[which][label] = value
                    self.assertEqual(walk._walk(rows), [])
        for label, value in (
            ("Glucose results", 0),
            ("Creatinine results", -1),
            ("Glucose results", math.inf),
            ("If not, list age.", None),
            ("BMI", "missing"),
            ("Sex", "Unknown"),
        ):
            with self.subTest(label=label):
                self.assertEqual(
                    walk._walk([{**baseline("A"), label: value}, followup("A")]), []
                )

    def test_duplicate_detected_before_filtering(self):
        for visit in (baseline, followup):
            bad = {**visit(" A "), walk._VALID: "Unchecked"}
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                walk._walk([baseline("A"), followup("A"), bad])

    def test_header_selection_and_trailing_spaces(self):
        row = baseline("A")
        labels = [key + " " for key in row]
        values = list(row.values())
        self.assertEqual(list(walk._records(iter([labels, values]))), [row])
        for headers in (labels[:-1], labels + ["Record ID"]):
            with self.assertRaisesRegex(ValueError, "one column"):
                list(walk._records(iter([headers])))

    def test_source_digest_checked_before_parsing(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "walk.xlsx").write_bytes(b"changed source")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                walk.load(Path(tmp))
