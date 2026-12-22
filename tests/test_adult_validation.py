"""Regression checks for the independent population comparison."""

import hashlib
import json
import unittest

from biotwinbench.simulators.adult_validation import (
    _SURVIVORS,
    _TRAINING_SURVIVORS,
    TRAINING_SOURCE,
    training_child_survival,
    training_survival,
    validation_report,
)


def _reference_curve():
    return [
        {"age": age, "survival": count / 98901}
        for age, count in enumerate(_SURVIVORS, start=20)
    ]


class TestAdultValidation(unittest.TestCase):
    def test_training_table_composition_and_temporal_baseline(self):
        encoded = ",".join(map(str, _TRAINING_SURVIVORS)).encode("ascii")
        self.assertEqual(
            hashlib.sha256(encoded).hexdigest(),
            "d9932b7410afbb28059f3b60c3c8d67a1cd97be153fa858c60a1d80941216fe7",
        )
        self.assertIn("2019", TRAINING_SOURCE)
        child, adult = training_child_survival(), training_survival()
        self.assertEqual(list(child), list(range(21)))
        self.assertEqual(list(adult), list(range(20, 101)))
        self.assertEqual(child[0], 1.0)
        self.assertEqual(child[20], 98975 / 100000)
        self.assertEqual(adult[20], 1.0)
        self.assertEqual(adult[100], 2090 / 98975)
        for age, value in adult.items():
            self.assertAlmostEqual(value * child[20], _TRAINING_SURVIVORS[age] / 100000)

        prior = validation_report([{"age": k, "survival": v} for k, v in adult.items()])
        self.assertEqual(prior["source"]["period_year"], 2023)
        self.assertAlmostEqual(prior["mean_absolute_error"], 0.004741615, places=9)
        self.assertEqual(prior["age_at_max_absolute_error"], 73)

    def test_source_and_native_model(self):
        # Digest computed from NCHS Table01.xlsx, independently of the simulator.
        encoded = ",".join(map(str, _SURVIVORS)).encode("ascii")
        self.assertEqual(
            hashlib.sha256(encoded).hexdigest(),
            "b5ca2ae7a8621230796eeb10aa3f730c9865ee14b9fa9e1d0a148e6e61937832",
        )
        report = validation_report()
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        rows = {r["age"]: r for r in report["comparisons"]}
        self.assertEqual(list(rows), list(range(21, 101)))
        self.assertEqual(rows[80]["observed_survival"], 57812 / 98901)
        self.assertEqual(rows[100]["observed_survival"], 1989 / 98901)
        self.assertAlmostEqual(rows[94]["model_survival"], 0.426509, places=6)
        self.assertAlmostEqual(report["mean_absolute_error"], 0.08438014, places=6)
        self.assertAlmostEqual(report["mean_signed_error"], 0.05896135, places=6)
        self.assertAlmostEqual(report["max_absolute_error"], 0.30334543, places=6)
        self.assertEqual(report["age_at_max_absolute_error"], 94)

    def test_supplied_curve_and_annual_weights(self):
        curve = _reference_curve()
        exact = validation_report(curve)
        self.assertEqual(exact["mean_absolute_error"], 0)
        self.assertEqual(exact["max_absolute_error"], 0)
        curve[-1]["survival"] -= 0.01
        curve.append({"age": 101, "survival": 0.001})
        result = validation_report(curve)
        self.assertAlmostEqual(result["mean_absolute_error"], 0.01 / 80)
        self.assertAlmostEqual(result["mean_signed_error"], -0.01 / 80)
        self.assertAlmostEqual(result["max_absolute_error"], 0.01)
        self.assertEqual(result["age_at_max_absolute_error"], 100)

    def test_invalid_curves_are_not_silently_normalized(self):
        good = _reference_curve()
        for short in ([], good[1:], good[:-1]):
            with self.assertRaises(ValueError):
                validation_report(short)
        for index, key, value in (
            (0, "survival", 0.99),
            (0, "survival", True),
            (1, "age", 21.0),
            (1, "age", 20),
            (2, "survival", 1.0),
            (2, "survival", float("inf")),
            (2, "survival", float("nan")),
            (2, "survival", None),
            (80, "survival", -0.1),
        ):
            with self.subTest(index=index, key=key, value=value):
                curve = _reference_curve()
                curve[index][key] = value
                with self.assertRaises(ValueError):
                    validation_report(curve)
