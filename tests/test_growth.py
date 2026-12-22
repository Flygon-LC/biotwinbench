"""Checks for the published childhood stature curve and its independent holdout."""

import csv
import json
import unittest
from decimal import Decimal
from importlib.resources import files
from itertools import pairwise
from unittest.mock import patch

from biotwinbench.simulators import growth


def _rows(name):
    with files("biotwinbench.challenge.data").joinpath(name).open("r", encoding="ascii") as stream:
        return list(csv.DictReader(stream))


class GrowthTest(unittest.TestCase):
    def test_chart_knots_and_boundary_intervals(self):
        rows = _rows("childhood_stature.csv")
        self.assertEqual([float(r["age_months"]) for r in rows], [24, *(i + 0.5 for i in range(24, 240)), 240])
        for sex in ("female", "male"):
            heights = [float(row[sex]) for row in rows]
            self.assertTrue(all(a < b for a, b in pairwise(heights)))
            for row in rows:
                age = float(row["age_months"]) / 12
                result = growth.reference_growth(age, sex)
                self.assertEqual(result["sex"], sex)
                self.assertEqual(result["age_years"], age)
                self.assertAlmostEqual(result["stature_cm"], float(row[sex]), places=10)
        for month, sex, expected in (
            (24.25, "male", (86.45220101 + 86.86160934) / 2),
            (144, "female", 151.19010525),
            (239.75, "female", (163.3354491 + 163.338251) / 2),
        ):
            self.assertAlmostEqual(growth.reference_growth(month / 12, sex)["stature_cm"], expected, places=10)

    def test_invalid_inputs(self):
        for age in (1.999, 20.001, None, -1, "2", True, float("nan"), float("inf")):
            with self.subTest(age=age), self.assertRaises(ValueError):
                growth.reference_growth(age, "male")
        for sex in ("unknown", 1, None):
            with self.subTest(sex=sex), self.assertRaises(ValueError):
                growth.reference_growth(10, sex)

    def test_reference_never_reads_later_survey(self):
        chart = growth._table("childhood_stature.csv")
        with patch.object(growth, "_table", return_value=chart) as loader:
            growth.reference_growth(12.5, "female")
        loader.assert_called_once_with("childhood_stature.csv")

    def test_report_against_independent_decimal_calculation(self):
        report = growth.validation_report()
        json.dumps(report, allow_nan=False)
        survey = _rows("childhood_stature_holdout.csv")
        self.assertEqual([int(row["age_years"]) for row in survey], list(range(2, 20)))
        combined = []
        for sex in ("male", "female"):
            # Mid-bin ages always lie halfway between two monthly chart rows.
            values = {Decimal(r["age_months"]): Decimal(r[sex]) for r in _rows("childhood_stature.csv")}
            errors = []
            for row in survey:
                midpoint = int(row["age_years"]) * 12 + 6
                predicted = (values[midpoint - 0.5] + values[midpoint + 0.5]) / 2
                errors.append(predicted - Decimal(row[sex]))
            self._check_metrics(errors, report["by_sex"][sex])
            combined.extend(errors)
        self._check_metrics(combined, report["overall"])
        self.assertAlmostEqual(report["overall"]["mae_cm"], 1.0704635, places=7)

    def _check_metrics(self, errors, result):
        self.assertEqual(result["n"], len(errors))
        for key, value in {
            "bias_cm": sum(errors) / len(errors),
            "mae_cm": sum(map(abs, errors)) / len(errors),
            "rmse_cm": (sum(e**2 for e in errors) / len(errors)).sqrt(),
            "max_abs_error_cm": max(map(abs, errors)),
        }.items():
            self.assertAlmostEqual(result[key], float(value), places=12)
