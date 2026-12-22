"""Check the saved retrospective population comparison against an offline rerun."""

import json
import unittest
from hashlib import sha256

from biotwinbench.loader import repo_root
from biotwinbench.simulators import period_tables, population


class PopulationReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = repo_root() / "evals" / "population.json"
        cls.saved = json.loads(path.read_text(encoding="utf-8"))

    def test_report_matches_rerun(self):
        def compare(saved, actual, path):
            if isinstance(saved, dict):
                self.assertEqual(saved.keys(), actual.keys(), path)
                for key, value in saved.items():
                    compare(value, actual[key], f"{path}.{key}")
            elif isinstance(saved, float):
                self.assertAlmostEqual(saved, actual, places=8, msg=path)
            else:
                self.assertEqual(saved, actual, path)

        compare(self.saved, population.audit(), "population")

    def test_earlier_years_are_scored_separately(self):
        early = self.saved["earlier_forecast_check"]
        self.assertEqual(set(early["by_year"]), {"2018", "2019"})
        for key in early["mean_mae_pp"]:
            values = []
            for year, row in early["by_year"].items():
                self.assertNotIn(year, self.saved["by_year"])
                self.assertEqual(row["table_years"], list(range(int(year) - 8, int(year) - 3)))
                values.append(row["mae_pp"][key])
            self.assertAlmostEqual(sum(values) / 2, early["mean_mae_pp"][key])

    def test_archived_2027_forecast(self):
        path = repo_root() / "evals" / "population_2027.json"
        # Archive of record. Never regenerate this file to accommodate a
        # new method or revised input table. Version later forecasts separately.
        raw = path.read_bytes()
        self.assertEqual(
            sha256(raw).hexdigest(),
            "f5f92339f3db83f86ace0aa1be6e21e2533f16465d482637f28854ef951f18f3",
        )
        frozen = json.loads(raw)
        self.assertEqual(frozen["table_years"], [2020, 2021, 2022, 2023, 2024])
        self.assertEqual(frozen["rate_years"], [])
        self.assertEqual(frozen["year"], 2027)
        self.assertFalse(frozen["trend_guard"]["fallback_to_median"])
        actual = population.project(2027)
        self.assertEqual(actual["curves"].keys(), frozen["curves"].keys())
        for name, curve in actual["curves"].items():
            saved = frozen["curves"][name]
            self.assertEqual(set(saved), {str(a) for a in range(20, 101)})
            for age, value in curve.items():
                self.assertAlmostEqual(saved[str(age)], value, places=10, msg=name)

    def test_overall_mae_weights_all_five_years_equally(self):
        yearly = self.saved["by_year"]
        self.assertEqual(set(yearly), {"2020", "2021", "2022", "2023", "2024"})
        self.assertEqual(self.saved["ages_per_year"], 80)
        for section in ("forecast", "reconstruction"):
            averages = self.saved["mean_mae_pp"][section]
            for year in yearly.values():
                self.assertEqual(averages.keys(), year[section].keys())
            for method, mean in averages.items():
                total = sum(y[section][method]["mae_pp"] for y in yearly.values())
                self.assertAlmostEqual(mean, total / 5, places=12, msg=method)

    def test_trend_sensitivity_excludes_shared_windows_together(self):
        years = self.saved["by_year"]
        checks = self.saved["trend_sensitivity_mae_pp"]
        windows = {
            "2013-2017": {"2020"},
            "2014-2018": {"2021", "2022"},
            "2016-2020": {"2023"},
            "2017-2021": {"2024"},
        }
        for kind, groups in (
            ("omit_year", {y: {y} for y in years}),
            ("omit_window", windows),
        ):
            self.assertEqual(checks[kind].keys(), groups.keys())
            for label, omitted in groups.items():
                retained = years.keys() - omitted
                scores = checks[kind][label]
                for method in ("flat_shape", "guarded_trend", "guarded_linked"):
                    total = sum(
                        years[y]["forecast"][method]["mae_pp"] for y in retained
                    )
                    self.assertAlmostEqual(scores[method], total / len(retained))
                self.assertLess(scores["guarded_trend"], scores["flat_shape"])

    def test_guarded_improvement_uses_only_two_distinct_windows(self):
        improved = set()
        for year, row in self.saved["by_year"].items():
            scores = row["forecast"]
            guarded = scores["guarded_trend"]["mae_pp"]
            baseline = scores["flat_shape"]["mae_pp"]
            if row["trend_guard"]["fallback_to_median"]:
                self.assertEqual(guarded, baseline)
            else:
                self.assertLess(guarded, baseline, msg=year)
                improved.add(tuple(row["table_years"]))
        self.assertEqual(len(improved), 2)
        averages = self.saved["mean_mae_pp"]["forecast"]
        self.assertAlmostEqual(averages["flat_shape"], 1.39920273)
        self.assertLess(averages["guarded_trend"], averages["guarded_linked"])
        self.assertGreater(averages["unguarded_trend"], averages["flat_shape"])

    def test_flat_2019_uses_the_same_five_year_endpoints(self):
        # Equal log hazards give geometric interpolation within each band.
        prior = period_tables.survival(2019)
        target = period_tables.survival(2023)
        errors = []
        for lo in range(20, 100, 5):
            ratio = prior[lo + 5] / prior[lo]
            for offset in range(1, 6):
                flat = prior[lo] * ratio ** (offset / 5)
                errors.append(abs(flat - target[lo + offset]))
        comparison = self.saved["same_2019_anchor_vs_2023"]
        mae = comparison["flat_2019"]["mae_pp"]
        self.assertAlmostEqual(mae, 100 * sum(errors) / 80, places=12)
        self.assertLess(mae, comparison["recalibrated_pooled"]["mae_pp"])
