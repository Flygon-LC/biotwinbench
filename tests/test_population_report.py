"""Check the saved retrospective population comparison against an offline rerun."""

import json
import unittest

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
