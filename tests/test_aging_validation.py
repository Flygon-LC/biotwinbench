"""Reproduce the human comparisons and test structural baseline alignment."""

import json
import unittest
from pathlib import Path
from statistics import median

from biotwinbench.simulators import aging, aging_validation, aging_validation_view


class ValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = aging_validation.validate()

    def test_archive_matches_recalculation(self):
        saved = json.loads(
            (
                Path(__file__).resolve().parents[1] / "evals/aging_validation.json"
            ).read_text()
        )

        def check(a, b):
            if isinstance(b, float):
                self.assertAlmostEqual(a, b, places=9)
            elif isinstance(b, dict):
                self.assertEqual(set(a), set(b))
                for k, v in b.items():
                    check(a[k], v)
            elif isinstance(b, list):
                for x, y in zip(a, b, strict=True):
                    check(x, y)
            else:
                self.assertEqual(a, b)

        check(self.report, saved)
        json.dumps(self.report, allow_nan=False)

    def test_paired_errors_in_dashboard(self):
        html = aging_validation_view.render(self.report)
        payload = html.split('<script id="data" type="application/json">', 1)[1]
        paired = json.loads(payload.split("</script>", 1)[0])["paired"]
        self.assertEqual(paired["n"], 10)
        self.assertEqual(
            paired["default"], self.report["sensitivity"]["pairs"][0]["mae"]
        )
        self.assertEqual(
            paired["counts"]["filtration"]["female"]["lower_mae_counts"]["legacy"], 0
        )

    def test_legacy_uses_the_same_reserves(self):
        for arm in ("reciprocal", "original"):
            old = aging_validation._legacy(42, arm)["trajectory"][0]["applied_reserves"]
            new = aging.simulate(seed=42, arm=arm, end_age=20)["development"][-1]
            self.assertEqual(set(old), set(new) - {"age"})
            for name, value in old.items():
                self.assertAlmostEqual(value, new[name])

    def test_denominators_and_sign(self):
        panel = self.report["sensitivity"]
        rows = panel["pairs"]
        self.assertEqual(len(rows), 10)
        self.assertEqual(
            {(r["seed"], r["arm"]) for r in rows},
            {(s, a) for s in (42, 0, 1, 2, 3) for a in ("original", "reciprocal")},
        )
        for name, profile in self.report["organs"]["profiles"].items():
            for group, cell in profile["strata"].items():
                with self.subTest(name=name, group=group):
                    errors = [r["mae"][name][group] for r in rows]
                    self.assertEqual(errors[0]["model"], cell["scores"]["model"]["mae"])
                    summary = panel["summary"][name][group]
                    self.assertEqual(
                        summary["paired_mae_difference"]["median"],
                        median(e["model"] - e["legacy"] for e in errors),
                    )
                    for key in ("linear", "constant", "legacy"):
                        self.assertEqual(
                            summary["lower_mae_counts"][key],
                            sum(e["model"] < e[key] for e in errors),
                        )

    def test_constant_control_exposes_mismatch(self):
        for item in self.report["organs"]["profiles"]["hemoglobin"]["strata"].values():
            self.assertLess(
                item["scores"]["constant"]["mae"], item["scores"]["model"]["mae"]
            )
        for marker in self.report["markers"]["markers"].values():
            permutation = marker["label_permutation"]
            self.assertGreater(
                permutation["at_least_observed"], permutation["permutations"] / 2
            )
