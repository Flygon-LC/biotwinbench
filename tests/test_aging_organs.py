"""Check the published series, model alignment and reference-free controls."""

import json
import math
import unittest

from biotwinbench.simulators import aging, aging_audit, aging_organs


class AgingOrgansTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = aging.simulate()
        cls.report = aging_organs.compare(cls.run_data)
        cls.profiles = cls.report["profiles"]

    def test_existing_age_profiles_preserved(self):
        json.dumps(self.report, allow_nan=False)
        legacy = aging_audit._organ_profiles(self.run_data)
        for name in ("grip", "filtration"):
            profile = self.profiles[name]
            self.assertEqual(profile["ages"], legacy["ages"])
            self.assertEqual(profile["predictions"]["model"], legacy[name]["model"])
            self.assertEqual(set(profile["strata"]), {"male", "female"})
            for sex, item in profile["strata"].items():
                self.assertEqual(item["reference"], legacy[name][sex]["reference"])
                self.assertEqual(
                    item["scores"]["model"]["signed_errors"],
                    legacy[name][sex]["model_minus_reference_points"],
                )

    def test_pulse_wave_percentiles_and_ages(self):
        profile = self.profiles["pulse_wave_velocity"]
        self.assertEqual(profile["ages"], list(range(20, 81, 5)))
        self.assertEqual(profile["anchor"], 30)
        self.assertEqual(set(profile["strata"]), {"all"})
        observed = [6.2, 6.7, 7.2, 7.5, 7.7, 7.8, 7.9, 8.1, 8.3, 8.6, 9.1, 10.0, 11.3]
        for i, value in enumerate(observed):
            self.assertAlmostEqual(
                profile["strata"]["all"]["reference"][i], 100 * value / 7.2
            )
            expected = self.run_data["trajectory"][i * 5]["organs"]["cardiovascular"][
                "pwv_m_s"
            ]
            self.assertEqual(profile["levels"]["model"][i], expected)

    def test_hemoglobin_uses_complete_bands(self):
        profile = self.profiles["hemoglobin"]
        self.assertEqual(
            profile["ages"], [[25, 34], [35, 44], [45, 54], [55, 64], [65, 74]]
        )
        self.assertEqual(profile["anchor"], [25, 34])
        for i, (lo, hi) in enumerate(profile["ages"]):
            mean = (
                sum(
                    r["organs"]["immune_hematopoietic"]["hb_g_dl"]
                    for r in self.run_data["trajectory"]
                    if lo <= r["age"] <= hi
                )
                / 10
            )
            self.assertAlmostEqual(profile["levels"]["model"][i], mean)
        for sex, tenths in (
            ("male", [153, 152, 151, 151, 148]),
            ("female", [133, 134, 136, 137, 137]),
        ):
            item = profile["strata"][sex]
            for i, value in enumerate(tenths):
                self.assertAlmostEqual(item["reference"][i], 100 * value / tenths[0])
            self.assertLess(
                item["scores"]["constant"]["mae"], item["scores"]["model"]["mae"]
            )

    def test_controls_and_unanchored_scores(self):
        for profile in self.profiles.values():
            anchor = profile["ages"].index(profile["anchor"])
            n = len(profile["ages"]) - 1
            self.assertEqual(profile["n_scored"], n)
            series = profile["predictions"]
            self.assertEqual(series["constant"], [100] * (n + 1))
            for i, value in enumerate(series["linear"]):
                f = (i - anchor) / (n - anchor)
                self.assertAlmostEqual(value, (1 - f) * 100 + f * series["model"][-1])
            for item in profile["strata"].values():
                for name, values in series.items():
                    scores = item["scores"][name]
                    errors = [
                        x - y for x, y in zip(values, item["reference"], strict=True)
                    ]
                    self.assertEqual(scores["signed_errors"], errors)
                    self.assertEqual(errors.pop(anchor), 0)
                    self.assertAlmostEqual(scores["mae"], sum(map(abs, errors)) / n)
                    self.assertAlmostEqual(scores["bias"], sum(errors) / n)
                    self.assertAlmostEqual(
                        scores["rmse"], math.sqrt(sum(e**2 for e in errors) / n)
                    )

    def test_malformed_or_perturbed_runs(self):
        rows = self.run_data["trajectory"]
        for override in (
            {"scenario": "impaired_repair"},
            {"injury": {"age": 50}},
            {"trajectory": None},
            {"trajectory": [None, *rows[1:]]},
            {"trajectory": [{"age": 20}, *rows[1:]]},
            {"trajectory": rows[:60]},
            {"trajectory": rows[:30] + rows[31:]},
        ):
            with self.subTest(keys=list(override)), self.assertRaises(ValueError):
                aging_organs.compare(self.run_data | override)
        for bad in (0, float("nan"), float("inf"), False, None):
            changed = rows.copy()
            organs = changed[10]["organs"] | {"cardiovascular": {"pwv_m_s": bad}}
            changed[10] = changed[10] | {"organs": organs}
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "pwv_m_s"):
                aging_organs.compare(self.run_data | {"trajectory": changed})
