"""Synthetic grip transfer checks, with neither research source loaded."""

import math
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import transport_visit as check


def training():
    return [
        (60 + i, i % 2, (a, 0, 0), (b, 0, 0), (c, 0, 0))
        for i, (a, b, c) in enumerate(
            [(20, 21, 22), (24, 22, 21), (20, 20, 19), (26, 24, 24)]
        )
    ]


FLAT = {age: (10, 0, 0) for age in range(20, 116)}


class TransportVisitTest(unittest.TestCase):
    def test_two_anchors_follow_external_calendar(self):
        curve = {age: (100 - age / 2, 0, 0) for age in FLAT}
        out = check._fit(training(), curve)(80, 20, 16)
        self.assertEqual(out["repeat"], 16)
        self.assertEqual(out["mean"], 18)
        self.assertAlmostEqual(out["combined"], (20 / 60 + 16 / 59.75) * 59.25 / 2)
        with self.assertRaisesRegex(ValueError, "positive"):
            check._fit(training(), curve)(80, 0, 16)

    def test_flat_physiology_matches_refit_and_scales_intercept(self):
        rows = [(a, s, x, y, ((x[0] + y[0]) * 0.45,)) for a, s, x, y, _ in training()]
        out = check._fit(rows, FLAT)(80, 15, 19)
        self.assertEqual(out["refit"], out["calibrated"])
        self.assertAlmostEqual(out["refit"], 17 * 0.9 ** (1.25 / 6))

    def test_difference_term_is_unscaled_and_ridge_shrunk(self):
        # Age and second reading are constant. The log difference has nonzero mean.
        rows = []
        for diff in (0.1, 0.3):
            first = 20 * math.exp(-diff)
            outcome = (first + 20) / 2 * math.exp(-0.5 * diff)
            rows.append((65, 1, (first,), (20,), (outcome,)))
        out = check._fit(rows, FLAT)(82, 20 * math.exp(-0.25), 20)
        slope = -0.5 / 1.1
        drift = -0.1 - slope * 0.2
        self.assertAlmostEqual(
            out["refit"], out["mean"] * math.exp(1.25 / 6 * drift + slope * 0.25)
        )

    def test_paired_sign_and_fixed_errors(self):
        report = check._report(
            [{"calibrated": d, "refit": -3 * d, "combined": d} for d in (-1, 1)]
        )
        self.assertEqual(report["metrics"]["refit"], {"rmse": 3, "bias": 0})
        self.assertEqual(report["gains"]["refit"], {"delta": 2, "lower": 2, "upper": 2})
        self.assertEqual(report["gains"]["combined"]["delta"], 0)

    def test_training_precedes_external_read_and_outcomes_only_shift_errors(self):
        folder = Path("synthetic")
        with (
            patch.object(
                check.extension_people,
                "panels",
                return_value={"development": training()},
            ),
            patch.object(check.personal_simulator, "_curve", return_value=FLAT),
            patch.object(check.visit_external, "records") as records,
            patch.object(check, "RESAMPLES", 100),
        ):
            records.return_value = [(80, 16, 17, 18), (85, 20, 18, 20)]
            result = check.analyze(folder)
            self.assertEqual(check.analyze(folder), result)
            records.return_value = [(80, 16, 17, 20), (85, 20, 18, 22)]
            shifted = check.analyze(folder)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["metrics"]["repeat"]["bias"], -1.5)
        self.assertEqual(result["metrics"]["repeat"]["rmse"], round(math.sqrt(2.5), 6))
        for name, row in result["metrics"].items():
            self.assertAlmostEqual(shifted["metrics"][name]["bias"], row["bias"] - 2)
