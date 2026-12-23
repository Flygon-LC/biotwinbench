"""Synthetic inputs only. No workbook or held-out outcomes are needed."""

import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import personal_simulator as sim

FIRST = (28, 44, 20)
SECOND = (25, 46, 21)


class PersonalSimulatorTest(unittest.TestCase):
    def test_pinned_source_and_local_join(self):
        name = sim.physical.RANCHO
        folder = Path("synthetic")
        rows = {"demo": {"v7age": "65.5", "sex": "group"}}
        with (
            patch.object(Path, "read_bytes", return_value=b"stub"),
            patch.object(sim.linked, "_read", return_value=rows) as read,
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sim.baseline(folder)
            read.assert_not_called()
            digest = hashlib.sha256(b"stub").hexdigest()
            with patch.dict(sim.physical.SHA256, {name: digest}):
                result = sim.baseline(folder)
            read.assert_called_once_with(folder / name, "SubjNo")
            self.assertEqual(result, {sim.physical._key("demo"): (65.5, "group")})

    def test_two_anchors_and_elapsed_time_in_kg(self):
        curve = {
            60: (10, 40, 0.25),
            64: (8, 32, 0.5),
            68: (6, 26, 0.625),
            72: (4, 22, 0.75),
        }
        # Ratios to each anchor average to (2, 1.5, 60).
        with patch.object(sim, "_curve", return_value=curve):
            result = sim.predict((10, 40, 20), (24, 64, 20), 60, None)
        self.assertEqual(result, ((12, 39, 37.5), (8, 33, 45)))

    def test_feedback_modes_and_fractional_years(self):
        simulate = sim.aging.simulate
        runs = {}

        def capture(**kwargs):
            result = simulate(**kwargs)
            runs[kwargs["feedback"]] = result["trajectory"]
            return result

        sim._curve.cache_clear()
        self.addCleanup(sim._curve.cache_clear)
        self.assertEqual(sim.MODES, ("original", "combined"))
        projections = {}
        with patch.object(sim.aging, "simulate", side_effect=capture) as engine:
            for mode in sim.MODES:
                result = projections[mode] = sim.predict(FIRST, SECOND, 65.5, "A", mode)
                self.assertEqual(result, sim.predict(FIRST, SECOND, 65.5, "B", mode))
                self.assertNotEqual(result, sim.predict(FIRST, SECOND, 103, "A", mode))
            self.assertEqual(engine.call_count, 2)
        self.assertNotEqual(projections["original"], projections["combined"])

        fields = (
            ("musculoskeletal", "grip_strength_kg"),
            ("musculoskeletal", "lean_mass_kg"),
            ("metabolic_hepatic", "visceral_adiposity"),
        )
        for mode, rows in runs.items():
            for i, (organ, field) in enumerate(fields):
                # Average the two neighboring birthdays at each half-year.
                annual = {r["age"]: r["organs"][organ][field] for r in rows}
                a, b, c, d = ((annual[t] + annual[t + 1]) / 2 for t in (65, 69, 73, 77))
                for visit, target in zip(projections[mode], (c, d), strict=True):
                    expected = (FIRST[i] * target / a + SECOND[i] * target / b) / 2
                    self.assertAlmostEqual(visit[i], expected)

    def test_reject_bad_inputs_before_simulation(self):
        with patch.object(sim, "_curve") as curve:
            for age in (19, 103.1, float("nan"), None):
                with self.assertRaises(ValueError):
                    sim.predict(FIRST, SECOND, age, "A")
            for bad in (None, (1, 2), (1, 2, 3, 4), (1, 0, 3), (1, 2, float("inf"))):
                with self.assertRaises(ValueError):
                    sim.predict(bad, SECOND, 70, "A")
                with self.assertRaises(ValueError):
                    sim.predict(FIRST, bad, 70, "A")
            with self.assertRaises(ValueError):
                sim.predict(FIRST, SECOND, 70, "A", "unknown")
            curve.assert_not_called()
