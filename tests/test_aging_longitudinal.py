"""Independent checks of calendars, denominators and passive flux accounting."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from biotwinbench.simulators import aging
from biotwinbench.simulators import aging_longitudinal as study
from biotwinbench.simulators.aging_series import SERIES

ROOT = Path(__file__).resolve().parents[1]


class RepeatedVisitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = study.validate()
        cls.series = {s["id"]: s for s in cls.live["series"]}

    def test_report_reproduces_archive(self):
        def compare(a, b):
            if isinstance(b, float):
                self.assertAlmostEqual(a, b, places=9)
            elif isinstance(b, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in b:
                    compare(a[k], b[k])
            elif isinstance(b, list):
                for x, y in zip(a, b, strict=True):
                    compare(x, y)
            else:
                self.assertEqual(a, b)

        compare(
            self.live, json.loads((ROOT / "evals/aging_longitudinal.json").read_text())
        )
        for bad in (True, 0, 3, 1.5):
            with self.assertRaises(ValueError):
                study.validate(subdivisions=bad)

    def test_measurements(self):
        self.assertEqual(len(self.series), 10)
        self.assertEqual(sum(len(r["points"]) for r in self.series.values()), 24)
        for name, expected in (
            ("older_mri", 89 / 139),
            ("young_mri", 87 / 121),
            ("added_mri", 87 / 141),
            ("donors_ct", 0.28 / 0.69),
            ("female_ct", 8.8 / 49),
            ("male_ct", 13 / 51.5),
        ):
            self.assertAlmostEqual(
                self.series[name]["points"][0]["observed"], 100 * expected
            )
        day2 = self.series["young_i"]["points"][0]
        self.assertAlmostEqual(day2["observed"], -100 * 21 / 357)
        self.assertAlmostEqual(day2["visit_mean_observed"], 100 * 87 / 356)
        self.assertAlmostEqual(
            self.series["older_iia"]["points"][1]["observed"], -500 / 467
        )

    def test_only_anchor_visits_affect_return_curve(self):
        records = {s.id: s for s in SERIES}
        control = study._controls(records)
        for name, s in records.items():
            if name == "young_mri":
                continue
            if s.changes:
                records[name] = replace(s, changes=(s.changes[0], 0, 0))
            else:
                records[name] = replace(s, means=(*s.means[:-1], -1))
        self.assertEqual(control, study._controls(records))
        fits = [
            (r["id"], p["day"])
            for r in self.series.values()
            for p in r["points"]
            if p["anchor"]
        ]
        self.assertEqual(fits, [("young_mri", 14), ("donors_ct", 11)])
        self.assertEqual(self.live["summaries"]["young_mri"]["visits"], 0)
        self.assertEqual(self.live["summaries"]["Everson"]["visits"], 2)
        self.assertEqual(sum(x["visits"] for x in self.live["summaries"].values()), 22)
        for s in self.series.values():
            for p in s["points"]:
                if p["anchor"]:
                    self.assertAlmostEqual(
                        p["observed"], p["predictions"]["exponential"]
                    )

    def test_error_scales_and_groups(self):
        for group, ids in (
            ("Skiles", ["young_i", "young_iia", "older_i", "older_iia"]),
            ("Pomfret", ["male_ct", "female_ct"]),
            ("Everson", ["donors_ct"]),
            ("older_mri", ["older_mri"]),
            ("added_mri", ["added_mri"]),
        ):
            summary = self.live["summaries"][group]
            for k in ("combined", "original", "exponential", "full", "flat"):
                errors = []
                for name in ids:
                    series = self.series[name]
                    for p in series["points"]:
                        if not p["anchor"]:
                            error = abs(p["observed"] - p["predictions"][k])
                            errors.append((error, error * series["deficit"]))
                self.assertEqual(summary["visits"], len(errors))
                for j, scale in enumerate(("mae_gap_points", "mae_baseline_pp")):
                    self.assertAlmostEqual(
                        summary[scale][k], fmean(row[j] for row in errors)
                    )

    def test_uninjured_direction_and_accounting(self):
        markers = self.live["senescence"]
        self.assertEqual(
            len({(p["timing"], p["loss"], p["day"], p["feedback"]) for p in markers}),
            16,
        )
        for p in markers:
            self.assertEqual(p["predicted"], "higher")
            self.assertGreater(p["uninjured_older_minus_young_pp"], 0)
            for group in ("young", "older"):
                x = p[group]
                self.assertAlmostEqual(x["arrest_pp"] - x["removal_pp"], x["change_pp"])
                self.assertGreater(x["replacement_pp"], 0)
        self.assertIn("unidentifiable", self.live["clearance"])

    def test_ledger_does_not_change_the_trajectory(self):
        organ = "musculoskeletal"
        for mode in study.MODES:
            start = study._birthdays(mode, {23})[23]
            baseline = aging.simulate(feedback=mode, end_age=23)["trajectory"][-1]
            self.assertEqual(
                study._tissue(start, organ).functional,
                baseline["tissues"][organ]["functional"],
            )
            plain = aging._step(23, start, 1 / study.YEAR, study.BASELINE, mode)
            tracked = study._trace(start, mode, 23, organ, (1,))[1]
            self.assertEqual(plain, tracked[:-3])
            self.assertTrue(all(x > 0 for x in tracked[-3:]))
            with self.assertRaises(ArithmeticError):
                study._flows(start, [*tracked[:-3], 0, 0, 0], organ)
            with self.assertRaises(ValueError):
                aging._step(
                    23,
                    start,
                    1 / study.YEAR,
                    study.BASELINE,
                    mode,
                    ledger_organ="wrong",
                )

    def test_delayed_loss_and_refinement(self):
        organ = "metabolic_hepatic"
        start = study._birthdays("combined", {38})[38]
        args = (start, "combined", 38, organ, (13, 14, 91))
        peer = study._trace(*args)
        hits = [
            study._trace(*args, loss=0.69, vacant=True, delay=14, subdivisions=n)
            for n in (1, 2)
        ]
        self.assertEqual(hits[0][13], peer[13])
        a, b = (study._tissue(run[14], organ) for run in (peer, hits[0]))
        self.assertAlmostEqual(a.functional * 0.31, b.functional)
        self.assertAlmostEqual(a.vacant + 0.69 * a.functional, b.vacant)
        self.assertEqual(a.stressed, b.stressed)
        for a, b in zip(hits[0][91], hits[1][91], strict=True):
            self.assertAlmostEqual(a, b, places=7)
