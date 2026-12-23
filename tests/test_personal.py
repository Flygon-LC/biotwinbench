"""Regression tests for the additive BioTwinBench change track."""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copytree
from statistics import fmean, pvariance
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from biotwinbench.challenge import personal as api
from biotwinbench.challenge import personal_engine as engine
from biotwinbench.challenge.twin_v2 import read
from scripts.build_personal import panel, trial_rows


class EngineChecks(unittest.TestCase):
    def setUp(self):
        self.training = [((x, x * x), (x,), (x + 2 * x * x - 1,)) for x in range(1, 7)]
        self.held = [((x, x * x), (x,), (x + 2 * x * x,)) for x in (1, 5, 9)]
        self.data, self.hidden, self.rows = panel(
            [self.training, self.held], ["level:a", "marker:y"], ["a"], ["next"]
        )
        self.rules = [
            {"penalty": [0.1, 0.1], "prior": [0.0, 0.0], "shift": 0.0, "width": 1.0}
        ]

    def test_no_held_calibration_or_future_inputs(self):
        altered = [((x + 100, x * x + 1), (x,), (x - 100,)) for x in (1, 5, 9)]
        changed, m, _ = panel(
            [self.training, altered], self.data["features"], ["a"], ["next"]
        )
        self.assertEqual(changed, self.data)
        self.assertNotEqual(m, self.hidden)
        self.assertAlmostEqual(changed["center"][0], 3.5)
        self.assertEqual(
            engine.fit(self.data, self.rules), engine.fit(changed, self.rules)
        )

    def test_held_scalar_errors_match_quadratic_form(self):
        for mode in ("reference", "full", "local", "restricted", "drift"):
            row = engine.fit(self.data, self.rules, mode)[0]
            self.assertEqual(row[-1], -1.0)
            errors = [
                sum(x * y for x, y in zip(row, r, strict=True)) for r in self.rows
            ]
            raw, var = engine.losses(self.hidden, row)
            self.assertAlmostEqual(raw, fmean(x * x for x in errors))
            self.assertAlmostEqual(var, pvariance(errors))
            if mode == "drift":
                self.assertAlmostEqual(
                    var, engine.losses(self.hidden, [0.0, 0.0, 0.0, -1.0])[1]
                )

    def test_refit_changes_retained_slope(self):
        full = engine.fit(self.data, self.rules)[0]
        local = engine.fit(self.data, self.rules, "local")[0]
        self.assertEqual(local, engine.fit(self.data, self.rules, "restricted")[0])
        self.assertEqual(local[2], 0)
        self.assertNotAlmostEqual(local[1], full[1])
        # One retained standardized feature has a closed-form penalized slope.
        self.assertAlmostEqual(local[1], self.data["moment"][1][-1] / 1.1)

    def test_mean_shift_changes_only_absolute_score(self):
        first = engine.losses(self.hidden, engine.fit(self.data, self.rules)[0])
        self.rules[0]["shift"] = 1.0
        second = engine.losses(self.hidden, engine.fit(self.data, self.rules)[0])
        self.assertAlmostEqual(first[1], second[1])
        self.assertNotAlmostEqual(first[0], second[0])
        self.assertEqual(engine.summarize([(0, 1)], [(1, 1)])["score"], 62.5)

    def test_answer_safety_and_shape(self):
        p = read(api.default_root() / "packet.json")
        for key, value in (
            ("shift", True),
            ("penalty", [1]),
            ("shift", float("inf")),
            ("width", 0),
            ("prior", [3] * 20),
            ("width", float("nan")),
        ):
            a = engine.starter(p)
            a["models"]["physical"][0][key] = value
            with self.assertRaises(ValueError):
                engine.validate(p, a)
        a = engine.starter(p)
        a["packet_id"] = "other"
        with self.assertRaises(ValueError):
            engine.validate(p, a)

    def test_modes_and_feature_names(self):
        p = read(api.default_root() / "packet.json")
        for k, block in p["panels"].items():
            for j, name in enumerate(block["targets"]):
                restricted = engine.indices(block, j, "restricted")
                local = engine.indices(block, j, "local")
                self.assertLessEqual(set(local), set(restricted))
                self.assertIn(
                    block["features"].index("level:" + name.split(":")[1]) + 1, local
                )
                self.assertTrue(
                    all(
                        block["features"][i - 1].split(":")[0]
                        in {"demo", "level", "change"}
                        for i in restricted[1:]
                    )
                )
                self.assertLess(len(restricted), 1 + len(block["features"]), k)


class TrialJoins(unittest.TestCase):
    def workbook(self, post=5):
        names = [
            "Handgrip strength_kg",
            "Total lean mass_kg",
            "Knee extension strength_kg",
            "Timed up and go test_seconds",
        ]
        body = [
            [
                "id",
                "group",
                "age",
                *("pre_" + k for k in names),
                *("pst_" + k for k in names),
            ]
        ]
        lab = [
            [
                "id",
                "group",
                "pre_IL-6_pg/ml",
                "pre_TNF-α_pg/ml",
                "pre_GSH_µ mol/L",
                "pre_GSSG_µ mol/L",
                "pst_IL-6_pg/ml",
            ]
        ]
        for i in range(61):
            group = "PLA" if i <= 30 else "AS"
            body.append(
                [i, group, 58 if i == 0 else 60 + i % 16, i, 2, 3, 4, post, 6, 7, 8]
            )
            lab.insert(1, [i, group, 2 * i, 1, 2, 3, post])
        return {
            "Measurements of sarcopenia": SimpleNamespace(values=iter(body)),
            "Blood parameters": SimpleNamespace(values=iter(lab)),
        }

    def test_pair_by_id_exclude_ineligible_and_never_use_followup_as_input(self):
        first = trial_rows(self.workbook())
        again = trial_rows(self.workbook(321))
        self.assertEqual([len(arm) for arm in first], [30, 30])
        for j, (arm, altered) in enumerate(zip(first, again, strict=True)):
            for i, (row, other) in enumerate(
                zip(arm, altered, strict=True), start=1 + 30 * j
            ):
                self.assertEqual(row[:2], other[:2])
                self.assertNotEqual(row[2], other[2])
                self.assertEqual(row[0][1], i)
                self.assertEqual(row[0][5], 2 * i)

    def test_bad_arm_or_mismatched_pair_stops_replay(self):
        for col, val in ((0, 999), (1, "PLA"), (1, "other")):
            data = self.workbook()
            values = list(data["Blood parameters"].values)
            values[1][col] = val
            data["Blood parameters"].values = iter(values)
            with self.assertRaises(ValueError):
                trial_rows(data)


class ArchiveTests(unittest.TestCase):
    def test_development_folder_and_unranked_run(self):
        with TemporaryDirectory() as td:
            dest = Path(td) / "trial"
            args = SimpleNamespace(
                init=dest, archive=api.default_root(), submission=None
            )
            with redirect_stdout(StringIO()):
                api.command(args)
            self.assertEqual(
                {p.name for p in dest.iterdir()},
                {
                    "personal_engine.py",
                    "transfer_engine.py",
                    "packet.json",
                    "answer.json",
                    "starter.json",
                    "INSTRUCTIONS.md",
                },
            )
            subprocess.run(
                [sys.executable, "-B", "personal_engine.py"],
                cwd=dest,
                check=True,
                capture_output=True,
            )
            args.init = None
            args.submission = dest / "answer.json"
            with redirect_stdout(StringIO()) as output:
                api.command(args)
            self.assertIn("unranked", json.loads(output.getvalue()))
            for bad in ['{"x":1,"x":2}', "0" * (engine.LIMIT + 1)]:
                args.submission.write_text(bad)
                with self.assertRaises(ValueError):
                    api.command(args)

    def test_prior_totals_and_replay(self):
        board, details = api.replay(api.default_root())
        self.assertEqual(board, read(api.default_root() / "results.json"))
        self.assertEqual(details, read(api.default_root() / "diagnostics.json"))
        self.assertEqual(len(board["rows"]), 7)
        old = read(api.transfer.default_root() / "results.json")
        totals = {r["slug"]: r["score"] for r in old["rows"] + old["controls"]}
        for row in board["rows"] + board["controls"]:
            self.assertEqual(row["transfer"], totals[row["slug"]])
            if row["personal"] is None:
                self.assertIsNone(row["rank"])
                self.assertIsNone(row["score"])
            else:
                self.assertEqual(
                    row["score"], round((2 * row["transfer"] + row["personal"]) / 3, 6)
                )
        self.assertIsNone(api.combined(None, 55))
        self.assertEqual(api.combined(0, 0), 0.0)
        self.assertAlmostEqual(details["equal_log_contrasts"], 79.079606)

    def test_detect_tampering(self):
        with TemporaryDirectory() as td:
            root = Path(td) / "personal"
            copytree(api.default_root(), root)
            for name in (
                "commitment.json",
                "packet.json",
                "starter.json",
                "moments.json",
                "paired.json",
                "manifest.json",
                "submissions/astra.json",
            ):
                file = root / name
                before = file.read_bytes()
                file.write_bytes(before + b" ")
                with self.assertRaises(ValueError, msg=name):
                    api.replay(root)
                file.write_bytes(before)
