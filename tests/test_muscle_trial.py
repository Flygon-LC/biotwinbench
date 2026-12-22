"""Reproduce the human muscle round and exercise the scoring contract."""

import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean

from biotwinbench import cli
from biotwinbench.challenge import muscle_program as program
from biotwinbench.challenge import muscle_trial as trial

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evals/aging_muscle"


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster, cls.packet, cls.arms = trial.study(ARCHIVE)
        cls.model = {
            "packet_id": cls.packet["packet_id"],
            "hypothesis": "Constant",
            "ds": 0,
            "dq": 0,
            "dx": 0,
            "size_radius": 2,
            "force_radius": 6,
        }

    def test_plan_and_packet(self):
        lock = json.loads((ARCHIVE / "commitment.json").read_bytes())
        for name, digest in lock["sources"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest
            )
        self.assertEqual(len(self.arms), 9)
        self.assertEqual(sum(len(a["days"]) for a in self.arms), 13)
        self.assertEqual({a["study"] for a in self.packet["development"]}, {"Rejc"})
        self.assertEqual(len({a["study"] for a in self.arms}), 5)
        for arm in self.arms:
            self.assertNotIn(arm["study"], json.dumps(self.packet))
            self.assertEqual(len(arm["size"]), 2 + len(arm["days"]))
            self.assertEqual(len(arm["force"]), 2 + len(arm["days"]))

    def test_no_followups_in_equations(self):
        self.assertEqual(
            set(program.INPUTS),
            {
                "age",
                "unload",
                "s0",
                "f0",
                "usual",
                "aerobic",
                "area",
                "lean",
                "s",
                "q",
                "x",
            },
        )
        changed = [
            {
                **a,
                "force": a["force"][:2],
                "size": a["size"][:2],
                "id": "x",
                "study": "y",
            }
            for a in self.arms
        ]
        self.assertEqual(
            list(map(trial.inputs, self.arms)), list(map(trial.inputs, changed))
        )
        for path in (ARCHIVE / "submissions").glob("*.json"):
            raw = path.read_bytes()
            self.assertEqual(
                trial.forecast(self.packet, changed, raw),
                trial.forecast(self.packet, self.arms, raw),
            )

    def test_equations_and_rejections(self):
        def forecast(**changes):
            return trial.forecast(
                self.packet, self.arms, json.dumps({**self.model, **changes}).encode()
            )

        for key, val in (
            ("ds", True),
            ("ds", "day"),
            ("dq", "study"),
            ("ds", "1/0"),
            ("dx", "q.real"),
            ("ds", "dq"),
            ("dx", 1001),
            ("size_radius", 0),
            ("force_radius", 51),
            ("packet_id", "other"),
            ("dq", -1.0),
            ("hypothesis", ""),
        ):
            with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                forecast(**{key: val})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            program.parse(b'{"ds":0,"ds":1}', self.packet["packet_id"])
        pred = forecast(ds="(1-s)", dq="1-q")
        for visits in pred:
            for (s, r), (f, w) in visits.values():
                self.assertAlmostEqual(s, 100)
                self.assertAlmostEqual(f, 100)
                self.assertEqual((r, w), (2, 6))

    def test_weighting_and_scales(self):
        def arm(study, days):
            return {
                "study": study,
                "id": "arm",
                "units": ["cm3", "N"],
                "days": days,
                "size": [200, 160] + [220] * len(days),
                "force": [500, 400] + [500] * len(days),
            }

        arms = [arm("A", [1, 2]), arm("A", [1]), arm("B", [1])]

        def visit(e):
            return ((110 + e, 2), (100, 4))

        result, details = trial.grade(
            arms, [{1: visit(0), 2: visit(2)}, {1: visit(4)}, {1: visit(8)}]
        )
        self.assertAlmostEqual(result["size_mae"], ((1 + 4) / 2 + 8) / 2)
        self.assertAlmostEqual(result["strength_mae"], 0)
        self.assertEqual(result["covered"], 6)
        self.assertAlmostEqual(details[-1]["size"]["native_error"], 16)
        self.assertAlmostEqual(details[0]["strength"]["native_prediction"], 500)
        self.assertAlmostEqual(
            result["omit"]["A"], ((4 + 0.4 + 6) / 1.5 + 0.8 / 1.5) / 2
        )
        self.assertAlmostEqual(program.loss(90, 5, 96), (3 + 1 + 1) / 1.5)

    def test_exact_ties(self):
        rows = [
            {"id": k, "score": s} for k, s in zip("abc", (1.0000001, 1, 1), strict=True)
        ]
        trial.rank(rows)
        self.assertEqual([r["rank"] for r in rows], [1, 1, 3])

    def test_archive_and_cli(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(
                cli.main(["aging-muscle", "--archive", str(ARCHIVE), "--check"]), 0
            )
        data = json.loads(output.getvalue())
        self.assertEqual(
            {r["id"] for r in data["entries"] + data["unscored"]}, set(self.roster)
        )
        self.assertEqual(len(data["entries"]), 7)
        self.assertEqual(len(data["controls"]), 6)
        for row in data["entries"] + data["controls"]:
            self.assertLessEqual(row["covered"], 26)
            self.assertEqual(
                row["covered"], sum(v["covered"] for v in row["by_study"].values())
            )
            for name in data["studies"]:
                self.assertAlmostEqual(
                    row["omit"][name],
                    fmean(m["score"] for s, m in row["by_study"].items() if s != name),
                )

    def test_secondary_checks_keep_original_predictions(self):
        report = json.loads((ARCHIVE / "results.json").read_bytes())
        extra = json.loads((ARCHIVE / "diagnostics.json").read_bytes())
        for row in report["controls"]:
            fixed = extra["fixed_control_widths"][row["id"]]
            self.assertEqual(fixed["score"], row["score"])
            self.assertEqual(fixed["covered"], row["covered"])
        for row in report["entries"]:
            key = row["id"]
            subset = extra["excluding_suetta_vigelso_and_franchi"][key]
            scores = row["by_study"]
            self.assertAlmostEqual(
                subset["score"],
                (scores["Lagacé"]["score"] + scores["Lim"]["score"]) / 2,
            )
            self.assertEqual(
                [v["visits"] for v in extra["by_period"][key].values()], [7, 6]
            )
        self.assertFalse(extra["passes_point_comparison"])

    def test_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = shutil.copytree(ARCHIVE, Path(tmp) / "archive")
            for name in (
                "packet.json",
                "commitment.json",
                "manifest.json",
                "observations.json",
                "submissions/opus.json",
            ):
                path = root / name
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with (
                    self.subTest(name=name),
                    self.assertRaisesRegex(ValueError, "Changed study file"),
                ):
                    trial.replay(root)
                path.write_bytes(raw)
            (root / "submissions/extra.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "inventory"):
                trial.replay(root)
