"""Check the retired scoring rule independently of model development."""

import io
import json
import math
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean

from biotwinbench import cli
from biotwinbench.challenge import aging_simulation as board

ROOT = Path(__file__).resolve().parents[1] / "evals" / "aging_simulation_v1"


class ScoringTests(unittest.TestCase):
    def test_conjunctive_thresholds(self):
        def grade(values, radius=2):
            return board.score_battery(
                {"n": 4, "tolerance": 1}, [0] * 4, values, radius
            )

        score, detail, scaled = grade([0, 1, -1, 2], 1)
        self.assertEqual(
            score, {"mae": 1, "max_error": 2, "coverage": 3, "passed": True}
        )
        self.assertEqual(scaled, 1)
        self.assertEqual(detail["mean_interval_score"], 4.5)
        self.assertFalse(grade([0, 1, 1, 2], 0.99)[0]["passed"])
        self.assertFalse(grade([1, 1, 1, 1.0000000001])[0]["passed"])
        self.assertFalse(grade([0, 0, 0, 2.001])[0]["passed"])
        with self.assertRaises(ValueError):
            grade([1, 1, 1])

    def test_gate_and_controls(self):
        packet = json.loads((ROOT / "packet.json").read_text())
        program = json.loads((ROOT / "simple.json").read_text())
        obs = {b["id"]: [0] * b["n"] for b in packet["batteries"]}
        base, details = board._grade(
            "candidate", "Example", packet, obs, json.dumps(program).encode()
        )
        self.assertTrue(base["valid"])
        self.assertGreater(details["frozen_cell_pools"]["grip"]["mean_change"], 0)
        program["annual"]["stress"] = 2
        for raw in (None, b"{}", json.dumps(program).encode()):
            row, detail = board._grade("candidate", "Example", packet, obs, raw)
            self.assertFalse(row["valid"])
            self.assertEqual(row["passed"], 0)
            self.assertIsNone(row["rank"])
            self.assertEqual(detail, {})

    def test_aggregates_cannot_identify_mechanisms(self):
        packet = json.loads((ROOT / "packet.json").read_text())
        candidate = json.loads((ROOT / "simple.json").read_text())
        initial = board.predictions(candidate, packet)
        # Change both telomere fluxes and both correction fractions while
        # preserving net changes. Only roundoff can distinguish these programs.
        candidate["annual"].update(loss=0.06, extension=0.03, proof=0.8, repair=0.95)
        rival = board.predictions(candidate, packet)
        for key in initial:
            for a, b in zip(initial[key], rival[key], strict=True):
                self.assertAlmostEqual(a, b, places=9)

    def test_label_free_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("commitment.json", "packet.json", "simple.json"):
                shutil.copy(ROOT / name, directory)
            args = [
                "aging-simulation",
                "--archive",
                directory,
                "--trajectory",
                str(Path(directory) / "simple.json"),
            ]
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(args), 0)
        result = json.loads(out.getvalue())
        for history in result["annual"].values():
            self.assertEqual(list(map(int, history)), list(range(20, 91)))
            self.assertEqual(len(history["45"]), 11)
            self.assertIn("arrested", history["80"]["blood"])
        for case in result["visits"]:
            series = case["recovery_pct_from_day_zero"]
            self.assertEqual(series[0], 0)
            self.assertEqual(len(series), 1 + max(case["days"]))

    def test_rank(self):
        rows = [
            {
                "slug": slug,
                "passed": passed,
                "error": error,
                "valid": error is not None,
                "rank": None,
            }
            for slug, passed, error in [
                ("e", 0, None),
                ("d", 0, 0),
                ("b", 1, 3),
                ("a", 1, 3),
                ("c", 1, 1),
            ]
        ]
        board._rank(rows)
        self.assertEqual([r["slug"] for r in rows], list("cabde"))
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3, 4, None])

    def test_independent_archive_arithmetic(self):
        summaries = json.loads((ROOT / "results.json").read_text())
        predictions = json.loads((ROOT / "predictions.json").read_text())
        observed = json.loads((ROOT / "observations.json").read_text())
        self.assertEqual(sum(map(len, observed.values())), 75)
        self.assertEqual(len(summaries["rows"]), 7)
        self.assertEqual(len(summaries["controls"]), 2)
        for row in summaries["rows"] + summaries["controls"]:
            if not row["valid"]:
                self.assertIsNone(row["rank"])
                continue
            count, scaled = 0, []
            for b in summaries["batteries"]:
                key = b["id"]
                s = row["scores"][key]
                d = predictions[row["slug"]][key]
                errors = [
                    abs(a - v)
                    for a, v in zip(d["prediction"], observed[key], strict=True)
                ]
                self.assertEqual(len(errors), b["n"])
                self.assertAlmostEqual(fmean(errors), s["mae"], places=8)
                self.assertAlmostEqual(max(errors), s["max_error"], places=8)
                self.assertLessEqual(d["radius"], 2 * b["tolerance"])
                self.assertLessEqual(
                    sum(e <= d["radius"] - 1e-9 for e in errors), s["coverage"]
                )
                self.assertGreaterEqual(
                    sum(e <= d["radius"] + 1e-9 for e in errors), s["coverage"]
                )
                passed = (
                    s["mae"] <= b["tolerance"]
                    and s["max_error"] <= 2 * b["tolerance"]
                    and s["coverage"] >= math.ceil(0.75 * len(errors))
                )
                self.assertEqual(s["passed"], passed)
                count += passed
                scaled.append(fmean(errors) / b["tolerance"])
                self.assertAlmostEqual(
                    d["mean_interval_score"],
                    fmean(
                        2 * d["radius"] + 10 * max(e - d["radius"], 0) for e in errors
                    ),
                    places=7,
                )
            self.assertEqual(row["passed"], count)
            self.assertAlmostEqual(fmean(scaled), row["error"], places=8)

    def test_checked_replay_and_candidate(self):
        args = ["aging-simulation", "--archive", str(ROOT)]
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(args + ["--check"]), 0)
        report = json.loads(out.getvalue())
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                cli.main(args + ["--submission", str(ROOT / "simple.json")]), 0
            )
        self.assertEqual(
            json.loads(out.getvalue())["row"]["scores"], report["controls"][1]["scores"]
        )

    def test_archive_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "pilot"
            shutil.copytree(ROOT, copy)
            for name in (
                "commitment.json",
                "packet.json",
                "observations.json",
                "simple.json",
            ):
                path = copy / name
                data = path.read_bytes()
                path.write_text("{}")
                with self.assertRaises(ValueError):
                    board.load_study(copy)
                path.write_bytes(data)
            extra = copy / "submissions" / "unregistered.json"
            extra.write_text("{}")
            with self.assertRaisesRegex(ValueError, "inventory"):
                board.replay(copy)
            extra.unlink()
            file = next((copy / "submissions").glob("*.json"))
            file.write_bytes(file.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Changed submission"):
                board.replay(copy)
