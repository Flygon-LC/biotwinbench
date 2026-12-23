"""Replay and tamper checks for the human follow-up leaderboard."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from biotwinbench.challenge import linked

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evals/linked_v21"


class LinkedArchive(unittest.TestCase):
    def test_report(self):
        report, rmse = linked.replay(ARCHIVE)
        self.assertEqual(sum(report["counts"].values()), 1388)
        self.assertEqual(len(report["rows"]), 7)
        for control in report["controls"]:
            self.assertEqual(
                control["followup"], round(fmean(control["parts"].values()), 6)
            )
        self.assertEqual(report["controls"][0]["followup"], 50)
        old = linked.read(ROOT / "evals/twin_v2/results.json")
        prior = {r["slug"]: r for r in old["rows"]}
        for r in report["rows"]:
            slug = r["slug"]
            self.assertEqual(prior[slug]["score"], r["pilot"])
            if r["followup"] is not None:
                self.assertEqual(r["followup"], round(fmean(r["parts"].values()), 6))
                self.assertEqual(r["clinical"], round(fmean(r["without"].values()), 6))
                self.assertEqual(sum(map(len, rmse[slug]["full"].values())), 10)
            if None in [r["followup"], r["pilot"]]:
                self.assertIsNone(r["score"])
                self.assertIsNone(r["rank"])
            else:
                self.assertEqual(r["score"], round((r["followup"] + r["pilot"]) / 2, 6))
                self.assertEqual(
                    r["rank"],
                    1
                    + sum(
                        other["score"] is not None and other["score"] > r["score"]
                        for other in report["rows"]
                    ),
                )
        self.assertEqual(
            linked.serialized(report), (ARCHIVE / "results.json").read_bytes()
        )
        self.assertEqual(linked.serialized(rmse), (ARCHIVE / "rmse.json").read_bytes())
        self.assertEqual(
            linked.markdown(report), (ARCHIVE / "LEADERBOARD.md").read_text()
        )

    def test_invalid_fold_leaves_other_policies_ranked(self):
        compile_policy = linked.engine.compile_policy
        first = linked.read(ARCHIVE / "submissions/astra.json")

        def invalid_on_fold(packet, answer):
            if answer == first:
                answer["rules"]["kidney"]["penalty"] = "0.25 - 1*own"
            return compile_policy(packet, answer)

        with patch.object(linked.engine, "compile_policy", invalid_on_fold):
            board, rmse = linked.replay(ARCHIVE)
        rows = {r["slug"]: r for r in board["rows"]}
        self.assertNotIn("astra", rmse)
        self.assertIsNone(rows["astra"]["rank"])
        self.assertIsNone(rows["astra"]["followup"])
        self.assertIn("failed validation", rows["astra"]["note"])
        self.assertEqual(rows["opus"]["rank"], 1)

    def test_starter(self):
        report, _ = linked.replay(ARCHIVE)
        start, rmse = linked.replay(ARCHIVE, ARCHIVE / "starter.json")
        self.assertEqual(start["clinical"], 50)
        self.assertEqual(start["parts"], report["controls"][1]["parts"])
        self.assertEqual(rmse["clinical"].keys(), report["counts"].keys())

    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "test"
            shutil.copytree(ARCHIVE, root)
            for file in (
                "packet.json",
                "commitment.json",
                "moments.json",
                "manifest.json",
                "pilot.json",
                "INSTRUCTIONS.md",
                "starter.json",
                "submissions/astra.json",
            ):
                with self.subTest(file=file):
                    path = root / file
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    with self.assertRaises(ValueError):
                        linked.verify(root)
                    path.write_bytes(original)
            (root / "submissions/extra.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                linked.verify(root)

    def test_cli(self):
        cli = [
            sys.executable,
            "-B",
            "-m",
            "biotwinbench.cli",
            "linked",
            "--archive",
            str(ARCHIVE),
        ]
        out = subprocess.run(
            [*cli, "--check"], cwd=ROOT, check=True, capture_output=True
        )
        self.assertEqual(json.loads(out.stdout), linked.read(ARCHIVE / "results.json"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_bytes(b'{"rules":0,"rules":1}')
            out = subprocess.run(
                [*cli, "--submission", str(path)],
                check=False,
                cwd=ROOT,
                capture_output=True,
            )
            self.assertEqual(out.returncode, 2)
            self.assertNotIn(b"Traceback", out.stderr)
            self.assertFalse(out.stdout)

    def test_tied_scores_and_zero(self):
        rows = [
            {"name": k, "score": v, "rank": None}
            for k, v in zip("bdac", [80, None, 80, 0])
        ]
        linked.rank(rows)
        self.assertEqual(
            [(r["name"], r["rank"]) for r in rows],
            [("a", 1), ("b", 1), ("c", 3), ("d", None)],
        )
