"""Public BioTwinBench 3.0 replay, diagnostics and local submission path."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biotwinbench.challenge import transfer

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evals/transfer_v3"
WEIGHTS = {"trajectory": 25, "mobility": 20, "systems": 20, "vitals": 15}


class TransferArchive(unittest.TestCase):
    def cli(self, *args, ok=True):
        run = subprocess.run(
            [sys.executable, "-B", "-m", "biotwinbench.cli", "transfer", *args],
            check=False,
            cwd=ROOT,
            capture_output=True,
        )
        self.assertEqual(run.returncode, 0 if ok else 2, run.stderr.decode())
        if not ok:
            self.assertNotIn(b"Traceback", run.stderr)
            self.assertFalse(run.stdout)
        return run.stdout

    def test_replay_and_weights(self):
        board, diagnostics = transfer.replay(ARCHIVE)
        self.assertEqual(board["edition"], "3.0")
        self.assertEqual(len(board["rows"]), 7)
        counts = board["counts"]
        self.assertEqual(sum(counts[k]["test"] for k in WEIGHTS), 1150)
        for assay in ("telomere", "polymerase"):
            self.assertEqual(counts[assay], {"train": 7, "test": 6})
        self.assertEqual(
            {r["slug"] for r in board["controls"]},
            {"reference", "trend", "local", "ridge"},
        )
        scored = [r for r in board["rows"] if r["score"] is not None]
        self.assertTrue(scored)
        missing = next(r for r in board["rows"] if r["slug"] == "abliterated")
        self.assertIsNone(missing["score"])
        for row in board["rows"]:
            if row["score"] is None:
                for key in ("rank", "parts", "unlinked"):
                    self.assertIsNone(row[key])
                self.assertNotIn(row["slug"], diagnostics)
                self.assertTrue(row["note"].strip())
            else:
                rank = 1 + sum(r["score"] > row["score"] for r in scored)
                self.assertEqual(row["rank"], rank)
                off = diagnostics[row["slug"]]["unlinked"]
                self.assertEqual(off["score"], row["unlinked"])
                for assay in ("telomere", "polymerase"):
                    self.assertEqual(off["parts"][assay], row["parts"][assay])
        for row in scored + board["controls"]:
            parts = row["parts"]
            d = diagnostics[row["slug"]]
            shared = sum(w * parts[k] for k, w in WEIGHTS.items())
            self.assertEqual(d["longitudinal"], round(shared / 80, 6))
            total = shared + 10 * parts["telomere"] + 10 * parts["polymerase"]
            self.assertAlmostEqual(row["score"], total / 100, delta=1e-6)
            for k in WEIGHTS:
                full, masked = d["unmasked"]["parts"][k], d["masked"]["parts"][k]
                self.assertAlmostEqual(
                    parts[k], 0.75 * full + 0.25 * masked, delta=1.1e-6
                )
            if row["slug"] == "reference":
                self.assertEqual(set(parts.values()), {50})
        self.assertEqual(
            transfer.serialized(board), (ARCHIVE / "results.json").read_bytes()
        )
        self.assertEqual(
            transfer.serialized(diagnostics),
            (ARCHIVE / "diagnostics.json").read_bytes(),
        )
        self.assertEqual(
            transfer.markdown(board, diagnostics),
            (ARCHIVE / "LEADERBOARD.md").read_text(),
        )

    def test_diagnostics_use_unmasked_errors_and_restore_channel_scales(self):
        losses = {k: [1, 4, 9, 16, 36, 36, 36, 36] for k in WEIGHTS}
        losses.update(telomere=[49], polymerase=[64])
        baseline = {k: [9] * len(v) for k, v in losses.items()}
        target = {k: {"scale": [2, 5]} for k in WEIGHTS}
        d = transfer.diagnose(losses, baseline, target)
        self.assertEqual(d["masked"]["score"], 20)
        expected = sum(900 / (9 + v) for v in (1, 4, 9, 16)) / 4
        self.assertAlmostEqual(d["unmasked"]["score"], expected, places=5)
        self.assertEqual(d["rmse"]["trajectory"], [2, 10, 6, 20])
        self.assertEqual(d["rmse"]["telomere"], 7)
        self.assertEqual(d["rmse"]["polymerase"], 8)

    def test_invalid_program_does_not_stop_replay(self):
        assess = transfer.assess
        failed = False

        def fail_once(packet, target, answer, control=None):
            nonlocal failed
            if control is None and not failed:
                failed = True
                raise ValueError("Invalid entry")
            return assess(packet, target, answer, control)

        with patch.object(transfer, "assess", fail_once):
            board, diagnostics = transfer.replay(ARCHIVE)
        rejected = [r for r in board["rows"] if "failed validation" in r["note"]]
        self.assertEqual(len(rejected), 1)
        self.assertIsNone(rejected[0]["rank"])
        self.assertIsNone(rejected[0]["score"])
        self.assertNotIn(rejected[0]["slug"], diagnostics)
        self.assertEqual(board["rows"][0]["rank"], 1)

    def test_public_workflow(self):
        self.assertEqual(self.cli("--check"), (ARCHIVE / "results.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "my-model"
            self.cli("--init", work)
            self.assertEqual(
                {p.name for p in work.iterdir()},
                {
                    "INSTRUCTIONS.md",
                    "packet.json",
                    "starter.json",
                    "answer.json",
                    "transfer_engine.py",
                },
            )
            subprocess.run(
                [sys.executable, "-B", "transfer_engine.py"],
                check=True,
                cwd=work,
                capture_output=True,
            )
            answer = work / "answer.json"
            report = json.loads(self.cli("--submission", answer))
            self.assertEqual(report["unranked"]["score"], 50)
            self.assertNotIn("rank", report["unranked"])
            self.assertEqual(report["diagnostics"]["unmasked"]["score"], 50)
            edited = json.loads(answer.read_bytes())
            edited["models"]["trajectory"]["bias"][0] = 1
            answer.write_bytes(transfer.serialized(edited))
            self.cli("--init", work, ok=False)
            self.assertEqual(json.loads(answer.read_bytes()), edited)
            grade = json.loads(self.cli("--submission", answer))["unranked"]
            self.assertNotEqual(grade["score"], 50)
            self.assertEqual(grade["parts"]["mobility"], 50)
            self.assertEqual(grade["score"], grade["unlinked"])
            for bad in (b'{"a":1,"a":2}', b"{}" + b" " * 16384):
                answer.write_bytes(bad)
                self.cli("--submission", answer, ok=False)

    def test_changed_inputs_and_unexpected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            shutil.copytree(ARCHIVE, root)
            answer = next((root / "submissions").glob("*.json"))
            for path in [
                root / "commitment.json",
                root / "INSTRUCTIONS.md",
                root / "starter.json",
                root / "manifest.json",
                root / "moments.json",
                answer,
            ]:
                with self.subTest(path=path):
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    with self.assertRaises(ValueError):
                        transfer.verify(root)
                    path.write_bytes(original)
            (root / "submissions/extra.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                transfer.verify(root)
            (root / "submissions/extra.json").unlink()
            packet = json.loads((root / "packet.json").read_bytes())
            packet["panels"]["mobility"]["test"] += 1
            (root / "packet.json").write_bytes(transfer.serialized(packet))
            with self.assertRaises(ValueError):
                transfer.verify(root)

    def test_check_rejects_stale_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            shutil.copytree(ARCHIVE, root)
            for name in (
                "results.json",
                "diagnostics.json",
                "LEADERBOARD.md",
                "paired.json",
            ):
                with self.subTest(name=name):
                    path = root / name
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    self.cli("--archive", root, "--check", ok=False)
                    path.write_bytes(original)
