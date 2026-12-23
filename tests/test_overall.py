"""Check the fixed benchmark denominator, canonical grading and archive replay."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from biotwinbench.challenge import overall
from biotwinbench.loader import load_json

ROOT = Path(__file__).resolve().parents[1]
PACKETS = ROOT / "evals/blind_packets"


def example(sid):
    return load_json(ROOT / "benchmarks" / sid / "examples/gold.json")["answers"]


class OverallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {"date": "2026-12-22", "version": "0.12.17", "models": []}
        self.model = self.add_model("demo", "Demo")
        self.sid = "telobench"
        self.gold = example(self.sid)
        self.task = next(iter(self.gold))

    def add_model(self, slug, name, note=""):
        model = {"slug": slug, "name": name, "note": note, "files": {}}
        self.manifest["models"].append(model)
        return model

    def submit(self, model, sid, answers):
        raw = json.dumps({"suite_id": sid, "answers": answers}).encode()
        return self.store(model, sid, raw)

    def store(self, model, sid, raw):
        path = self.root / "submissions" / model["slug"] / f"{sid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        model["files"][sid] = hashlib.sha256(raw).hexdigest()
        return path

    def replay(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))
        return overall.replay(self.root)

    def test_all_public_tasks_and_gold_examples(self):
        inventory = load_json(PACKETS / "manifest.json")
        expected = {s["suite_id"]: s["task_count"] for s in inventory["suites"]}
        self.assertEqual(len(expected), 18)
        self.assertNotIn("ontogenybench", expected)
        self.assertEqual(sum(expected.values()), 200)
        for sid, count in expected.items():
            gold = example(sid)
            tasks = load_json(PACKETS / sid / "blind_tasks.json")["tasks"]
            self.assertEqual(len(tasks), count)
            self.assertCountEqual(gold, [t["id"] for t in tasks])
            self.submit(self.model, sid, gold)
        report = self.replay()
        self.assertEqual(report["suites"], expected)
        self.assertEqual(report["total"], 200)
        (row,) = report["rows"]
        self.assertEqual(row["score"], 100)
        self.assertEqual(row["passed"], 200)
        self.assertEqual(row["attempted"], 200)
        self.assertEqual(row["total"], 200)
        for sid, n in expected.items():
            self.assertEqual(
                row["suites"][sid], {"passed": n, "attempted": n, "total": n}
            )

    def test_rank_partial_refused_and_unscored(self):
        gold = {self.task: self.gold[self.task]}
        refused = {self.task: dict(self.gold[self.task], refused=True)}
        self.submit(self.model, self.sid, gold)
        self.submit(self.add_model("z", "alpha"), self.sid, gold)
        self.submit(self.add_model("refusal", "Refusal"), self.sid, refused)
        self.submit(self.add_model("empty", "Empty"), self.sid, {})
        self.add_model("absent", "Absent", "Interrupted | no answers")
        report = self.replay()
        rows = report["rows"]
        self.assertEqual(
            [r["slug"] for r in rows], ["z", "demo", "refusal", "absent", "empty"]
        )
        self.assertEqual([r["rank"] for r in rows], [1, 1, 3, None, None])
        self.assertEqual([r["score"] for r in rows], [0.5, 0.5, 0.0, None, None])
        self.assertEqual([r["attempted"] for r in rows], [1, 1, 1, 0, 0])
        self.assertEqual(
            rows[0]["suites"][self.sid], {"passed": 1, "attempted": 1, "total": 35}
        )
        for row in rows:
            self.assertEqual(len(row["suites"]), 18)
            self.assertEqual(row["total"], 200)
            self.assertEqual(
                row["suites"]["polfidelitybench"],
                {"passed": 0, "attempted": 0, "total": 35},
            )
        board = overall.markdown(report)
        self.assertEqual(board.count("Unscored"), 2)
        self.assertIn("Interrupted &#124; no answers", board)

    def test_hash_mismatch_and_inventory(self):
        path = self.submit(self.model, self.sid, self.gold)
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.replay()
        path.write_bytes(raw)
        for extra in [path.with_name("meta.json"), path.parent.parent / "rogue"]:
            with self.subTest(path=extra):
                extra.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    self.replay()
                extra.unlink()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.replay()

    def test_reject_unknown_tasks_and_malformed_answers_even_with_valid_hash(self):
        for bad in [
            None,
            [],
            {"unknown": {"label": "x"}},
            {self.task: 0},
            {self.task: {}},
            {self.task: None},
        ]:
            with self.subTest(answers=bad), self.assertRaises(ValueError):
                self.submit(self.model, self.sid, bad)
                self.replay()
        for raw in [
            b'{"suite_id":"wrong","answers":{}}',
            b'{"suite_id":"telobench","answers":{},"extra":0}',
            b'{"suite_id":"telobench","answers":{},"answers":{}}',
            b'{"suite_id":"telobench","answers":{}',
            b"\xff",
        ]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.store(self.model, self.sid, raw)
                self.replay()
        for invalid in [
            b"NaN",
            b"Infinity",
            b"-Infinity",
            b"1e400",
            b'1,"confidence":1',
        ]:
            path = self.submit(self.model, self.sid, {self.task: {"confidence": 0.42}})
            self.store(
                self.model, self.sid, path.read_bytes().replace(b"0.42", invalid)
            )
            with (
                self.subTest(token=invalid),
                self.assertRaisesRegex(ValueError, "Invalid JSON"),
            ):
                self.replay()

    def test_manifest_rejects_unknown_suites_duplicate_names_and_bad_slugs(self):
        for changes in [
            {"slug": "../outside"},
            {"slug": "demo"},
            {"name": "DEMO"},
            {"note": "a" * 1501},
            {"note": "🧪" * 751},
            {"files": {"ontogenybench": "0" * 64}},
            {"files": {self.sid: None}},
            {"files": {self.sid: "bad"}},
        ]:
            self.add_model("other", "Other").update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.replay()
            self.manifest["models"].pop()

    def test_write_then_read_only_replay_checks_both_reports(self):
        self.submit(self.model, self.sid, self.gold)
        expected = self.replay()
        args = ["--archive", str(self.root)]
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(overall.main([*args, "--write-reports"]), 0)
            self.assertEqual(json.loads(out.getvalue()), expected)
            self.assertEqual(overall.main([*args, "--check"]), 0)
            for filename in ["results.json", "LEADERBOARD.md"]:
                path = self.root / filename
                raw = path.read_bytes()
                path.write_bytes(b"stale")
                with (
                    redirect_stderr(io.StringIO()) as err,
                    self.assertRaises(SystemExit) as exit,
                ):
                    overall.main([*args, "--check"])
                self.assertEqual(exit.exception.code, 2)
                self.assertIn(filename, err.getvalue())
                self.assertEqual(path.read_bytes(), b"stale")
                path.write_bytes(raw)
