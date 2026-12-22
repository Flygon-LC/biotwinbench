"""Replay uses the same stateful grader as the host, never the logged verdict."""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from random import Random

from biotwinbench.challenge.inquiry import Inquiry
from biotwinbench.challenge.inquiry2 import Inquiry2
from biotwinbench.challenge.inquiry3 import Inquiry3
from biotwinbench.challenge.inquiry_reference import solve
from biotwinbench.challenge.inquiry_replay import replay

_RUN = {"run": [[0, 0, 0]] * 16}
_SUBMIT = {"model": {}, "witness": [], "explanation": ""}


def _record(lab, action):
    return {"action": action, "result": lab.step(action)}


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


class InquiryReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "a-0.jsonl"
        self.manifest = self.root / "plan.json"
        self.plan = self._plan(Inquiry)

    def _plan(self, engine):
        seeds = ["fixture-one", "fixture-two"]
        packets = [engine(s).packet() for s in seeds]
        plan = {"track": packets[0]["track"], "models": ["a", "b"], "seeds": seeds,
                "packets": [packet["packet_id"] for packet in packets]}
        self.manifest.write_text(json.dumps(plan))
        return plan

    def _cli(self):
        return subprocess.run(
            [sys.executable, "-m", "biotwinbench.challenge.inquiry_replay", str(self.root)],
            text=True, capture_output=True, check=False,
        )

    def test_all_outcomes_and_cli(self):
        a, b = self.plan["seeds"]
        lab = Inquiry(a)
        records = []

        def experiment(rows):
            records.append(_record(lab, {"run": rows}))
            return records[-1]["result"]

        submission = solve(lab.packet(), experiment)
        records.append(_record(lab, submission))
        _write(self.path, records)
        _write(self.root / "a-1.jsonl", [_record(Inquiry(b), _RUN)])
        _write(self.root / "b-0.jsonl", [_record(Inquiry(a), _SUBMIT)])
        cli = self._cli()
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertNotIn(a, cli.stdout)
        report = json.loads(cli.stdout)
        self.assertEqual(report["track"], "inquiry-1")
        self.assertEqual(report["draws"], 2)
        self.assertEqual(report["runs"], 9)
        self.assertFalse(report["sha256_verified"])
        self.assertEqual(report["counts"], {"missing": 1, "incomplete": 1, "failed": 1, "passed": 1})
        self.assertEqual(report["models"]["a"]["draws"], [
            {"draw": 0, "runs": 8, "status": "passed"},
            {"draw": 1, "runs": 1, "status": "incomplete"},
        ])
        self.assertEqual(report["models"]["b"], {
            "runs": 0, "counts": {"missing": 1, "incomplete": 0, "failed": 1, "passed": 0},
            "draws": [{"draw": 0, "runs": 0, "status": "failed"},
                      {"draw": 1, "runs": 0, "status": "missing"}],
        })
        records[-1]["result"]["hidden_max_error"] += 1e-16
        _write(self.path, records)
        with self.assertRaisesRegex(ValueError, "line 9"):
            replay(self.root)

    def test_inquiry_2_uses_its_own_budget_and_final_action(self):
        plan = self._plan(Inquiry2)
        lab = Inquiry2(plan["seeds"][0])
        records = [_record(lab, _RUN) for _ in range(9)]
        submit = {"model": {}, "tests": [], "forecast": []}
        _write(self.path, [*records, _record(lab, submit)])
        report = replay(self.root)
        self.assertEqual(report["track"], "inquiry-2")
        self.assertEqual(report["runs"], 9)
        self.assertEqual(report["counts"]["failed"], 1)
        _write(self.path, [*records, records[-1]])
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            replay(self.root)

    def test_inquiry_3_validates_packets_without_transcripts(self):
        plan = self._plan(Inquiry3)
        report = replay(self.root)
        self.assertEqual(report["track"], "inquiry-3")
        self.assertEqual(report["counts"]["missing"], 4)
        self.assertEqual(report["runs"], 0)
        self.assertIsNone(report["models"]["a"]["draws"][0]["failed_checks"])
        self.manifest.write_text(json.dumps({**plan, "packet_revision": "pilot"}))
        with self.assertRaisesRegex(ValueError, "Unsupported packet revision"):
            replay(self.root)
        self.manifest.write_text(json.dumps({**plan, "packets": plan["packets"][::-1]}))
        with self.assertRaisesRegex(ValueError, "Packet ID mismatch"):
            replay(self.root)

    def test_inquiry_3_replays_noisy_runs_exactly(self):
        plan = self._plan(Inquiry3)
        lab = Inquiry3(plan["seeds"][0])
        records = [_record(lab, _RUN) for _ in range(2)]
        self.assertNotEqual(records[0]["result"]["y"], records[1]["result"]["y"])
        _write(self.path, records)
        report = replay(self.root)
        self.assertEqual(report["models"]["a"]["draws"][0], {
            "draw": 0, "status": "incomplete", "runs": 2, "failed_checks": None,
        })
        y = records[1]["result"]["y"]
        y[0] = math.nextafter(y[0], math.inf)
        _write(self.path, records)
        with self.assertRaisesRegex(ValueError, "line 2: Recorded result does not match"):
            replay(self.root)

    def test_inquiry_3_reports_only_replayed_failures(self):
        plan = self._plan(Inquiry3)
        lab = Inquiry3(plan["seeds"][0])
        model = {"gate": 0, "dwell": 1, "on": 1, "off": 1, "lags": [1] * 3,
                 "modes": [0] * 3, "shift": 0, "branches": [[0] * 11] * 2}
        rng = Random(12)
        tests = [[[rng.uniform(-1, 1) for _ in range(3)] for _ in range(16)] for _ in range(4)]
        submit = {"model": model, "tests": tests, "forecast": [[0] * 16] * 4}
        records = [_record(lab, _RUN), _record(lab, submit)]
        _write(self.path, records)
        checks = records[-1]["result"]["checks"]
        failures = [name for name, ok in checks.items() if not ok]
        self.assertIn("design", failures)
        self.assertTrue(any(checks.values()))
        invalid = _record(Inquiry3(plan["seeds"][1]), {**submit, "model": {}})
        _write(self.root / "a-1.jsonl", [invalid])
        report = replay(self.root)
        self.assertEqual(report["counts"]["failed"], 2)
        self.assertEqual(report["models"]["a"]["draws"], [
            {"draw": 0, "runs": 1, "status": "failed", "failed_checks": failures},
            {"draw": 1, "runs": 0, "status": "failed", "failed_checks": None,
             "error": invalid["result"]["error"]},
        ])
        checks["design"] = True
        _write(self.path, records)
        with self.assertRaisesRegex(ValueError, "line 2: Recorded result does not match"):
            replay(self.root)

    def test_revision_is_explicit_and_does_not_change_experiments(self):
        plan = self._plan(Inquiry2)
        plan["packets"] = [Inquiry2(s).packet(pilot=True)["packet_id"] for s in plan["seeds"]]
        self.manifest.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "Packet ID mismatch"):
            replay(self.root)
        plan["packet_revision"] = "pilot"
        self.manifest.write_text(json.dumps(plan))
        lab = Inquiry2(plan["seeds"][0])
        _write(self.path, [_record(lab, _RUN)])
        self.assertEqual(replay(self.root)["runs"], 1)
        self.assertEqual(lab.packet(pilot=True)["passive"], lab.packet()["passive"])
        self.assertIn("flat JSON array", lab.packet()["instructions"])

    def test_plan_checked_even_without_transcripts(self):
        for override in ({"packets": self.plan["packets"][::-1]}, {"packets": ["bad"]},
                         {"seeds": ["same", "same"]}, {"models": []}, {"models": ["../a"]},
                         {"models": ["a", "a"]}, {"track": "unknown"}, {"unexpected": True},
                         {"sha256": None}):
            with self.subTest(fields=override.keys()), self.assertRaises(ValueError):
                self.manifest.write_text(json.dumps({**self.plan, **override}))
                replay(self.root)
        self.manifest.write_text('{"track":"inquiry-1",' + json.dumps(self.plan)[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay(self.root)

    def test_strict_records_and_finality(self):
        lab = Inquiry(self.plan["seeds"][0])
        run = _record(lab, _RUN)
        final = _record(lab, _SUBMIT)
        altered = [[{**run, "result": {**run["result"], "id": False}}],
                   [{**run, "result": {**run["result"], "y": [0] * 16}}],
                   [{**run, "action": {"run": [[1, 0, 0]] * 16}}],
                   [run, {**final, "result": {**final["result"], "passed": True}}],
                   [run, {**final, "action": {**_SUBMIT, "explanation": float("inf")}}],
                   [run, final, run], [run, run], [{**run, "extra": 0}], [None], []]
        for i, records in enumerate(altered):
            with self.subTest(case=i), self.assertRaises(ValueError):
                _write(self.path, records)
                replay(self.root)
        self.path.write_text(json.dumps(run).replace('"id": 0', '"id": 0, "id": 0'))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay(self.root)
        cli = self._cli()
        self.assertNotEqual(cli.returncode, 0)
        self.assertEqual(cli.stdout, "")
        self.assertIn("a-0.jsonl line 1", cli.stderr)

    def test_extra_transcripts_rejected(self):
        (self.root / "nested").mkdir()
        for name in ("unknown-0.jsonl", "a-2.jsonl", "b-01.jsonl", "nested/b-0.jsonl"):
            path = self.root / name
            path.touch()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unexpected transcript"):
                replay(self.root)
            path.unlink()

    def test_pinned_inventory_and_action_bytes(self):
        final = _record(Inquiry(self.plan["seeds"][0]), _SUBMIT)
        _write(self.path, [final])
        self.plan["sha256"] = {self.path.name: hashlib.sha256(self.path.read_bytes()).hexdigest()}
        self.manifest.write_text(json.dumps(self.plan))
        self.assertTrue(replay(self.root)["sha256_verified"])
        other = self.root / "b-0.jsonl"
        _write(other, [final])
        with self.assertRaisesRegex(ValueError, "inventory"):
            replay(self.root)
        other.unlink()
        _write(self.path, [{**final, "action": {**_SUBMIT, "explanation": "same verdict"}}])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            replay(self.root)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "inventory"):
            replay(self.root)
