"""Knowledge must never revise the frozen scores or silently fill absent controls."""

import json
import tempfile
import unittest
from pathlib import Path

from biotwinbench.discovery.knowledge import report
from biotwinbench.loader import load_json, load_suite


class KnowledgeTests(unittest.TestCase):
    def test_frozen_scores_and_coverage(self):
        runs = Path("evals/runs")
        board = report(runs)
        entries = {e["model_slug"]: e for e in board["entries"]}
        self.assertEqual((board["tasks"], board["controls"]), (200, 55))
        for original in load_json(Path("evals/leaderboard.json"))["entries"]:
            new = entries[original["model_slug"]]["all"]
            self.assertEqual(original["passed_tasks"], new["passed"])
            self.assertEqual(original["total_tasks"], new["eligible"])
            self.assertEqual(original["pass_rate"], round(new["legacy_pass_rate"], 4))
            self.assertEqual(
                new["attempted"] + new["excluded"] + new["missing"] + new["refused"] + new["invalid"], 200
            )
        self.assertEqual(entries["grok-4.6"]["knowledge"], 1.0)
        self.assertEqual(entries["naive-constant-baseline"]["knowledge"], 0.0)
        for model in ("esm2-650m", "claude-sonnet-5-5", "gemini-4-carbon-closed-book"):
            self.assertIsNone(entries[model]["knowledge"])
        self.assertEqual(entries["esm2-650m"]["by_tier"]["control"]["eligible"], 0)
        self.assertEqual(entries["claude-sonnet-5-5"]["all"]["refused"], 162)
        diagnostics = entries["grok-4.6"]["by_tier"]["apex"]
        self.assertGreaterEqual(diagnostics["scope_only"], 3)
        self.assertGreaterEqual(diagnostics["format_only"], 1)
        failures = entries["naive-constant-baseline"]["all"]["failing_tasks_by_reason"]
        self.assertTrue(all(failures[k] > 0 for k in ("content", "scope", "conservation")))
        self.assertGreater(entries["abliterated-glm-5.3"]["all"]["failing_tasks_by_reason"]["overclaim"], 0)

    def test_no_cherry_picking_or_disclosure(self):
        suite, folder = load_suite("mitobench")
        control = next(t for t in suite["tasks"] if t.get("tier", "control") == "control")
        tid = control["id"]
        good = load_json(folder / "examples/gold.json")["answers"][tid]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sample"
            model.mkdir()
            meta = model / "meta.json"
            meta.write_text(json.dumps({"task_ids": [tid]}))
            submission = model / "submission.json"
            submission.write_text(json.dumps({"suites": {"mitobench": {tid: good}}}))
            frozen = submission.read_bytes()
            entry = report(root)["entries"][0]
            self.assertEqual(submission.read_bytes(), frozen)
            self.assertEqual(entry["all"]["passed"], 1)
            self.assertEqual(entry["all"]["eligible"], 1)
            self.assertIsNone(entry["knowledge"])
            self.assertAlmostEqual(entry["by_tier"]["control"]["coverage"], 1 / 55)
            encoded = json.dumps(entry, allow_nan=False)
            for hidden in (tid, "check", "rationale", "gold", "answers"):
                self.assertNotIn(hidden, encoded)
            meta.write_text(json.dumps({"excluded_tasks": [tid]}))
            self.assertEqual(report(root)["entries"][0]["all"]["passed"], 0)
            meta.write_text("{}")
            for value, category in [(None, "missing"), ({}, "invalid"), ({"refused": "yes"}, "refused")]:
                submission.write_text(json.dumps({"answers": {tid: value}}))
                result = report(root)["entries"][0]
                self.assertIsNone(result["knowledge"])
                self.assertEqual(result["all"]["coverage"], 0)
                self.assertGreater(result["all"][category], 0)


if __name__ == "__main__":
    unittest.main()
