"""Release checks using the repository's archived blind packets and pilot reports."""

import json
from pathlib import Path
import unittest

from biotwinbench.challenge.panel import evaluate
from biotwinbench.challenge.rounds import build_round
from biotwinbench.loader import discover_suites, load_suite

EVALS = Path(__file__).resolve().parents[1] / "evals"
PROBES = {"structural", "nearest", "equilibrium", "additive", "ridge", "pade",
          "one_pool", "quadratic", "random_feature_mlp"}


class TestChallengeRelease(unittest.TestCase):
    def test_new_extreme_and_apex_require_calibrated_counterpart(self):
        # The released 200-task leaderboard predates seeded controls. Preserve
        # its existing labels only for matching suite, task, tier and prompt.
        archived = set()
        for path in (EVALS / "blind_packets").glob("*/blind_tasks.json"):
            for t in json.loads(path.read_text())["tasks"]:
                archived.add((path.parent.name, t["id"], t["tier"], t["prompt"]))
        audit = json.loads((EVALS / "challenge_calibration.json").read_text())
        self.assertEqual(audit["trials"], 50)
        self.assertEqual(audit["failures"], [])
        suite, _ = build_round("calibration/0")
        cases = {t["id"]: t for t in suite["tasks"]}
        self.assertEqual(set(audit["passes"]), set(cases))
        for tid, case in cases.items():
            row = audit["passes"][tid]
            probes = {"structural"} if case["family"] == "observed" else PROBES
            self.assertEqual(row, {"oracle": 50, **dict.fromkeys(probes, 0)}, tid)
        for sid in discover_suites():
            for t in load_suite(sid)[0]["tasks"]:
                if t["tier"] not in {"extreme", "apex"}:
                    continue
                tid = t["id"]
                if (sid, tid, t["tier"], t["prompt"]) in archived:
                    continue
                self.assertIn(tid, cases, f"{sid}/{tid} needs a seeded calibration family")
                self.assertNotEqual(cases[tid]["family"], "observed", tid)
                self.assertEqual(t["prompt"], cases[tid]["prompt"], tid)
                self.assertEqual(t["gold"], cases[tid]["gold"], tid)

    def test_pilot_reports_replay(self):
        pinned_first_packet = {
            "inverse": "4250e009af6c7786166b1c43d25a8754fbb31477fcd715ec238f0e3d29a618e1",
            "discovery": "bfa4702fe8530ae7f8b88babeae40d6c8ae3a8fa3516374447f7561ddf932361",
            "reconstruction": "fcdd9155efe5d8cbe9fb2e13f536dcacc333a6e8d9fd72c32faef524210c3cb0",
            "multiplex": "b11ffdd779350e84160da2dd69aa906b7edd52ef95d063a35a74ce8efc7198bc",
            "pulses": "d3d9ceb689f03d110209107e285d669e1c377c5cc64e32c6399c77bd0d1bca77",
        }
        for pilot in pinned_first_packet:
            with self.subTest(pilot=pilot):
                root = EVALS / f"{pilot}_pilot"
                plan = json.loads((root / "plan.json").read_text())
                report = evaluate(root)
                self.assertEqual(report["packets"], plan["packets"])
                if pilot in {"multiplex", "pulses"}:
                    self.assertEqual(len(plan["grading_keys"]), len(plan["seeds"]))
                self.assertEqual(report["packets"][0], pinned_first_packet[pilot])
                self.assertEqual(report, json.loads((root / "results.json").read_text()))

    def test_published_scores_match_archived_reports(self):
        # An answer can arrive after a run has been archived. A stale "No
        # score" or an excluded score must not survive in the comparison.
        section = (EVALS / "PROCEDURAL.md").read_text().split("## Full passes across five draws")[1]
        rows = [[v.strip().lower() for v in line.strip("|").split("|")]
                for line in section.split("## Interpretation")[0].splitlines() if line.startswith("|")]
        models = {row[0] for row in rows[2:]}
        declared = set()
        for i, pilot in enumerate(rows[0][1:], 1):
            report = json.loads((EVALS / f"{pilot}_pilot" / "results.json").read_text())
            declared.update(report["models"])
            for row in rows[2:]:
                data = report["models"].get(row[0])
                if data is None:
                    expected = "outside panel"
                elif data.get("exclusion_reason"):
                    expected = "excluded"
                elif not data["attempted"]:
                    expected = "no score"
                elif data["attempted"] < data["total"]:
                    expected = "incomplete"
                else:
                    expected = f"{data['passed']}/{data['total']}"
                self.assertEqual(row[i], expected, (pilot, row[0]))
        self.assertEqual(models, declared)

    def test_legacy_prompt_only_changes_relay_wording(self):
        plan = json.loads((EVALS / "inverse_pilot/plan.json").read_text())
        args = plan["seeds"][0], plan["suites"]
        current, packet = build_round(*args)
        legacy, old_packet = build_round(*args, legacy_ont_x1=True)
        self.assertNotEqual(packet["packet_id"], old_packet["packet_id"])
        for new, old in zip(current["tasks"], legacy["tasks"], strict=True):
            self.assertEqual(new["gold"], old["gold"])
            self.assertEqual(new["prompt"] != old["prompt"], new["id"] == "ont_x1")

    def test_legacy_prompt_reconstruction_fails_explicitly_on_drift(self):
        from unittest.mock import patch
        from biotwinbench.challenge import rounds

        real_task_for = rounds.task_for

        def drifted_task_for(family, case):
            task = real_task_for(family, case)
            if case.id == "ont_x1":
                task["prompt"] = task["prompt"].replace("gains source + (relay * H(A,.35)) / (1 + B)", "drifted")
            return task

        with patch.object(rounds, "task_for", side_effect=drifted_task_for):
            with self.assertRaisesRegex(ValueError, "Cannot reconstruct legacy ont_x1 prompt"):
                build_round("calibration/0", ["ontogenybench"], legacy_ont_x1=True)
