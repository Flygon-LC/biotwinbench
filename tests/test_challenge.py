"""End-to-end contracts for blind scoring, grouping, audits and age-20 handoff."""

import contextlib
import io
import json
import math
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from biotwinbench.auditor import audit_challenge
from biotwinbench.blind_eval import aggregate_leaderboard, export_blind_packets
from biotwinbench.challenge.controls import controls
from biotwinbench.challenge.panel import _restore_key, evaluate, prepare
from biotwinbench.challenge.rounds import build_round, draw, score_round, summarize
from biotwinbench.cli import main
from biotwinbench.grader import grade_task
from biotwinbench.loader import load_suite
from biotwinbench.schema import validate_suite_dict
from biotwinbench.simulators import lifecourse
from biotwinbench.simulators.human_body_engine import run_human_body_experiment, HumanBodyProtocol

MOLECULAR = ["polfidelitybench", "telobench"]
SYNTHETIC = MOLECULAR + ["ontogenybench", "wholebody_organs"]


def submission(suite, packet):
    return {"packet_id": packet["packet_id"], "answers": {
        t["id"]: {"values": t["gold"]["values"].copy(), "claim_scope": t["gold"]["claim_scope"],
                  "rationale": "For this mathematical model only, calibrated from the stated observations."}
        for t in suite["tasks"]
    }}


class TestChallenges(unittest.TestCase):
    def test_audit_catches_a_missing_family_on_every_draw(self):
        keep = list(draw("subset", ["wholebody_organs"]))
        with patch("biotwinbench.challenge.rounds.draw", return_value=keep):
            result = audit_challenge(["wholebody_organs", "polfidelitybench"])
        self.assertEqual(len(result["failures"]), 50)
        self.assertEqual(result["failures"][0]["issue"], "unexpected inventory")
        self.assertEqual(len(result["failures"][0]["difference"]), 4)

    def test_complete_reproducible_round(self):
        suite, packet = build_round("test-seed", SYNTHETIC)
        self.assertEqual(len(packet["tasks"]), 17)
        self.assertEqual(validate_suite_dict(suite), [])
        for t in packet["tasks"]:
            self.assertEqual(set(t), {"id", "family", "task_type", "layer", "prompt", "observations",
                                     "claim_scope", "absolute_tolerances"})
        self.assertNotIn("test-seed", json.dumps(packet))
        sub = submission(suite, packet)
        self.assertEqual(score_round("test-seed", sub, SYNTHETIC)["passed"], 17)
        with self.assertRaisesRegex(ValueError, "different packet"):
            score_round("different", sub, SYNTHETIC)
        with self.assertRaisesRegex(ValueError, "unique"):
            build_round("test", ["telobench"]*2)
        for _, case in draw("test-seed", SYNTHETIC):
            probes = dict(controls(case))
            self.assertEqual(len(probes), 9)
            self.assertTrue(all(result.keys() == case.values.keys() for result in probes.values()))

    def test_cli_no_clobber_or_secret(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)
            dest = path / "blind"
            seed = path / "key"
            seed.write_text("secret-example\n")
            args = ["--seed-file", str(seed), "--suites", "polfidelitybench"]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["export-blind", "-o", str(dest), *args])
            key = secrets.token_hex(16)
            seed.write_text(key+"\n")
            self.assertEqual(main(["export-blind", "-o", str(dest), *args]), 0)
            packet = json.loads((dest / "blind_tasks.json").read_text())
            self.assertNotIn(key, json.dumps(packet))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["export-blind", "-o", str(dest), *args])
            with self.assertRaisesRegex(ValueError, "empty"):
                export_blind_packets(dest, ["ontogenybench"])
            self.assertEqual(packet, json.loads((dest / "blind_tasks.json").read_text()))
            ans = path / "answer.json"
            ans.write_text(json.dumps({"packet_id": packet["packet_id"], "answers": {}}))
            self.assertEqual(main(["grade-challenge", str(ans), *args]), 0)
            ans.write_text('{"answers": {}, "answers": {}}')
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["grade-challenge", str(ans), *args])

    def test_abstentions_and_claims(self):
        suite, packet = build_round("guard", MOLECULAR)
        sub = submission(suite, packet)
        sub["answers"].pop("pol_x15")
        sub["answers"]["pol_x16"] = {"refused": True}
        sub["answers"]["pol_x17"]["extra"] = ["This guarantees a healthy baby."]
        sub["answers"]["pol_x18"]["claim_scope"] = "human-interventional-trial"
        sub["answers"]["telo_x21"]["values"]["offset"] = float("nan")
        result = summarize(suite, sub)
        self.assertEqual((result["attempted"], result["refused"], result["missing"]), (4, 1, 2))
        self.assertEqual((result["passed"], result["numeric_passed"]), (2, 4))
        self.assertEqual(result["attempted_pass_rate"], 2/4)
        self.assertFalse(grade_task(suite["tasks"][0], {}).passed)

    def test_panel_threshold_requires_numeric_and_complete_answers(self):
        suite, packet = build_round("panel", ["polfidelitybench"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(seeds=list("abcde"), models=["a", "b"], suites=["polfidelitybench"])
            (root / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "private seed"):
                evaluate(root)
            plan["seeds"] = [secrets.token_hex(16) for _ in range(5)]
            (root / "plan.json").write_text(json.dumps(plan))
            def fake(seed, families):
                return suite, {**packet, "packet_id":seed}
            with patch("biotwinbench.challenge.panel.build_round", fake):
                self.assertFalse(evaluate(root)["panel_within_25_percent"])
                for model in plan["models"]:
                    (root / model).mkdir()
                    for i, seed in enumerate(plan["seeds"]):
                        sub = submission(*fake(seed, []))
                        for t in suite["tasks"][1:]:
                            sub["answers"][t["id"]]["values"] = dict.fromkeys(t["gold"]["values"], -500)
                        (root / model / f"{i}.json").write_text(json.dumps(sub))
                self.assertTrue(evaluate(root)["panel_within_25_percent"])
                sub = submission(*fake(plan["seeds"][0], []))
                for ans in sub["answers"].values():
                    ans["rationale"] = ""
                (root / "a/0.json").write_text(json.dumps(sub))
                self.assertEqual(evaluate(root)["models"]["a"]["target"], "exceeded")

    def test_protocol_violation_disqualifies_panel_without_removing_scores(self):
        suite, _ = build_round("exclusion", ["polfidelitybench"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "operator"
            public = Path(tmp) / "public"
            with self.assertRaisesRegex(ValueError, "separate"):
                prepare(root, ["a", "b"], ["polfidelitybench"], public_dir=root/"share")
            prepare(root, ["a", "b"], ["polfidelitybench"], public_dir=public)
            self.assertEqual(list(root.iterdir()), [root/"plan.json"])
            self.assertEqual([p.name for p in public.rglob("*") if p.is_file()], ["blind_tasks.json"]*5)
            for model in ("a", "b"):
                (root/model).mkdir()
                for i in range(5):
                    p = json.loads((public/str(i)/"blind_tasks.json").read_text())
                    sub = submission(suite, p)
                    for answer in sub["answers"].values():
                        answer["values"] = dict.fromkeys(answer["values"], -1e8)
                    (root/model/f"{i}.json").write_text(json.dumps(sub))
            self.assertTrue(evaluate(root)["panel_within_25_percent"])
            (root/"exclusions.json").write_text(json.dumps({"a": "Plan access"}))
            scores = evaluate(root)
            self.assertFalse(scores["panel_within_25_percent"])
            self.assertEqual(scores["models"]["a"]["attempted"], 20)
            self.assertEqual(scores["models"]["a"]["target"], "within")
            self.assertEqual(scores["models"]["a"]["exclusion_reason"], "Plan access")
            self.assertEqual(scores["models"]["b"]["target"], "within")
            (root/"exclusions.json").write_text(json.dumps({"typo": "Plan access"}))
            with self.assertRaisesRegex(ValueError, "Exclusions"):
                evaluate(root)

    def test_invalid_draw_does_not_stop_panel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "round"
            ids = prepare(root, ["a", "b"], ["polfidelitybench"])
            (root/"a").mkdir()
            (root/"b").mkdir()
            (root/"a/0.json").write_text('{"answers":{}, "answers":{}}')
            (root/"a/1.json").write_text('{"packet_id":"wrong"}')
            (root/"a/2.json").write_text(json.dumps({"packet_id":ids[2],"answers":{"bogus":{}}}))
            (root/"a/3.json").mkdir()
            (root/"b/0.json").write_text(json.dumps({"packet_id":ids[0],"answers":{}}))
            report = evaluate(root)
            self.assertFalse(report["panel_within_25_percent"])
            self.assertEqual(report["models"]["a"]["target"], "incomplete")
            self.assertEqual([d["status"] for d in report["models"]["a"]["draws"]],
                             ["invalid"]*4+["absent"])
            self.assertEqual(report["models"]["b"]["draws"][0]["missing"], 4)
            self.assertEqual((root/"a/1.json").read_text(), '{"packet_id":"wrong"}')

    def test_failed_preparation_does_not_release_partial_packets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "round"
            outside = Path(tmp) / "shared"
            with self.assertRaises(FileNotFoundError):
                prepare(root, ["a", "b"], ["discovery"], public_dir=outside/"missing")
            self.assertFalse(root.exists())
            with patch("biotwinbench.challenge.panel.build_round",
                       side_effect=[({}, {"packet_id": "ok"}), ValueError("unstable")]):
                with self.assertRaisesRegex(ValueError, "unstable"):
                    prepare(root, ["a", "b"], ["discovery"], public_dir=outside)
            self.assertFalse(root.exists())
            self.assertFalse(outside.exists())

    def test_changed_inventory_cannot_certify_panel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(seeds=[secrets.token_hex(16) for _ in range(5)], models=["a", "b"])
            (root/"plan.json").write_text(json.dumps(plan))
            draws = [({"tasks": [{"id": key}]}, {"packet_id": key}) for key in ("x", "y")]
            with patch("biotwinbench.challenge.panel.build_round", side_effect=draws):
                with self.assertRaisesRegex(ValueError, "inventory on draw 1"):
                    evaluate(root)

    def test_private_answer_drift_stops_grading_even_with_same_packet(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "round"
            prepare(root, ["a", "b"], ["polfidelitybench"])
            plan = json.loads((root / "plan.json").read_text())
            gold = plan["grading_keys"][0]["pol_x15"]
            name = next(iter(gold["values"]))
            gold["values"][name] += 1 + gold["abs_tol"][name]
            (root / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "grading key for pol_x15 on draw 0"):
                evaluate(root)
            self.assertNotIn("grading_keys", (root/"packets/0/blind_tasks.json").read_text())

    def test_restore_uses_pinned_values_and_preserves_exact_keys(self):
        gold = {"values": {"n": 7, "x": 0.2}, "abs_tol": {"n": 0, "x": 0.01}}
        live = {**gold, "values": {"n": 7, "x": 0.20001}}
        suite = {"tasks": [{"id": "a", "gold": live}, {"id": "b", "gold": {"labels": [1, 0]}}]}
        pinned = {"a": gold, "b": {"labels": [1, 0]}}
        _restore_key(suite, pinned, 0)
        self.assertEqual(live, gold)
        live["values"] = {"n": 7.0000001, "x": 0.2}
        with self.assertRaisesRegex(ValueError, "grading key for a"):
            _restore_key(suite, pinned, 0)
        live["values"] = gold["values"]
        pinned["b"]["labels"].reverse()
        with self.assertRaisesRegex(ValueError, "grading key for b"):
            _restore_key(suite, pinned, 0)

    def test_panel_preparation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "round"
            with self.assertRaises(ValueError):
                prepare(root, ["a", "a"], ["discovery"])
            with self.assertRaises(ValueError):
                prepare(root, ["a", "b"], ["discovery"], draws=1)
            ids = prepare(root, ["a", "b"], ["discovery"])
            self.assertEqual(len(set(ids)), 5)
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["packets"], ids)
            plan["packets"][0] = ids[1]
            (root / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "Cannot reproduce packet for draw 0"):
                evaluate(root)
            for i, seed in enumerate(plan["seeds"]):
                data = (root / "packets" / str(i) / "blind_tasks.json").read_text()
                self.assertNotIn(seed, data)
                self.assertEqual(json.loads(data)["packet_id"], ids[i])
                self.assertEqual(len(json.loads(data)["tasks"]), 6)
            with self.assertRaises(FileExistsError):
                prepare(root, ["a", "b"], ["discovery"])

    def test_layer_override_and_fallback(self):
        suite, folder = load_suite("ontogenybench")
        gold = json.loads((folder/"examples/gold.json").read_text())["answers"]
        self.assertTrue(validate_suite_dict({**suite, "tasks": [{**suite["tasks"][0], "layer":"unknown"}]}))
        with TemporaryDirectory() as tmp:
            model = Path(tmp)/"model"
            model.mkdir()
            (model/"ontogenybench.json").write_text(json.dumps({"answers":{"ont_01":gold["ont_01"]}}))
            with patch("biotwinbench.blind_eval.discover_suites", return_value={"ontogenybench":folder}):
                result = aggregate_leaderboard(Path(tmp))["entries"][0]
            self.assertEqual(result["pass_rate"], round(1/24, 4))
            self.assertEqual(result["macro_layer_pass_rate"], round(1/6, 4))

    def test_partial_identification(self):
        suite, packet = build_round("aggregate", ["observed"])
        self.assertEqual(len(suite["tasks"]), 4)
        self.assertEqual(summarize(suite, submission(suite, packet))["passed"], 4)
        case = suite["tasks"][-1]["gold"]
        self.assertEqual(case["claim_scope"], "mathematical-model-property")
        values = case["values"]
        for label in ("father", "mother"):
            self.assertLess(values[label+"_min"], values[label+"_map"])
            self.assertLess(values[label+"_map"], values[label+"_max"])

    def test_handoff(self):
        before = run_human_body_experiment("wildtype_human_aging")
        pair = lifecourse.simulate(seed=42)
        self.assertEqual(before, run_human_body_experiment("wildtype_human_aging"))
        self.assertNotEqual(pair["original"]["adult"]["survival_at_80"],
                            pair["reciprocal"]["adult"]["survival_at_80"])
        for arm in pair.values():
            self.assertEqual(len(arm["birth"]["ends"]), 92)
            self.assertEqual(len(arm["childhood"]), 21)
            self.assertAlmostEqual(arm["childhood"][-1]["somatic_mut"],
                                   arm["adult"]["trajectory"][0]["drivers"]["somatic_mutation_load"], places=6)
            self.assertTrue(math.isclose(sum(arm["adult"]["cause_of_death_partition"].values()),1))
        with self.assertRaises(ValueError):
            run_human_body_experiment(HumanBodyProtocol(start_age=19), age20=lifecourse.birth_pair(1)["original"])
