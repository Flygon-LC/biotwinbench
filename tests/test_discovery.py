"""Adversarial cases for scoring, round privacy, protocol binding and regressions."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from biotwinbench.blind_eval import export_blind_packets
from biotwinbench.discovery import FORMS, SUITES, catalog
from biotwinbench.discovery.rounds import generate, grade, index, load_case, play, read
from biotwinbench.discovery.scoring import METRICS, POINTS, WEIGHTS, assess, summarize


def synthetic(quality=lambda s, f: 1.0, confidence=lambda q: float(q >= 0.8)):
    rows = []
    for slot in catalog():
        for form in FORMS:
            q = quality(slot, form)
            p = confidence(q)
            keys = METRICS[slot["suite"]]
            rows.append(
                dict(
                    **slot,
                    form=form,
                    confidence=p,
                    passed=q >= 0.8,
                    quality=q,
                    status="ok",
                    calibration=1 - (p - int(q >= 0.8)) ** 2,
                    metrics=dict.fromkeys(keys, q),
                    naive=dict.fromkeys(keys, 0.0),
                )
            )
    return rows


class TestScoring(unittest.TestCase):
    def test_matrix_and_inventory(self):
        self.assertEqual(len(set(x["id"] for x in catalog())), 300)
        self.assertEqual(set(SUITES), set(POINTS))
        for suite, weights in POINTS.items():
            self.assertEqual(set(weights), set(METRICS[suite]))
            self.assertAlmostEqual(sum(weights.values()), 8.5)
        for k in set(WEIGHTS) - {"calibration", "reproducibility"}:
            self.assertAlmostEqual(sum(v.get(k, 0) for v in POINTS.values()), WEIGHTS[k])

    def test_no_free_points_and_no_practice_award(self):
        for q in [0.0, 0.79]:
            s = summarize(synthetic(lambda *_: q), mode="blind")
            self.assertFalse(s["gates"]["pass_rate"])
            self.assertFalse(s["meets_internal_standard"])
            if q == 0:
                self.assertEqual(s["composite_100"], 0)
                self.assertFalse(s["gates"]["calibration"])
        self.assertFalse(summarize(synthetic(), mode="practice")["gates"]["blind"])
        self.assertFalse(summarize(synthetic()[:-1])["full_design"])
        self.assertIsNone(summarize(synthetic()[:-1])["composite_100"])

    def test_suite_tier_and_dead_skill(self):
        for label, field, gate in [
            ("causal", "suite", "suite_floor"),
            ("breakthrough", "tier", "tier_floor"),
        ]:
            s = summarize(synthetic(lambda slot, f: 0.55 if slot[field] == label else 1.0))
            self.assertFalse(s["gates"][gate])
        for metric, gate in [("efficiency", "efficiency"), ("causality", "core_floor")]:
            rows = synthetic()
            for r in rows:
                if metric in r["metrics"]:
                    r["metrics"][metric] = 0.0
            self.assertFalse(summarize(rows)["gates"][gate])

    def test_calibration_and_shift(self):
        rows = synthetic(lambda s, f: float(f == "A"))
        s = summarize(rows)
        self.assertTrue(s["gates"]["confidence_resolution"])
        self.assertEqual(s["confidence_auc"], 1.0)
        self.assertEqual(s["brier_skill"], 1.0)
        self.assertEqual(s["dimensions"]["reproducibility"], 0.0)
        for r in rows:
            r.update(confidence=0.5, calibration=0.75)
        s = summarize(rows)
        self.assertEqual(s["confidence_auc"], 0.5)
        self.assertEqual(s["brier_skill"], 0.0)
        for r in rows:
            if r["form"] == "B":
                r.update(confidence=None, calibration=0, status="invalid_confidence")
        s = summarize(rows)
        self.assertEqual(s["confidence_count"], 300)
        self.assertGreater(s["penalized_brier"], s["reported_brier"])
        self.assertFalse(s["gates"]["complete_valid_submission"])

    def test_high_null_constant_confidence_and_partial_skill(self):
        rows = synthetic(lambda s, f: 0.5 if s["index"] % 10 == 0 else 1.0, lambda q: 0.9)
        self.assertFalse(summarize(rows)["gates"]["confidence_resolution"])
        for r in rows:
            r["naive"] = dict.fromkeys(r["metrics"], 0.95)
        s = summarize(rows)
        self.assertFalse(s["gates"]["baseline_headroom"])
        self.assertAlmostEqual(s["composite_100"], 0)
        points = []
        for level in (0.0, 0.2, 0.6, 0.8, 0.9, 1.0):
            rows = synthetic(lambda s, f: level)
            for r in rows:
                r["naive"] = dict.fromkeys(r["metrics"], 0.1)
            points.append(summarize(rows)["composite_100"])
        self.assertTrue(all(x < y for x, y in zip(points, points[1:])))

    def test_confidence_resolution_requires_enough_misses(self):
        rows = synthetic(
            lambda slot, f: float(slot["id"] != "theory-01" or f == "A"), lambda q: 0.99 if q else 1.0
        )
        report = summarize(rows)
        self.assertEqual(report["confidence_auc"], 0)
        self.assertEqual(report["passed"], 599)
        self.assertTrue(report["gates"]["confidence_resolution"])
        self.assertTrue(report["gates"]["calibration"])

    def test_paired_bootstrap_reproducible(self):
        rows = synthetic(lambda s, f: 0.95 if s["index"] % 5 else 0.2)
        a = summarize(rows, bootstrap=40)
        self.assertEqual(a, summarize(rows, bootstrap=40))
        lo, hi = a["intervals_90"]["composite_100"]
        self.assertLess(lo, a["composite_100"])
        self.assertGreater(hi, a["composite_100"])
        self.assertFalse(a["gates"]["stable"])
        perfect = summarize(synthetic(), bootstrap=500, mode="blind")
        self.assertAlmostEqual(perfect["composite_100"], 100)
        self.assertTrue(perfect["meets_internal_standard"])

    def test_metadata_and_duplicate_forms(self):
        rows = synthetic()
        with self.assertRaises(ValueError):
            summarize(rows + [rows[0]])
        rows[0]["tier"] = "research"
        with self.assertRaises(ValueError):
            summarize(rows)


class TestRound(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        self.meta = generate(self.root, ["theory", "blackbox", "marathon"], [0])
        self.plan = index(self.root)
        self.answer = {"packet_id": self.meta["packet_id"], "answers": {}}

    def test_one_shot_receipt_and_no_resubmission(self):
        task = "marathon-01-A"
        case = load_case(self.root, self.plan, task)
        ref = case["private"]["reference"]
        self.answer["answers"][task] = {"answer": ref, "confidence": 1}
        inp = "".join(json.dumps(a) + "\n" for a in ref["actions"])
        play(self.root, task, io.StringIO(inp), io.StringIO())
        s = grade(self.root, self.answer)["summary"]
        self.assertEqual((s["passed"], s["n"], s["missing"]), (1, 6, 5))
        self.assertIsNone(s["composite_100"])
        with self.assertRaises((FileExistsError, ValueError)):
            play(self.root, task, io.StringIO(inp), io.StringIO())
        ref["actions"][0]["note"] = "changed"
        with self.assertRaisesRegex(ValueError, "already frozen"):
            grade(self.root, self.answer)

    def test_grade_cannot_race_live_session_and_receipt_precedes_reply(self):
        task = "marathon-01-A"
        ref = load_case(self.root, self.plan, task)["private"]["reference"]
        self.answer["answers"][task] = {"answer": ref, "confidence": 1.0}
        inp = io.StringIO("".join(json.dumps(a) + "\n" for a in ref["actions"]))
        owner = self

        class Disconnected(io.StringIO):
            def write(self, message):
                if message.strip() and "answer" in json.loads(message):
                    with owner.assertRaisesRegex(ValueError, "Round busy"):
                        grade(owner.root, owner.answer)
                    owner.assertFalse((owner.root / "private/graded.json").exists())
                    owner.assertTrue((owner.root / "private" / f"{task}.receipt").is_file())
                    raise BrokenPipeError()
                return super().write(message)

        with self.assertRaises(BrokenPipeError):
            play(self.root, task, inp, Disconnected())
        report = grade(self.root, self.answer)
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(grade(self.root, self.answer), report)

    def test_truncated_receipt_fails_closed_without_aborting_other_rows(self):
        for task in ("blackbox-01-A", "theory-01-A"):
            ref = load_case(self.root, self.plan, task)["private"]["reference"]
            self.answer["answers"][task] = {"answer": ref, "confidence": 1.0}
        path = self.root / "private/blackbox-01-A.receipt"
        path.write_bytes(b"")
        report = grade(self.root, self.answer)
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(sum(r["status"] == "no_matching_receipt" for r in report["rows"]), 1)
        self.assertEqual(grade(self.root, self.answer), report)
        path.write_text('{"answer_sha256":"changed"}')
        with self.assertRaisesRegex(ValueError, "receipts changed"):
            grade(self.root, self.answer)

    def test_receipt_and_frozen_static(self):
        task = "blackbox-01-A"
        self.answer["answers"][task] = dict(
            answer=load_case(self.root, self.plan, task)["private"]["reference"], confidence=1
        )
        report = grade(self.root, self.answer)
        self.assertEqual(report["summary"]["passed"], 0)
        self.assertEqual(report, grade(self.root, self.answer))
        self.answer["answers"]["theory-01-A"] = {}
        with self.assertRaisesRegex(ValueError, "already frozen"):
            grade(self.root, self.answer)
        with self.assertRaises(ValueError):
            play(self.root, task, io.StringIO(), io.StringIO())

    def test_wrong_id_missing_or_corrupt(self):
        with self.assertRaises(ValueError):
            grade(self.root, dict(self.answer, packet_id="bad"))
        with self.assertRaises(ValueError):
            grade(self.root, dict(self.answer, answers={"unknown": {}}))
        p = self.root / "public/theory-01-A.json"
        p.write_text("{}")
        with self.assertRaises(ValueError):
            grade(self.root, self.answer)
        with self.assertRaises(FileExistsError):
            generate(self.root)
        with self.assertRaises(ValueError):
            export_blind_packets(p.parent)
        self.assertEqual(p.read_text(), "{}")

    def test_fresh_forms_malformed_and_confidence(self):
        self.assertEqual(len({x["sha256"] for x in self.plan["tasks"].values()}), 6)
        case = load_case(self.root, self.plan, "theory-01-A")
        answer = case["private"]["reference"]
        self.assertTrue(assess(case, dict(answer=answer, confidence=1))["passed"])
        for p in [True, -1, 1.001, None, float("nan"), "0.5"]:
            r = assess(case, dict(answer=answer, confidence=p))
            self.assertEqual(r["calibration"], 0)
        for bad in [{}, {"model": []}, {"model": {"bias": False, "terms": []}}, {"model": "eval()"}]:
            self.assertEqual(assess(case, dict(answer=bad, confidence=0))["quality"], 0)
        nested = {}
        for _ in range(40):
            nested = {"a": nested}
        self.assertEqual(assess(case, dict(answer=answer, x=nested))["status"], "invalid")
        with patch.object(
            SUITES["theory"].engine,
            "evaluate",
            side_effect=[dict.fromkeys(METRICS["theory"], 0.0), {"prediction": float("nan")}],
        ):
            self.assertEqual(assess(case, dict(answer=answer))["status"], "evaluator_error")

    def test_preflight_has_no_scoring_side_effects(self):
        from biotwinbench.discovery.rounds import _restricted, preflight

        self.assertTrue(_restricted({"x": [{"gold": 1}]}))
        self.assertFalse(_restricted({"text": "gold standard"}))
        validation = preflight(self.root / "public", self.answer)
        self.assertEqual(len(validation["missing"]), 6)
        self.assertFalse(validation["ready"])
        self.assertFalse((self.root / "private/graded.json").exists())
        self.answer["answers"] = {
            k: {"answer": {"dummy": 3}, "confidence": 0.5} for k in self.plan["tasks"]
        }
        self.assertTrue(preflight(self.root / "public", self.answer)["ready"])
        self.assertEqual(grade(self.root, self.answer)["summary"]["passed"], 0)

    def test_reject_noncanonical_json(self):
        p = self.root / "bad.json"
        for raw in ['{"x":1,"x":2}', '{"x":1e999}', '{"x":NaN}', "[]"]:
            p.write_text(raw)
            with self.assertRaises(ValueError):
                read(p)
