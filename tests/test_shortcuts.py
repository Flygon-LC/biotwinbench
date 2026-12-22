"""Regression tests for matched public-only discovery controls."""

import json
import unittest
from random import Random

from biotwinbench.discovery import SUITES, catalog, shortcuts
from biotwinbench.discovery.rounds import make_case
from biotwinbench.discovery.scoring import METRICS


class ShortcutTests(unittest.TestCase):
    def test_all_suites_matched_and_valid(self):
        kwargs = dict(seeds=[711], indices=[0, 13, 29])
        report = shortcuts.run(**kwargs)
        self.assertEqual(report, shortcuts.run(**kwargs))
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report["policies"]), set(shortcuts.POLICIES))
        for policy, suites in report["policies"].items():
            self.assertEqual(set(suites), set(SUITES))
            for suite, result in suites.items():
                with self.subTest(policy=policy, suite=suite):
                    self.assertEqual(result["n"], 6)
                    self.assertEqual(result["valid"], 6)
                    self.assertEqual(result["coverage"], 1.0)
                    self.assertEqual(result["invalid"], {})
                    self.assertEqual(set(result["metrics"]), set(METRICS[suite]))
                    self.assertLessEqual(result["quality"]["p90"], result["quality"]["max"])
                    if policy != "shortcut":
                        self.assertEqual(result["passed"], 0)

    def test_structural_failures_never_count_as_valid_scores(self):
        rows = [
            {"status": "invalid", "quality": 0.0, "passed": False},
            {"status": "missing", "quality": 0.0, "passed": False},
        ]
        empty = shortcuts._summarize(rows)
        self.assertIsNone(empty["quality"])
        self.assertEqual(empty["invalid"], {"missing": 1, "invalid": 1})
        rows.append({"status": "ok", "quality": 0.8, "passed": True, "metrics": {"discovery": 0.7}})
        summary = shortcuts._summarize(rows)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["valid"], 1)
        self.assertEqual(summary["quality"]["mean"], 0.8)
        self.assertEqual(summary["metrics"]["discovery"]["p90"], 0.7)

    def test_static_policies_do_not_require_grader_or_mutate_input(self):
        for slot in catalog():
            name = slot["suite"]
            if name in shortcuts.LIVE or slot["index"] != 26:
                continue
            p = make_case(slot, "A", 20)["public"]
            frozen = json.dumps(p)
            for policy in shortcuts.POLICIES:
                answer = shortcuts.predict(name, p, policy, Random(1))
                self.assertEqual(answer, shortcuts.predict(name, p, policy, Random(1)))
                self.assertEqual(json.dumps(p), frozen)

    def test_live_policies_complete_a_real_session(self):
        for slot in catalog():
            name = slot["suite"]
            if name not in shortcuts.LIVE or slot["index"] != 17:
                continue
            case = make_case(slot, "B", 9392)
            for policy in shortcuts.POLICIES:
                session = shortcuts.Session(case["public"], case["private"])
                answer = shortcuts.predict(name, case["public"], policy, Random(21), session.step)
                self.assertTrue(session.done)
                if name == "marathon":
                    self.assertEqual(len(answer["actions"]), case["public"]["horizon"])
                    self.assertLessEqual(session.spent, case["public"]["budget"])
                else:
                    self.assertEqual(answer["probes"], [])

    def test_no_duplicate_draws_or_invalid_slots(self):
        for invalid in ([], [1, 1], [True]):
            with self.assertRaises(ValueError):
                shortcuts.run(seeds=invalid)
        for invalid in ([], [2, 2], [False], [-1], [30]):
            with self.assertRaises(ValueError):
                shortcuts.run(indices=invalid)

    def test_stress_matched_and_standard_fallbacks(self):
        kwargs = {"seeds": [753], "indices": [0, 12, 27]}
        ordinary = shortcuts.run(**kwargs)
        report = shortcuts.run(**kwargs, stress=True)
        self.assertFalse(report["standard"])
        self.assertTrue(report["stress"])
        self.assertNotIn("stress", ordinary)
        self.assertEqual(set(report["stress_shortcuts"]), shortcuts.STRESS)
        for policy, rows in report["policies"].items():
            self.assertEqual(set(rows), set(SUITES))
            for suite, result in rows.items():
                with self.subTest(suite=suite, policy=policy):
                    self.assertEqual(result["valid"], 6)
                    self.assertEqual(result["invalid"], {})
                    self.assertEqual(set(result["metrics"]), set(METRICS[suite]))
                    if suite not in shortcuts.STRESS:
                        self.assertEqual(result, ordinary["policies"][policy][suite])

    def test_stress_shortcuts_use_public_data_only(self):
        for slot in catalog():
            name = slot["suite"]
            if name not in shortcuts.STRESS or slot["index"] != 19:
                continue
            case = make_case(slot, "A", 177, stress=True)
            public = case["public"]
            frozen = json.dumps(public)
            # A prior-only forecast cannot rely on model likelihoods from calibration rows.
            if name in ("population", "wholehuman"):
                stripped = public.copy()
                del stripped["sites" if name == "wholehuman" else "calibration"]
                self.assertEqual(
                    shortcuts.predict(name, stripped, "shortcut", Random(2), stress=True),
                    shortcuts.predict(name, public, "shortcut", Random(2), stress=True),
                )
            for policy in shortcuts.POLICIES:
                session = None
                if name in shortcuts.LIVE:
                    # Passive control never queries the simulator, even with no private observations.
                    session = shortcuts.engine_for(name, True).Session(public, {})
                answer = shortcuts.predict(
                    name, public, policy, Random(45), session.step if session else None, stress=True
                )
                self.assertEqual(frozen, json.dumps(public))
                self.assertEqual(
                    shortcuts.assess(case, {"answer": answer, "confidence": 0.5})["status"], "ok"
                )
                if session:
                    self.assertTrue(session.done)
                    self.assertEqual(answer["probes"], [])
