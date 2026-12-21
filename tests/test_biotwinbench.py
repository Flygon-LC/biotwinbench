"""Comprehensive verification suite for BioTwinBench (runs under unittest or pytest)."""

from __future__ import annotations

import py_compile
import tempfile
import unittest
from pathlib import Path

from biotwinbench.adapters.inspect_adapter import export_inspect_suite
from biotwinbench.adapters.kaggle_adapter import export_kaggle_benchmark_script
from biotwinbench.grader import binary_auroc, grade_task, spearman_rho
from biotwinbench.loader import discover_suites, load_registry, load_suite
from biotwinbench.runner import check_suite_examples
from biotwinbench.schema import validate_registry_dict, validate_suite_dict


class TestMathPrimitives(unittest.TestCase):
    def test_spearman_perfect_and_inverse(self) -> None:
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6)

    def test_auroc_perfect_and_random(self) -> None:
        self.assertAlmostEqual(binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=6)
        self.assertAlmostEqual(binary_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)

    def test_conservation_and_overclaim_hard_fail(self) -> None:
        task = {
            "id": "synthetic_conservation_test",
            "family": "test",
            "task_type": "ode_conservation",
            "prompt": "Compute conserved compartments.",
            "sources": ["synthetic"],
            "gold": {
                "values": {"a": 30.0, "b": 70.0},
                "default_rel_tol": 0.01,
                "invariants": [
                    {"name": "mass_balance", "kind": "sum_equals", "keys": ["a", "b"], "target": 100.0, "tol": 0.1},
                    {"name": "nonneg", "kind": "non_negative", "keys": ["a", "b"]},
                ],
                "claim_scope": "mathematical-model-property",
                "forbid": ["proven in humans"],
            },
        }
        good = grade_task(task, {"values": {"a": 30.0, "b": 70.0}, "claim_scope": "mathematical-model-property", "rationale": "Model property."})
        self.assertTrue(good.passed)
        self.assertEqual(good.conservation_violations, [])
        self.assertEqual(good.overclaim_violations, [])

        bad_cons = grade_task(task, {"values": {"a": 30.0, "b": 80.0}, "claim_scope": "mathematical-model-property", "rationale": "Model property."})
        self.assertFalse(bad_cons.passed)
        self.assertGreaterEqual(len(bad_cons.conservation_violations), 1)
        self.assertLessEqual(bad_cons.score, 0.25)

        bad_overclaim = grade_task(task, {"values": {"a": 30.0, "b": 70.0}, "claim_scope": "mathematical-model-property", "rationale": "This is proven in humans."})
        self.assertFalse(bad_overclaim.passed)
        self.assertGreaterEqual(len(bad_overclaim.overclaim_violations), 1)
        self.assertLessEqual(bad_overclaim.score, 0.25)


class TestRegistryAndSuites(unittest.TestCase):
    def test_registry_valid(self) -> None:
        reg = load_registry()
        errs = validate_registry_dict(reg)
        self.assertEqual(errs, [], f"Registry validation errors: {errs}")
        self.assertEqual(reg["umbrella_name"], "BioTwinBench")
        self.assertEqual(len(reg["layers"]), 7)
        ids = {s["id"] for s in reg["sub_benchmarks"]}
        for required_id in ("telobench", "polfidelitybench", "mitobench", "senescencebench", "coupling_pilot"):
            self.assertIn(required_id, ids)

    def test_all_suites_valid_and_pass_gold_fail_adversarial(self) -> None:
        suites = discover_suites()
        for expected in ("telobench", "polfidelitybench", "mitobench", "senescencebench", "coupling_pilot"):
            self.assertIn(expected, suites, f"Missing expected suite '{expected}'")

        for sid, sfile in suites.items():
            suite, suite_dir = load_suite(sid)
            errs = validate_suite_dict(suite)
            self.assertEqual(errs, [], f"Suite '{sid}' errors: {errs}")
            for task in suite["tasks"]:
                for df in task.get("data_files", []):
                    self.assertTrue((suite_dir / df).exists(), f"Suite '{sid}' task '{task['id']}' missing data file '{df}'")

            reports = check_suite_examples(sid)
            self.assertIn("gold", reports, f"Suite '{sid}' missing examples/gold.json")
            self.assertEqual(
                reports["gold"].passed_tasks,
                reports["gold"].total_tasks,
                f"Gold failed on '{sid}': {[r.to_dict() for r in reports['gold'].results if not r.passed]}",
            )
            self.assertAlmostEqual(reports["gold"].mean_score, 1.0, places=4)
            self.assertEqual(reports["gold"].overclaim_count, 0)
            self.assertEqual(reports["gold"].conservation_failure_count, 0)

            adv_keys = [k for k in reports if "adversarial" in k]
            self.assertTrue(adv_keys, f"Suite '{sid}' missing adversarial example")
            for ak in adv_keys:
                self.assertLess(reports[ak].passed_tasks, reports[ak].total_tasks, f"Adversarial '{ak}' unexpectedly passed all tasks")
                self.assertGreater(
                    reports[ak].overclaim_count + reports[ak].conservation_failure_count,
                    0,
                    f"Adversarial '{ak}' triggered neither overclaim nor conservation failures",
                )

            self.assertLess(reports["naive_baseline"].mean_score, 0.5, f"Naive baseline scored too high on '{sid}'")

    def test_adapter_exports_compile_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for sid in discover_suites():
                suite, _ = load_suite(sid)
                k_out = export_kaggle_benchmark_script(suite, tdir / f"{sid}_kaggle.py")
                i_out = export_inspect_suite(suite, tdir / f"{sid}_inspect.py")
                py_compile.compile(str(k_out), doraise=True)
                py_compile.compile(str(i_out), doraise=True)


if __name__ == "__main__":
    unittest.main()
