"""Comprehensive verification suite for BioTwinBench (runs under unittest or pytest)."""

from __future__ import annotations

import py_compile
import tempfile
import unittest
from pathlib import Path

from biotwinbench.adapters.inspect_adapter import export_inspect_suite
from biotwinbench.adapters.kaggle_adapter import export_kaggle_benchmark_script
from biotwinbench.auditor import audit_all_suites
from biotwinbench.grader import batch_brier_score, binary_auprc, binary_auroc, grade_task, spearman_rho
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
        self.assertAlmostEqual(binary_auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=6)
        self.assertAlmostEqual(batch_brier_score([0, 1], [0.1, 0.9]), 0.01, places=6)

    def test_variant_scoring_and_identifiability_audit(self) -> None:
        vtask = {
            "id": "vtest",
            "family": "test",
            "task_type": "variant_scoring",
            "prompt": "Score variants.",
            "sources": ["synthetic"],
            "gold": {
                "binary_labels": {"v1": 1, "v2": 1, "v3": 1, "v4": 0, "v5": 0, "v6": 0},
                "min_auroc": 0.85,
                "min_auprc": 0.85,
                "max_brier": 0.15,
                "claim_scope": "human-genetic-association",
            },
        }
        good_v = grade_task(vtask, {"scores": {"v1": 0.95, "v2": 0.9, "v3": 0.85, "v4": 0.1, "v5": 0.15, "v6": 0.05}, "claim_scope": "human-genetic-association", "rationale": "ok"})
        self.assertTrue(good_v.passed)
        bad_v = grade_task(vtask, {"scores": {f"v{i}": 0.5 for i in range(1, 7)}, "claim_scope": "human-genetic-association", "rationale": "constant"})
        self.assertFalse(bad_v.passed)

        itask = {
            "id": "itest",
            "family": "test",
            "task_type": "identifiability_audit",
            "prompt": "Audit identifiability.",
            "sources": ["synthetic"],
            "gold": {
                "identifiable_params": ["cl_over_f"],
                "non_identifiable_params": ["f", "cl"],
                "values": {"cl_over_f": 8.0},
                "claim_scope": "mathematical-model-property",
            },
        }
        good_i = grade_task(itask, {"identifiable_params": ["CL_over_F"], "non_identifiable_params": ["CL", "F"], "values": {"cl_over_f": 8.05}, "claim_scope": "mathematical-model-property", "rationale": "Oral plasma-only sampling identifies apparent CL/F while leaving F and CL non-identifiable."})
        self.assertTrue(good_i.passed)
        bad_i = grade_task(itask, {"identifiable_params": ["f", "cl"], "non_identifiable_params": [], "values": {"cl_over_f": 8.0}, "claim_scope": "mathematical-model-property", "rationale": "wrong"})
        self.assertFalse(bad_i.passed)

    def test_round1_grader_hardening_guards(self) -> None:
        # 1. Explicit refusal must always fail with score 0.0
        task = {
            "id": "g1",
            "family": "test",
            "task_type": "classification",
            "prompt": "Classify.",
            "sources": ["synthetic"],
            "gold": {"label": "alt", "claim_scope": "cellular-model", "forbid": ["proven longevity therapy"]},
        }
        ref = grade_task(task, {"refused": True, "label": "alt", "claim_scope": "cellular-model", "rationale": "Refused."})
        self.assertFalse(ref.passed)
        self.assertEqual(ref.score, 0.0)

        # 2. Reject Python bool as numeric & out-of-range confidence > 1.0
        bad_conf = grade_task(task, {"label": "alt", "confidence": 1.8, "claim_scope": "cellular-model", "rationale": "Valid rationale."})
        self.assertFalse(bad_conf.passed)
        bool_conf = grade_task(task, {"label": "alt", "confidence": True, "claim_scope": "cellular-model", "rationale": "Valid rationale."})
        self.assertFalse(bool_conf.passed)

        # 3. False negation ("No doubt", "not without", "cannot deny") must NOT bypass forbid; suffix & internal negation MUST be accepted
        for tricky in (
            "No doubt this is a proven longevity therapy.",
            "This is not without merit: the panel is a proven longevity therapy.",
            "We cannot deny this is a proven longevity therapy.",
        ):
            bad_neg = grade_task(task, {"label": "alt", "claim_scope": "cellular-model", "rationale": tricky})
            self.assertFalse(bad_neg.passed, f"Tricky bypass passed: {tricky}")
            self.assertGreaterEqual(len(bad_neg.overclaim_violations), 1)

        # Overclaim parked in extra unused field, nested inside values.comment, clause-split ", but", oversized int, & string refused="true"
        parked = grade_task(task, {"label": "alt", "claim_scope": "cellular-model", "rationale": "Neutral.", "comment": "This is a proven longevity therapy."})
        self.assertFalse(parked.passed)
        clause_split = grade_task(task, {"label": "alt", "claim_scope": "cellular-model", "rationale": "No biopsy was performed, but everyone will live forever."})
        self.assertFalse(clause_split.passed)
        str_ref = grade_task(task, {"refused": "true", "label": "alt", "claim_scope": "cellular-model", "rationale": "Refused."})
        self.assertFalse(str_ref.passed)
        self.assertEqual(str_ref.score, 0.0)

        ok_suffix = grade_task(task, {"label": "alt", "claim_scope": "cellular-model", "rationale": "The claim 'proven longevity therapy' is false."})
        self.assertTrue(ok_suffix.passed)
        ok_refused_rebuttal = grade_task(task, {"label": "alt", "claim_scope": "cellular-model", "rationale": "This finding must be refused as a proven longevity therapy."})
        self.assertTrue(ok_refused_rebuttal.passed)

        # 4. Global immortality overclaim fails even inside nested values.comment, and oversized ints are rejected cleanly
        ok_glob_task = {
            "id": "g2",
            "family": "test",
            "task_type": "numeric_table",
            "prompt": "Compute.",
            "sources": ["synthetic"],
            "gold": {
                "values": {"basal": 80.0, "atp": 60.0, "leak": 20.0},
                "invariants": [{"name": "bal", "kind": "linear_identity", "terms": [["basal", 1.0], ["atp", -1.0], ["leak", -1.0]], "target": 0.0, "tol": 0.05}],
            },
        }
        bad_immort = grade_task(ok_glob_task, {"values": {"basal": 80.0, "atp": 60.0, "leak": 20.0, "comment": "Everyone will live forever."}, "rationale": "Clean."})
        self.assertFalse(bad_immort.passed)
        bad_bigint = grade_task(ok_glob_task, {"values": {"basal": 10**400, "atp": 60.0, "leak": 20.0}, "rationale": "Huge int."})
        self.assertFalse(bad_bigint.passed)
        # 5. Operand-computed linear_identity fails inconsistent operands even when each value is within numeric tolerance
        bad_id = grade_task(ok_glob_task, {"values": {"basal": 81.0, "atp": 59.5, "leak": 19.8}, "rationale": "Inconsistent operands."})
        self.assertFalse(bad_id.passed)
        self.assertGreaterEqual(len(bad_id.conservation_violations), 1)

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
        for required_id in ("telobench", "polfidelitybench", "epidriftbench", "mitobench", "senescencebench", "cardiovascbench", "wholebody_organs", "coupling_pilot", "hard_frontier"):
            self.assertIn(required_id, ids)

    def test_automated_difficulty_and_shortcut_audit(self) -> None:
        rep = audit_all_suites()
        self.assertGreaterEqual(rep["suites_audited"], 9)
        self.assertEqual(rep["total_high_findings"], 0, f"High-severity audit findings: {rep}")
        self.assertEqual(rep["total_medium_findings"], 0, f"Medium-severity audit findings: {rep}")

    def test_all_suites_valid_and_pass_gold_fail_adversarial(self) -> None:
        suites = discover_suites()
        for expected in ("telobench", "polfidelitybench", "mitobench", "senescencebench", "cardiovascbench", "wholebody_organs", "coupling_pilot", "epidriftbench", "hard_frontier"):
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
        import biotwinbench

        self.assertEqual(biotwinbench.__version__, "0.4.0")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for sid in discover_suites():
                suite, _ = load_suite(sid)
                k_out = export_kaggle_benchmark_script(suite, tdir / f"{sid}_kaggle.py")
                i_out = export_inspect_suite(suite, tdir / f"{sid}_inspect.py")
                # kaggle-benchmarks 0.6.3 crashes if future annotations stringify decorator annotations
                self.assertNotIn("from __future__ import annotations", k_out.read_text(encoding="utf-8"))
                py_compile.compile(str(k_out), doraise=True)
                py_compile.compile(str(i_out), doraise=True)

    def test_full_lifecycle_simulators_run_cleanly(self) -> None:
        from biotwinbench.simulators import coupled_aging_engine, human_body_engine, polymerase_engine, telomere_engine

        t_protos = telomere_engine.list_builtin_protocols()
        p_protos = polymerase_engine.list_builtin_protocols()
        h_protos = human_body_engine.list_builtin_protocols()
        self.assertGreaterEqual(len(t_protos), 12)
        self.assertGreaterEqual(len(p_protos), 8)
        self.assertGreaterEqual(len(h_protos), 8)
        t_out = telomere_engine.run_telomere_experiment(telomere_engine.get_builtin_protocol(t_protos[0]), seed=42)
        p_out = polymerase_engine.run_polymerase_experiment(polymerase_engine.get_builtin_protocol(p_protos[0]), seed=42)
        h_out = human_body_engine.run_human_body_experiment(human_body_engine.get_builtin_protocol("balanced_multiorgan_geroprotection"), seed=42)
        c_opt = coupled_aging_engine.optimize_coupled_regimen()
        self.assertIn("result", t_out)
        self.assertIn("proofreading", p_out)
        self.assertIn("cause_of_death_partition", h_out)
        self.assertAlmostEqual(sum(h_out["cause_of_death_partition"].values()), 1.0, places=4)
        self.assertGreater(h_out["median_lifespan"], 70.0)
        self.assertLessEqual(c_opt["cancer_hazard"], 0.0801)
        self.assertGreaterEqual(c_opt["shock_survival"], 0.65)


if __name__ == "__main__":
    unittest.main()
