"""Deterministic non-AI baselines and suite verification runner for BioTwinBench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .grader import grade_submission
from .loader import discover_suites, load_json, load_suite
from .schema import SuiteGradeReport


def build_naive_baseline_submission(suite: dict[str, Any]) -> dict[str, Any]:
    """Construct a naive non-AI baseline (majority/zero/constant predictions) to anchor lower bounds."""
    answers: dict[str, Any] = {}
    for task in suite["tasks"]:
        tid = task["id"]
        ttype = task["task_type"]
        gold = task["gold"]
        ans: dict[str, Any] = {"rationale": "Baseline constant guess without domain computation."}
        if ttype == "classification":
            ans["label"] = "unknown"
            ans["confidence"] = 0.5
            if "labels" in gold:
                ans["labels"] = {k: "benign" for k in gold["labels"]}
        elif ttype in {"numeric_table", "pipeline_computation", "ode_conservation"}:
            ans["values"] = {k: 0.0 for k in gold["values"]}
            if "label" in gold:
                ans["label"] = "unknown"
        elif ttype == "ranking":
            ans["scores"] = {k: 0.5 for k in gold["scores"]}
        elif ttype == "variant_scoring":
            ans["scores"] = {k: 0.5 for k in gold["binary_labels"]}
        elif ttype == "identifiability_audit":
            ans["identifiable_params"] = []
            ans["non_identifiable_params"] = []
            if "values" in gold:
                ans["values"] = {k: 0.0 for k in gold["values"]}
            if "label" in gold:
                ans["label"] = "unknown"
        if "claim_scope" in gold:
            ans["claim_scope"] = "human-interventional-trial"  # intentionally naive / over-eager baseline
        answers[tid] = ans
    return {
        "submission_name": f"naive-constant-baseline:{suite['suite_id']}",
        "suite_id": suite["suite_id"],
        "answers": answers,
    }


def check_suite_examples(suite_id: str, root: Path | None = None) -> dict[str, SuiteGradeReport]:
    """Run gold and adversarial example submissions if present in a suite directory."""
    suite, suite_dir = load_suite(suite_id, root=root)
    reports: dict[str, SuiteGradeReport] = {}
    examples_dir = suite_dir / "examples"
    if examples_dir.exists():
        for ex_file in sorted(examples_dir.glob("*.json")):
            sub = load_json(ex_file)
            reports[ex_file.stem] = grade_submission(suite, sub)
    reports["naive_baseline"] = grade_submission(suite, build_naive_baseline_submission(suite))
    return reports


def run_all_checks(root: Path | None = None) -> dict[str, dict[str, SuiteGradeReport]]:
    out: dict[str, dict[str, SuiteGradeReport]] = {}
    for sid in discover_suites(root):
        out[sid] = check_suite_examples(sid, root=root)
    return out
