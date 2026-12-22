"""Read-only diagnostics from frozen static runs. Never export answer keys or grader messages."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..grader import _is_finite_number, grade_task
from ..loader import load_json, load_suite

# BioTwinBench 0.12.2. Do not change this denominator when other suites are added.
_STATIC = {
    "cardiovascbench": 8,
    "clinical_longitudinal": 8,
    "coupling_pilot": 9,
    "ddrbench": 6,
    "ecmbench": 6,
    "epidriftbench": 8,
    "hard_frontier": 14,
    "lab_discovery": 6,
    "lysosome_er_bench": 6,
    "mitobench": 10,
    "polfidelitybench": 35,
    "proteostasisbench": 6,
    "senescencebench": 11,
    "stemnichebench": 6,
    "telobench": 35,
    "trajectorybench": 6,
    "vision_bio": 8,
    "wholebody_organs": 12,
}
_REASONS = ("content", "scope", "conservation", "overclaim", "format")
_FORMAT = {
    "presence",
    "confidence_range",
    "identifiability_sets",
    "identifiable_values",
    "multi_label",
    "numeric_values",
    "ranking_coverage",
    "ranking_scores",
    "ranking_score_bounds",
    "variant_coverage",
    "variant_scores",
    "rationale_substance",
}


def _reason(name, answer):
    if name in _FORMAT:
        return "format"
    if name.startswith("num:"):
        values = answer.get("values")
        if not isinstance(values, dict) or not _is_finite_number(values.get(name[4:])):
            return "format"
    if name in {"classification_label", "summary_label"} and not isinstance(answer.get("label"), str):
        return "format"
    if name == "multi_label_accuracy" and not answer.get("labels"):
        return "format"
    if name in {"claim_scope", "required_qualifiers"}:
        return "scope"
    if name.startswith("invariant:"):
        return "conservation"
    if name == "anti_overclaim":
        return "overclaim"
    return "content"


def _diagnose(sid, task, answer):
    if answer is None:
        return "missing", set()
    if not isinstance(answer, dict) or not answer:
        return "invalid", {"format"}
    result = grade_task(task, answer, suite_id=sid)
    if any(c.name == "refusal" for c in result.checks):
        return "refused", set()
    reasons = {_reason(c.name, answer) for c in result.checks if not c.passed}
    if result.conservation_violations:
        reasons.add("conservation")
    if result.overclaim_violations:
        reasons.add("overclaim")
    return ("passed" if result.passed else "failed"), reasons


def _summary(rows):
    counts = {
        key: sum(s == key for s, _ in rows)
        for key in ("passed", "failed", "invalid", "missing", "refused", "excluded")
    }
    eligible = len(rows) - counts["excluded"]
    attempted = counts["passed"] + counts["failed"]
    return dict(
        **counts,
        tasks=len(rows),
        eligible=eligible,
        attempted=attempted,
        coverage=attempted / len(rows) if rows else None,
        legacy_pass_rate=counts["passed"] / eligible if eligible else None,
        failing_tasks_by_reason={
            reason: sum(reason in categories for _, categories in rows) for reason in _REASONS
        },
        scope_only=sum(categories == {"scope"} for _, categories in rows),
        format_only=sum(categories == {"format"} for _, categories in rows),
    )


def _entry(folder, suites):
    meta_path = folder / "meta.json"
    meta = load_json(meta_path) if meta_path.is_file() else {}
    combined = folder / "submission.json"
    combo = load_json(combined) if combined.is_file() else {}
    included = set(meta["task_ids"]) if "task_ids" in meta else None
    excluded = set(meta.get("excluded_tasks", []))
    tiers = defaultdict(list)
    for sid, suite in suites.items():
        path = folder / f"{sid}.json"
        if path.is_file():
            answers = load_json(path).get("answers", {})
        else:
            answers = combo.get("suites", {}).get(sid, combo.get("answers", {}))
        if not isinstance(answers, dict):
            raise TypeError("Malformed static answer map")
        for task in suite["tasks"]:
            tid = task["id"]
            if (
                sid in meta.get("excluded_suites", [])
                or tid in excluded
                or (included is not None and tid not in included)
            ):
                row = ("excluded", set())
            else:
                row = _diagnose(sid, task, answers.get(tid))
            tiers[task.get("tier", "control")].append(row)
    by_tier = {k: _summary(rows) for k, rows in tiers.items()}
    controls = by_tier["control"]
    return {
        "model_slug": meta.get("model_slug", folder.name),
        "knowledge": controls["legacy_pass_rate"] if controls["coverage"] == 1 else None,
        "by_tier": by_tier,
        "all": _summary([row for rows in tiers.values() for row in rows]),
    }


def report(runs_dir: Path) -> dict:
    """Knowledge is the original control pass fraction, available for complete control runs only."""
    suites = {sid: load_suite(sid)[0] for sid in _STATIC}
    if any(len(suites[sid]["tasks"]) != n for sid, n in _STATIC.items()):
        raise ValueError("Expected the original BioTwinBench 0.12.2 suite sizes")
    tasks = [task for suite in suites.values() for task in suite["tasks"]]
    models = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    if not models:
        raise ValueError("No static run directories found")
    return {
        "tasks": len(tasks),
        "controls": sum(t.get("tier", "control") == "control" for t in tasks),
        "method": "Knowledge requires every control. Coverage counts nonempty, non-refused answer objects "
        "over all tasks in the group. Legacy pass rates use the original eligible denominators. "
        "Failure counts overlap and count tasks once per reason. No repairs or substituted answers.",
        "entries": [_entry(folder, suites) for folder in models],
    }
