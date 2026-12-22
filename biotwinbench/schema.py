"""Core data schemas and strict structural validators for BioTwinBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALLOWED_LAYERS = {
    "L0_molecular_machinery",
    "L1_regulatory_epigenome",
    "L2_organelles_bioenergetics",
    "L3_cellular_fate_ecm",
    "L4_organ_systems",
    "L5_cross_organ_coupling",
    "L6_physics_epistemic_guardrails",
}

ALLOWED_TASK_TYPES = {
    "classification",        # exact label / set classification + optional probability calibration
    "numeric_table",         # dict of named numeric outputs with per-key abs/rel tolerances
    "ranking",               # ranked variant/item scores evaluated via Spearman/Kendall + top-k/AUROC
    "variant_scoring",       # real biological variant pathogenicity/effect scoring (AUROC + AUPRC + Brier)
    "pipeline_computation",  # deterministic recomputation from bundled data file(s) (FASTQ/TSV/JSON)
    "ode_conservation",      # dynamical system outputs + physical conservation/monotonicity invariants
    "identifiability_audit", # structural/practical parameter identifiability + identifiable combo values
    "claim_scope_audit",     # Flygon-style epistemic claim-scope verb + anti-overclaim checks
}

ALLOWED_CLAIM_SCOPES = {
    "biochemical-in-vitro",
    "cellular-model",
    "organoid-ex-vivo",
    "animal-model-mouse",
    "comparative-species-scaling",
    "human-observational-cohort",
    "human-genetic-association",
    "human-interventional-trial",
    "mathematical-model-property",
    "synthetic-benchmark-data",
    "not-replicated",
    "predictive-not-surrogate",
}

ALLOWED_REGISTRY_STATUSES = {
    "implemented_v0.1",
    "pilot_v0.1",
    "implemented_v0.2",
    "pilot_v0.2",
    "implemented_v0.3",
    "implemented_v0.4",
    "implemented_v0.5",
    "implemented",
    "planned",
    "wrapped_external",
}


@dataclass
class CheckDetail:
    name: str
    passed: bool
    message: str
    score: float = 0.0
    weight: float = 1.0


@dataclass
class GradeResult:
    task_id: str
    suite_id: str
    passed: bool
    score: float
    checks: list[CheckDetail] = field(default_factory=list)
    brier_score: float | None = None
    overclaim_violations: list[str] = field(default_factory=list)
    conservation_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "suite_id": self.suite_id,
            "passed": self.passed,
            "score": round(self.score, 6),
            "brier_score": None if self.brier_score is None else round(self.brier_score, 6),
            "overclaim_violations": self.overclaim_violations,
            "conservation_violations": self.conservation_violations,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "score": round(c.score, 6),
                    "weight": c.weight,
                    "message": c.message,
                }
                for c in self.checks
            ],
        }


@dataclass
class SuiteGradeReport:
    suite_id: str
    suite_version: str
    layer: str
    submission_name: str
    total_tasks: int
    passed_tasks: int
    mean_score: float
    mean_brier: float | None
    overclaim_count: int
    conservation_failure_count: int
    results: list[GradeResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "suite_version": self.suite_version,
            "layer": self.layer,
            "submission_name": self.submission_name,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "pass_rate": round(self.passed_tasks / self.total_tasks, 6) if self.total_tasks else 0.0,
            "mean_score": round(self.mean_score, 6),
            "mean_brier": None if self.mean_brier is None else round(self.mean_brier, 6),
            "overclaim_count": self.overclaim_count,
            "conservation_failure_count": self.conservation_failure_count,
            "results": [r.to_dict() for r in self.results],
        }


def validate_suite_dict(suite: dict[str, Any]) -> list[str]:
    """Validate a BioTwinBench suite.json dictionary. Returns a list of errors (empty if valid)."""
    errors: list[str] = []
    required_top = ["suite_id", "name", "version", "as_of", "layer", "description", "tasks"]
    for key in required_top:
        if key not in suite:
            errors.append(f"Missing top-level suite key: '{key}'")

    layer = suite.get("layer")
    if layer not in ALLOWED_LAYERS:
        errors.append(f"Invalid suite layer '{layer}'. Allowed: {sorted(ALLOWED_LAYERS)}")

    tasks = suite.get("tasks")
    if not isinstance(tasks, list) or len(tasks) == 0:
        errors.append("'tasks' must be a non-empty list")
        return errors

    seen_ids: set[str] = set()
    for idx, task in enumerate(tasks):
        if not isinstance(task, dict):
            errors.append(f"tasks[{idx}] must be an object")
            continue
        tid = task.get("id")
        if not tid or not isinstance(tid, str):
            errors.append(f"tasks[{idx}] missing string 'id'")
        elif tid in seen_ids:
            errors.append(f"Duplicate task id: '{tid}'")
        else:
            seen_ids.add(tid)

        for req in ["family", "task_type", "prompt", "gold", "sources"]:
            if req not in task:
                errors.append(f"Task '{tid}' missing required key '{req}'")

        if "layer" in task and (not isinstance(task["layer"], str) or task["layer"] not in ALLOWED_LAYERS):
            errors.append(f"Task '{tid}' invalid layer '{task['layer']}'")
        ttype = task.get("task_type")
        if ttype not in ALLOWED_TASK_TYPES:
            errors.append(f"Task '{tid}' invalid task_type '{ttype}'. Allowed: {sorted(ALLOWED_TASK_TYPES)}")

        sources = task.get("sources")
        if not isinstance(sources, list) or len(sources) == 0:
            errors.append(f"Task '{tid}' must include at least one citation in 'sources'")

        gold = task.get("gold")
        if not isinstance(gold, dict):
            errors.append(f"Task '{tid}' 'gold' must be an object")
            continue

        claim_scope = gold.get("claim_scope")
        if claim_scope is not None and claim_scope not in ALLOWED_CLAIM_SCOPES:
            errors.append(
                f"Task '{tid}' invalid gold.claim_scope '{claim_scope}'. Allowed: {sorted(ALLOWED_CLAIM_SCOPES)}"
            )

        if ttype == "classification":
            if "label" not in gold and "labels" not in gold:
                errors.append(f"Task '{tid}' (classification) must specify gold.label or gold.labels")
        elif ttype in {"numeric_table", "pipeline_computation", "ode_conservation"}:
            if "values" not in gold or not isinstance(gold["values"], dict) or not gold["values"]:
                errors.append(f"Task '{tid}' ({ttype}) must specify non-empty gold.values dict")
        elif ttype == "ranking":
            if "scores" not in gold or not isinstance(gold["scores"], dict) or len(gold["scores"]) < 3:
                errors.append(f"Task '{tid}' (ranking) must specify gold.scores dict with >= 3 items")
        elif ttype == "variant_scoring":
            if "binary_labels" not in gold or not isinstance(gold["binary_labels"], dict) or len(gold["binary_labels"]) < 6:
                errors.append(f"Task '{tid}' (variant_scoring) must specify gold.binary_labels dict with >= 6 items")
        elif ttype == "identifiability_audit":
            if not isinstance(gold.get("identifiable_params"), list) or not isinstance(gold.get("non_identifiable_params"), list):
                errors.append(f"Task '{tid}' (identifiability_audit) must specify gold.identifiable_params and gold.non_identifiable_params lists")
        elif ttype == "claim_scope_audit":
            if "claim_scope" not in gold:
                errors.append(f"Task '{tid}' (claim_scope_audit) must specify gold.claim_scope")

    return errors


def validate_registry_dict(registry: dict[str, Any]) -> list[str]:
    """Validate spec/registry.json structure and cross-layer integrity."""
    errors: list[str] = []
    for req in ["umbrella_name", "version", "as_of", "layers", "sub_benchmarks"]:
        if req not in registry:
            errors.append(f"Registry missing required key '{req}'")

    layers = registry.get("layers", [])
    layer_ids: set[str] = set()
    if not isinstance(layers, list) or len(layers) < 7:
        errors.append("Registry 'layers' must define all 7 BioTwinBench layers (L0-L6)")
    else:
        for lobj in layers:
            lid = lobj.get("id")
            if lid not in ALLOWED_LAYERS:
                errors.append(f"Registry layer '{lid}' not in ALLOWED_LAYERS")
            else:
                layer_ids.add(lid)
        missing_layers = ALLOWED_LAYERS - layer_ids
        if missing_layers:
            errors.append(f"Registry missing layers: {sorted(missing_layers)}")

    subs = registry.get("sub_benchmarks", [])
    if not isinstance(subs, list) or len(subs) == 0:
        errors.append("Registry 'sub_benchmarks' must be a non-empty list")
        return errors

    seen_sub_ids: set[str] = set()
    for s in subs:
        sid = s.get("id")
        if not sid or not isinstance(sid, str):
            errors.append("Sub-benchmark missing string 'id'")
            continue
        if sid in seen_sub_ids:
            errors.append(f"Duplicate sub-benchmark id '{sid}'")
        seen_sub_ids.add(sid)

        if s.get("layer") not in ALLOWED_LAYERS:
            errors.append(f"Sub-benchmark '{sid}' has invalid layer '{s.get('layer')}'")
        if s.get("status") not in ALLOWED_REGISTRY_STATUSES:
            errors.append(f"Sub-benchmark '{sid}' has invalid status '{s.get('status')}'")
        for req_s in ["name", "domain", "primary_metrics", "upstream_dependencies", "downstream_targets"]:
            if req_s not in s:
                errors.append(f"Sub-benchmark '{sid}' missing key '{req_s}'")

    # Verify dependency references resolve to known sub-benchmark IDs
    for s in subs:
        sid = s.get("id", "<unknown>")
        for dep in s.get("upstream_dependencies", []):
            if dep not in seen_sub_ids:
                errors.append(f"Sub-benchmark '{sid}' references unknown upstream_dependency '{dep}'")
        for tgt in s.get("downstream_targets", []):
            if tgt not in seen_sub_ids:
                errors.append(f"Sub-benchmark '{sid}' references unknown downstream_target '{tgt}'")

    return errors
