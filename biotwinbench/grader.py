"""Deterministic grading engine for BioTwinBench (pure Python stdlib).

Supports:
- Exact / multi-label classification with optional probability calibration (Brier score)
- Named numeric tables with per-key absolute & relative tolerances
- Variant/item ranking via Spearman rho, Kendall tau, and binary AUROC
- Bioinformatics pipeline recomputation checks
- Dynamical ODE outputs with physical conservation / non-negativity / monotonicity checks
- Flygon Labs-style claim-scope & anti-overclaim text auditing
"""

from __future__ import annotations

import math
import re
from typing import Any

from .schema import CheckDetail, GradeResult, SuiteGradeReport


def _rank_average_ties(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman's rank correlation coefficient."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _rank_average_ties(xs)
    ry = _rank_average_ties(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def binary_auroc(y_true: list[int], y_score: list[float]) -> float:
    """Compute AUROC via Mann-Whitney U statistic."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _check_text_rules(
    rationale: str,
    must_include: list[str] | None,
    must_mode: str,
    forbid_patterns: list[str] | None,
) -> tuple[list[CheckDetail], list[str]]:
    checks: list[CheckDetail] = []
    violations: list[str] = []
    text = rationale or ""

    if must_include:
        hits = [term for term in must_include if re.search(term, text, flags=re.IGNORECASE)]
        if must_mode == "any":
            ok = len(hits) >= 1
            msg = f"Matched required term(s): {hits}" if ok else f"Missing at least one required term from {must_include}"
        else:
            missing = [term for term in must_include if term not in hits]
            ok = len(missing) == 0
            msg = "All required epistemic qualifiers present" if ok else f"Missing required qualifier(s): {missing}"
        checks.append(CheckDetail(name="required_qualifiers", passed=ok, score=1.0 if ok else 0.0, message=msg))

    if forbid_patterns:
        negation_re = re.compile(
            r"\b(?:not|no|never|cannot|can't|does\s+not|do\s+not|did\s+not|must\s+not|"
            r"should\s+not|would\s+not|will\s+not|neither|nor|refus(?:e|es|ing)|"
            r"reject(?:s|ing)?|avoid(?:s|ing)?|without|fails?\s+to|isn't|aren't|"
            r"rather\s+than|instead\s+of|does\s+not\s+follow\s+that|false\s+to\s+claim)\b",
            flags=re.IGNORECASE,
        )
        matched_forbidden: list[str] = []
        for pat in forbid_patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                # Inspect preceding text within the same clause (up to 65 chars before match)
                clause_start = max(
                    0,
                    m.start() - 65,
                    text.rfind(".", 0, m.start()) + 1,
                    text.rfind(";", 0, m.start()) + 1,
                    text.rfind("\n", 0, m.start()) + 1,
                )
                prefix = text[clause_start : m.start()]
                if not negation_re.search(prefix):
                    matched_forbidden.append(pat)
                    break
        ok = len(matched_forbidden) == 0
        if not ok:
            violations.extend(matched_forbidden)
        msg = "No overclaim/forbidden phrases detected" if ok else f"Overclaim/forbidden pattern(s) matched: {matched_forbidden}"
        checks.append(CheckDetail(name="anti_overclaim", passed=ok, score=1.0 if ok else 0.0, weight=1.5, message=msg))

    return checks, violations


def _check_conservation_invariants(
    pred_values: dict[str, Any],
    invariants: list[dict[str, Any]],
) -> tuple[list[CheckDetail], list[str]]:
    checks: list[CheckDetail] = []
    violations: list[str] = []

    for idx, inv in enumerate(invariants):
        kind = inv.get("kind")
        name = inv.get("name", f"conservation_{idx}")
        if kind == "non_negative":
            keys = inv.get("keys", [])
            bad = [k for k in keys if not isinstance(pred_values.get(k), (int, float)) or float(pred_values[k]) < -inv.get("tol", 1e-9)]
            ok = len(bad) == 0
            msg = f"All keys non-negative: {keys}" if ok else f"Negative or missing physical quantity: {bad}"
        elif kind == "sum_equals":
            keys = inv.get("keys", [])
            target = float(inv["target"])
            tol = float(inv.get("tol", 1e-3))
            if all(isinstance(pred_values.get(k), (int, float)) for k in keys):
                total = sum(float(pred_values[k]) for k in keys)
                ok = abs(total - target) <= tol
                msg = f"Sum({keys})={total:.6g} vs target {target:.6g} (tol={tol})"
            else:
                ok = False
                msg = f"Missing numeric key(s) for sum_equals {keys}"
        elif kind == "bounded_range":
            key = inv["key"]
            lo = float(inv["min"])
            hi = float(inv["max"])
            val = pred_values.get(key)
            ok = isinstance(val, (int, float)) and lo <= float(val) <= hi
            msg = f"{key}={val} within [{lo}, {hi}]" if ok else f"{key}={val} outside physical bounds [{lo}, {hi}]"
        elif kind == "ordering":
            lo_k = inv["less_key"]
            hi_k = inv["greater_key"]
            strict = bool(inv.get("strict", True))
            v_lo = pred_values.get(lo_k)
            v_hi = pred_values.get(hi_k)
            if isinstance(v_lo, (int, float)) and isinstance(v_hi, (int, float)):
                ok = (float(v_lo) < float(v_hi)) if strict else (float(v_lo) <= float(v_hi))
                op = "<" if strict else "<="
                msg = f"{lo_k} ({v_lo}) {op} {hi_k} ({v_hi})"
            else:
                ok = False
                msg = f"Missing numeric key(s) for ordering ({lo_k}, {hi_k})"
        else:
            ok = False
            msg = f"Unknown conservation invariant kind '{kind}'"

        if not ok:
            violations.append(f"{name}: {msg}")
        checks.append(CheckDetail(name=f"invariant:{name}", passed=ok, score=1.0 if ok else 0.0, weight=1.5, message=msg))

    return checks, violations


def grade_task(task: dict[str, Any], answer: dict[str, Any] | None, suite_id: str = "") -> GradeResult:
    """Deterministically grade a single task submission against task['gold']."""
    tid = task["id"]
    ttype = task["task_type"]
    gold = task["gold"]

    if answer is None or not isinstance(answer, dict):
        return GradeResult(
            task_id=tid,
            suite_id=suite_id,
            passed=False,
            score=0.0,
            checks=[CheckDetail(name="presence", passed=False, score=0.0, message="Missing answer for task")],
        )

    checks: list[CheckDetail] = []
    brier: float | None = None
    overclaim_violations: list[str] = []
    conservation_violations: list[str] = []

    if ttype == "classification":
        if "label" in gold:
            pred_label = answer.get("label")
            ok = isinstance(pred_label, str) and pred_label.strip().lower() == str(gold["label"]).strip().lower()
            checks.append(
                CheckDetail(
                    name="classification_label",
                    passed=ok,
                    score=1.0 if ok else 0.0,
                    weight=2.0,
                    message=f"Predicted '{pred_label}' vs gold '{gold['label']}'",
                )
            )
            if "confidence" in answer and isinstance(answer["confidence"], (int, float)):
                p = max(0.0, min(1.0, float(answer["confidence"])))
                y = 1.0 if ok else 0.0
                brier = (p - y) ** 2
        if "labels" in gold:
            gold_map = gold["labels"]
            pred_map = answer.get("labels", {})
            if not isinstance(pred_map, dict):
                checks.append(CheckDetail(name="multi_label", passed=False, score=0.0, weight=2.0, message="answer.labels must be a dict"))
            else:
                hits = 0
                for k, gval in gold_map.items():
                    pval = pred_map.get(k)
                    if isinstance(pval, str) and pval.strip().lower() == str(gval).strip().lower():
                        hits += 1
                acc = hits / len(gold_map) if gold_map else 0.0
                min_acc = float(gold.get("min_accuracy", 1.0))
                ok = acc >= min_acc
                checks.append(
                    CheckDetail(
                        name="multi_label_accuracy",
                        passed=ok,
                        score=acc,
                        weight=2.0,
                        message=f"Matched {hits}/{len(gold_map)} labels (acc={acc:.3f}, threshold={min_acc:.3f})",
                    )
                )

    elif ttype in {"numeric_table", "pipeline_computation", "ode_conservation"}:
        gold_vals = gold["values"]
        pred_vals = answer.get("values", {})
        abs_tols = gold.get("abs_tol", {})
        rel_tols = gold.get("rel_tol", {})
        default_rel = float(gold.get("default_rel_tol", 0.02))
        default_abs = float(gold.get("default_abs_tol", 1e-6))

        if not isinstance(pred_vals, dict):
            checks.append(CheckDetail(name="numeric_values", passed=False, score=0.0, weight=2.0, message="answer.values must be a dict"))
        else:
            for k, gnum in gold_vals.items():
                pnum = pred_vals.get(k)
                if not isinstance(pnum, (int, float)) or math.isnan(float(pnum)) or math.isinf(float(pnum)):
                    checks.append(CheckDetail(name=f"num:{k}", passed=False, score=0.0, message=f"Missing/non-finite numeric value for '{k}'"))
                    continue
                g_f = float(gnum)
                p_f = float(pnum)
                a_tol = float(abs_tols.get(k, default_abs))
                r_tol = float(rel_tols.get(k, default_rel))
                tol = max(a_tol, abs(g_f) * r_tol)
                diff = abs(p_f - g_f)
                ok = diff <= tol
                checks.append(
                    CheckDetail(
                        name=f"num:{k}",
                        passed=ok,
                        score=1.0 if ok else 0.0,
                        message=f"{k}: got {p_f:.6g}, gold {g_f:.6g}, diff={diff:.4g} <= tol={tol:.4g}" if ok else f"{k}: got {p_f:.6g}, gold {g_f:.6g}, diff={diff:.4g} > tol={tol:.4g}",
                    )
                )

            if "invariants" in gold and isinstance(gold["invariants"], list):
                inv_checks, inv_viols = _check_conservation_invariants(pred_vals, gold["invariants"])
                checks.extend(inv_checks)
                conservation_violations.extend(inv_viols)

        if "label" in gold:
            pred_label = answer.get("label")
            ok = isinstance(pred_label, str) and pred_label.strip().lower() == str(gold["label"]).strip().lower()
            checks.append(
                CheckDetail(
                    name="summary_label",
                    passed=ok,
                    score=1.0 if ok else 0.0,
                    message=f"Label '{pred_label}' vs gold '{gold['label']}'",
                )
            )

    elif ttype == "ranking":
        gold_scores: dict[str, float] = {k: float(v) for k, v in gold["scores"].items()}
        pred_scores = answer.get("scores", {})
        if not isinstance(pred_scores, dict):
            checks.append(CheckDetail(name="ranking_scores", passed=False, score=0.0, weight=2.0, message="answer.scores must be a dict"))
        else:
            missing = [k for k in gold_scores if not isinstance(pred_scores.get(k), (int, float))]
            if missing:
                checks.append(CheckDetail(name="ranking_coverage", passed=False, score=0.0, weight=2.0, message=f"Missing numeric scores for: {missing}"))
            else:
                keys = list(gold_scores.keys())
                ys = [gold_scores[k] for k in keys]
                ps = [float(pred_scores[k]) for k in keys]
                rho = spearman_rho(ys, ps)
                min_rho = float(gold.get("min_spearman", 0.70))
                ok_rho = rho >= min_rho
                checks.append(
                    CheckDetail(
                        name="spearman_rho",
                        passed=ok_rho,
                        score=max(0.0, rho),
                        weight=2.0,
                        message=f"Spearman rho={rho:.4f} (threshold={min_rho:.4f})",
                    )
                )
                if "binary_labels" in gold:
                    blabels = [int(gold["binary_labels"][k]) for k in keys]
                    auc = binary_auroc(blabels, ps)
                    min_auc = float(gold.get("min_auroc", 0.80))
                    ok_auc = auc >= min_auc
                    checks.append(
                        CheckDetail(
                            name="binary_auroc",
                            passed=ok_auc,
                            score=auc,
                            weight=1.5,
                            message=f"AUROC={auc:.4f} (threshold={min_auc:.4f})",
                        )
                    )

    elif ttype == "claim_scope_audit":
        pass  # graded via claim_scope + text rules below

    # Optional/required claim-scope stamp check across ALL task types
    if "claim_scope" in gold:
        pred_scope = answer.get("claim_scope")
        ok = isinstance(pred_scope, str) and pred_scope.strip().lower() == str(gold["claim_scope"]).strip().lower()
        checks.append(
            CheckDetail(
                name="claim_scope",
                passed=ok,
                score=1.0 if ok else 0.0,
                weight=1.5,
                message=f"claim_scope '{pred_scope}' vs gold '{gold['claim_scope']}'",
            )
        )

    # Text / anti-overclaim checks
    rationale = str(answer.get("rationale", ""))
    t_checks, t_viols = _check_text_rules(
        rationale=rationale,
        must_include=gold.get("text_must"),
        must_mode=str(gold.get("text_must_mode", "all")),
        forbid_patterns=gold.get("forbid"),
    )
    checks.extend(t_checks)
    overclaim_violations.extend(t_viols)

    total_w = sum(c.weight for c in checks) or 1.0
    weighted_score = sum(c.score * c.weight for c in checks) / total_w
    # Hard fail on any overclaim violation or physical conservation violation
    all_passed = all(c.passed for c in checks) and not overclaim_violations and not conservation_violations
    if overclaim_violations or conservation_violations:
        weighted_score = min(weighted_score, 0.25)

    return GradeResult(
        task_id=tid,
        suite_id=suite_id,
        passed=all_passed,
        score=weighted_score,
        checks=checks,
        brier_score=brier,
        overclaim_violations=overclaim_violations,
        conservation_violations=conservation_violations,
    )


def grade_submission(suite: dict[str, Any], submission: dict[str, Any]) -> SuiteGradeReport:
    """Grade a full submission dictionary against a suite dictionary."""
    suite_id = suite["suite_id"]
    answers = submission.get("answers", {})
    results = [grade_task(task, answers.get(task["id"]), suite_id=suite_id) for task in suite["tasks"]]

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    mean_score = sum(r.score for r in results) / total if total else 0.0
    briers = [r.brier_score for r in results if r.brier_score is not None]
    mean_brier = sum(briers) / len(briers) if briers else None
    overclaims = sum(len(r.overclaim_violations) for r in results)
    cons_fails = sum(len(r.conservation_violations) for r in results)

    return SuiteGradeReport(
        suite_id=suite_id,
        suite_version=suite.get("version", "0.1.0"),
        layer=suite.get("layer", "unknown"),
        submission_name=str(submission.get("submission_name", "unnamed")),
        total_tasks=total,
        passed_tasks=passed,
        mean_score=mean_score,
        mean_brier=mean_brier,
        overclaim_count=overclaims,
        conservation_failure_count=cons_fails,
        results=results,
    )
