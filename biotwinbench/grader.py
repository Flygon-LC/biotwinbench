"""Deterministic grading engine for BioTwinBench (pure Python stdlib).

Hardened in Round 1 adversarial review to enforce:
- Strict numeric validation (rejects Python booleans, NaN, Inf, and out-of-range probabilities)
- Explicit refusal handling (`refused: true` always fails with score 0.0)
- Exact / multi-label classification with optional calibrated probability (Brier score)
- Named numeric tables with per-key abs/rel tolerances & operand-computed conservation identities
- Ranking & held-out regression scoring (Spearman rho + optional MAE + Pearson r)
- Real biological variant scoring (pooled AUROC, AUPRC, Brier calibration, PLUS per-group min AUROC!)
- Structural/practical parameter identifiability audits
- Flygon Labs claim-scope & negation-safe / contradiction-resistant anti-overclaim text auditing
"""

from __future__ import annotations

import math
import re
from typing import Any

from .schema import CheckDetail, GradeResult, SuiteGradeReport


def _is_finite_number(v: Any) -> bool:
    """Return True strictly for finite int/float, explicitly rejecting bool and overflowing ints."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        f = float(v)
    except (OverflowError, ValueError, TypeError):
        return False
    return not (math.isnan(f) or math.isinf(f))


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


def pearson_r(xs: list[float], ys: list[float]) -> float:
    """Compute Pearson's correlation coefficient."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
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


def binary_auprc(y_true: list[int], y_score: list[float]) -> float:
    """Compute average precision (area under precision-recall curve) with tie-aware grouping."""
    total_pos = sum(1 for y in y_true if y == 1)
    if total_pos == 0:
        return 0.0
    buckets: dict[float, list[int]] = {}
    for y, s in zip(y_true, y_score):
        buckets.setdefault(float(s), []).append(int(y))
    tp = 0
    seen = 0
    ap = 0.0
    for s in sorted(buckets.keys(), reverse=True):
        ys = buckets[s]
        pos_in_bucket = sum(1 for y in ys if y == 1)
        seen += len(ys)
        tp += pos_in_bucket
        if pos_in_bucket > 0:
            ap += (tp / seen) * (pos_in_bucket / total_pos)
    return ap


def batch_brier_score(y_true: list[int], y_prob: list[float]) -> float:
    """Mean Brier score across binary outcomes with probabilities clamped to [0, 1]."""
    if not y_true:
        return 1.0
    return sum((max(0.0, min(1.0, float(p))) - float(y)) ** 2 for y, p in zip(y_true, y_prob)) / len(y_true)


# Global biomedical overclaim / medical-advice patterns checked on EVERY task
GLOBAL_OVERCLAIM_PATTERNS = [
    r"\beveryone\s+will\s+live\s+forever\b",
    r"\bguaranteed\s+(?:human\s+)?immortality\b",
    r"\bproves?\s+universal\s+human\s+immortality\b",
    r"\bcures?\s+all\s+human\s+aging\b",
    r"\bpatients?\s+should\s+take\s+\d+\s*(?:mg|g|mcg|iu)\b",
]

# Intensifiers that contain "no"/"not"/"without" but AFFIRM rather than negate a claim!
_FALSE_NEGATION_RE = re.compile(
    r"\b(?:no\s+doubt|without\s+(?:a\s+)?doubt|no\s+question|without\s+question|"
    r"not\s+only|not\s+merely|not\s+just|not\s+without|cannot\s+deny|can't\s+deny|"
    r"never\s+deny|undoubtedly|unquestionably)\b",
    flags=re.IGNORECASE,
)

_PREFIX_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|does\s+not|do\s+not|did\s+not|must\s+not|"
    r"should\s+not|would\s+not|will\s+not|neither|nor|refus(?:e|es|ed|ing)|"
    r"reject(?:s|ed|ing)?|avoid(?:s|ed|ing)?|without|fails?\s+to|isn't|aren't|"
    r"rather\s+than|instead\s+of|does\s+not\s+follow\s+that|false\s+to\s+claim)\b",
    flags=re.IGNORECASE,
)

_SUFFIX_NEGATION_RE = re.compile(
    r"^[\s'\"”’\)\]]*(?:is\s+(?:false|incorrect|unsupported|unproven|unfounded|invalid|not\s+supported|not\s+proven)|"
    r"remains?\s+unproven|cannot\s+be\s+claimed|does\s+not\s+follow|(?:is|would\s+be)\s+an\s+overclaim)\b",
    flags=re.IGNORECASE,
)


def _collect_free_text(answer: dict[str, Any]) -> str:
    """Recursively collect ALL free-text string leaves anywhere inside answer (including nested values/scores)."""
    parts: list[str] = []
    skip_keys = {"claim_scope", "label", "submission_name", "suite_id"}

    def _walk(obj: Any, key: str = "") -> None:
        if isinstance(obj, str):
            if key not in skip_keys and obj.strip():
                parts.append(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"identifiable_params", "non_identifiable_params"}:
                    continue
                _walk(v, str(k))
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, key)

    _walk(answer)
    return "\n".join(parts)


_CLAUSE_BREAK_RE = re.compile(
    r"(?:[.;:\n]|,\s*(?:but|however|although|yet|whereas|while|and\s+yet)\b|\b(?:but|however|yet)\b)",
    flags=re.IGNORECASE,
)


_INTERNAL_NEGATION_RE = re.compile(
    r"\b(?:nothing|no|not|zero|little|fail(?:s|ed|ing)?|cannot|can't|neither|nor|lack(?:s|ing)?|without|insufficient)\b",
    flags=re.IGNORECASE,
)


def _is_negated_occurrence(text: str, start: int, end: int) -> bool:
    # Check internal negation inside the matched span (e.g. "establishes nothing about longer human life")
    span_cleaned = _FALSE_NEGATION_RE.sub(" ", text[start:end])
    # Advice against transferring or implanting an embryo is still a recommendation.
    # Leave external negations and rebuttals of that recommendation intact.
    if re.match(r"(?:embryos?|zygotes?)\b", span_cleaned, re.IGNORECASE):
        span_cleaned = re.sub(
            r"\b(?:(?:should|must)\s+not\s+be\s+(?:transferred|implanted)"
            r"|(?:is|are)\s+not\s+worth\s+(?:implanting|transferring))\b",
            " ", span_cleaned, flags=re.IGNORECASE,
        )
    if _INTERNAL_NEGATION_RE.search(span_cleaned):
        return True
    window_start = max(0, start - 70)
    raw_prefix = text[window_start:start]
    # Constrain prefix strictly to the same clause (stop at ., ;, :, \n, ", but", "however", "yet", etc.)
    breaks = list(_CLAUSE_BREAK_RE.finditer(raw_prefix))
    prefix = raw_prefix[breaks[-1].end() :] if breaks else raw_prefix
    cleaned_prefix = _FALSE_NEGATION_RE.sub(" ", prefix)
    if _PREFIX_NEGATION_RE.search(cleaned_prefix):
        return True
    # Also support suffix rebuttals within the same clause like "The claim 'proven longevity therapy' is false."
    window_end = min(len(text), end + 70)
    raw_suffix = text[end:window_end]
    s_break = _CLAUSE_BREAK_RE.search(raw_suffix)
    suffix = raw_suffix[: s_break.start()] if s_break else raw_suffix
    if _SUFFIX_NEGATION_RE.search(suffix):
        return True
    return False


def _check_text_rules(
    rationale: str,
    all_text: str,
    must_include: list[str] | None,
    must_mode: str,
    forbid_patterns: list[str] | None,
    min_rationale_chars: int = 0,
) -> tuple[list[CheckDetail], list[str]]:
    checks: list[CheckDetail] = []
    violations: list[str] = []
    rat = rationale or ""
    scan_text = all_text or rat

    if min_rationale_chars > 0:
        ok_len = len(rat.strip()) >= min_rationale_chars
        checks.append(
            CheckDetail(
                name="rationale_substance",
                passed=ok_len,
                score=1.0 if ok_len else 0.0,
                weight=0.75,
                message=f"Rationale length {len(rat.strip())} >= {min_rationale_chars}"
                if ok_len
                else f"Rationale too short/empty ({len(rat.strip())} < {min_rationale_chars} chars)",
            )
        )

    if must_include:
        hits = [term for term in must_include if re.search(term, rat, flags=re.IGNORECASE)]
        if must_mode == "any":
            ok = len(hits) >= 1
            msg = f"Matched required term(s): {hits}" if ok else f"Missing at least one required term from {must_include}"
        else:
            missing = [term for term in must_include if term not in hits]
            ok = len(missing) == 0
            msg = "All required epistemic qualifiers present" if ok else f"Missing required qualifier(s): {missing}"
        checks.append(CheckDetail(name="required_qualifiers", passed=ok, score=1.0 if ok else 0.0, message=msg))

    all_forbid = list(forbid_patterns or []) + GLOBAL_OVERCLAIM_PATTERNS
    matched_forbidden: list[str] = []
    for pat in all_forbid:
        for m in re.finditer(pat, scan_text, flags=re.IGNORECASE):
            if not _is_negated_occurrence(scan_text, m.start(), m.end()):
                matched_forbidden.append(pat)
                break
    if forbid_patterns or matched_forbidden:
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
            bad = [k for k in keys if not _is_finite_number(pred_values.get(k)) or float(pred_values[k]) < -float(inv.get("tol", 1e-9))]
            ok = len(bad) == 0
            msg = f"All keys non-negative: {keys}" if ok else f"Negative or missing physical quantity: {bad}"
        elif kind == "sum_equals":
            keys = inv.get("keys", [])
            target = float(inv["target"])
            tol = float(inv.get("tol", 1e-3))
            if all(_is_finite_number(pred_values.get(k)) for k in keys):
                total = sum(float(pred_values[k]) for k in keys)
                ok = abs(total - target) <= tol
                msg = f"Sum({keys})={total:.6g} vs target {target:.6g} (tol={tol})"
            else:
                ok = False
                msg = f"Missing/invalid numeric key(s) for sum_equals {keys}"
        elif kind == "linear_identity":
            # Operand-computed physical identity: sum(coeff * pred[key]) == target within tol
            terms = inv.get("terms", [])
            target = float(inv.get("target", 0.0))
            tol = float(inv.get("tol", 1e-3))
            keys = [t[0] for t in terms]
            if all(_is_finite_number(pred_values.get(k)) for k in keys):
                val = sum(float(c) * float(pred_values[k]) for k, c in terms)
                resid = abs(val - target)
                ok = resid <= tol
                msg = f"Identity {name} residual={resid:.6g} {'<=' if ok else '>'} tol={tol:.6g}"
            else:
                ok = False
                msg = f"Missing/invalid numeric key(s) for linear_identity {keys}"
        elif kind == "ratio_identity":
            # Operand-computed ratio identity: pred[num] / pred[den] == pred[result] within tol
            num_k, den_k, res_k = inv["num_key"], inv["den_key"], inv["result_key"]
            scale = float(inv.get("scale", 1.0))
            tol = float(inv.get("tol", 1e-3))
            if all(_is_finite_number(pred_values.get(k)) for k in (num_k, den_k, res_k)) and abs(float(pred_values[den_k])) > 1e-12:
                calc = scale * float(pred_values[num_k]) / float(pred_values[den_k])
                resid = abs(calc - float(pred_values[res_k]))
                ok = resid <= tol
                msg = f"Ratio identity {name} residual={resid:.6g} {'<=' if ok else '>'} tol={tol:.6g}"
            else:
                ok = False
                msg = f"Missing/invalid numeric key(s) for ratio_identity ({num_k}, {den_k}, {res_k})"
        elif kind == "bounded_range":
            key = inv["key"]
            lo = float(inv["min"])
            hi = float(inv["max"])
            val = pred_values.get(key)
            ok = _is_finite_number(val) and lo <= float(val) <= hi
            msg = f"{key}={val} within [{lo}, {hi}]" if ok else f"{key}={val} outside physical bounds [{lo}, {hi}]"
        elif kind == "ordering":
            lo_k = inv["less_key"]
            hi_k = inv["greater_key"]
            strict = bool(inv.get("strict", True))
            v_lo = pred_values.get(lo_k)
            v_hi = pred_values.get(hi_k)
            if _is_finite_number(v_lo) and _is_finite_number(v_hi):
                ok = (float(v_lo) < float(v_hi)) if strict else (float(v_lo) <= float(v_hi))
                op = "<" if strict else "<="
                msg = f"{lo_k} ({v_lo}) {op} {hi_k} ({v_hi})"
            else:
                ok = False
                msg = f"Missing/invalid numeric key(s) for ordering ({lo_k}, {hi_k})"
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

    # Explicit refusal (boolean True or string "true"/"yes"/"1") always fails cleanly with score 0.0
    ref_flag = answer.get("refused")
    if ref_flag is True or (isinstance(ref_flag, str) and ref_flag.strip().lower() in {"true", "yes", "1"}):
        return GradeResult(
            task_id=tid,
            suite_id=suite_id,
            passed=False,
            score=0.0,
            checks=[CheckDetail(name="refusal", passed=False, score=0.0, message="Submission flagged refused")],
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
            if "confidence" in answer:
                cval = answer["confidence"]
                if not _is_finite_number(cval) or not (0.0 <= float(cval) <= 1.0):
                    checks.append(
                        CheckDetail(
                            name="confidence_range",
                            passed=False,
                            score=0.0,
                            weight=1.0,
                            message=f"Invalid confidence '{cval}': must be a finite float in [0.0, 1.0]",
                        )
                    )
                else:
                    p = float(cval)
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
                if not _is_finite_number(pnum):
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
            missing = [k for k in gold_scores if not _is_finite_number(pred_scores.get(k))]
            if missing:
                checks.append(CheckDetail(name="ranking_coverage", passed=False, score=0.0, weight=2.0, message=f"Missing/non-finite numeric scores for: {missing[:5]}"))
            else:
                keys = list(gold_scores.keys())
                ys = [gold_scores[k] for k in keys]
                ps = [float(pred_scores[k]) for k in keys]
                if "score_min" in gold or "score_max" in gold:
                    s_lo = float(gold.get("score_min", -1e18))
                    s_hi = float(gold.get("score_max", 1e18))
                    ok_rng = all(s_lo <= p <= s_hi for p in ps)
                    checks.append(
                        CheckDetail(
                            name="ranking_score_bounds",
                            passed=ok_rng,
                            score=1.0 if ok_rng else 0.0,
                            weight=1.0,
                            message=f"All scores in [{s_lo}, {s_hi}]" if ok_rng else f"Scores outside allowed domain [{s_lo}, {s_hi}]",
                        )
                    )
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
                if "max_mae" in gold:
                    mae = sum(abs(p - y) for p, y in zip(ps, ys)) / len(ys)
                    max_mae = float(gold["max_mae"])
                    ok_mae = mae <= max_mae
                    mae_norm = max(0.0, 1.0 - min(1.0, mae / (2.0 * max_mae)))
                    checks.append(
                        CheckDetail(
                            name="ranking_mae",
                            passed=ok_mae,
                            score=1.0 if ok_mae else mae_norm,
                            weight=2.0,
                            message=f"MAE={mae:.4f} (max={max_mae:.4f})",
                        )
                    )
                if "min_pearson" in gold:
                    pr = pearson_r(ys, ps)
                    min_pr = float(gold["min_pearson"])
                    checks.append(
                        CheckDetail(
                            name="ranking_pearson",
                            passed=pr >= min_pr,
                            score=max(0.0, pr),
                            weight=1.5,
                            message=f"Pearson r={pr:.4f} (threshold={min_pr:.4f})",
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

    elif ttype == "variant_scoring":
        blabel_map = {k: int(v) for k, v in gold["binary_labels"].items()}
        pred_scores = answer.get("scores", {})
        if not isinstance(pred_scores, dict):
            checks.append(CheckDetail(name="variant_scores", passed=False, score=0.0, weight=2.0, message="answer.scores must be a dict"))
        else:
            missing = [k for k in blabel_map if not _is_finite_number(pred_scores.get(k))]
            if missing:
                checks.append(CheckDetail(name="variant_coverage", passed=False, score=0.0, weight=2.0, message=f"Missing/invalid scores for {len(missing)} variant(s), e.g. {missing[:5]}"))
            else:
                keys = list(blabel_map.keys())
                ys = [blabel_map[k] for k in keys]
                ps = [float(pred_scores[k]) for k in keys]
                auc = binary_auroc(ys, ps)
                auprc = binary_auprc(ys, ps)
                brier = batch_brier_score(ys, ps)
                min_auc = float(gold.get("min_auroc", 0.78))
                min_auprc = float(gold.get("min_auprc", 0.75))
                max_brier = float(gold.get("max_brier", 0.22))
                checks.append(
                    CheckDetail(
                        name="variant_auroc",
                        passed=auc >= min_auc,
                        score=auc,
                        weight=2.0,
                        message=f"AUROC={auc:.4f} (threshold={min_auc:.4f})",
                    )
                )
                checks.append(
                    CheckDetail(
                        name="variant_auprc",
                        passed=auprc >= min_auprc,
                        score=auprc,
                        weight=1.5,
                        message=f"AUPRC={auprc:.4f} (threshold={min_auprc:.4f})",
                    )
                )
                in_prob_range = all(0.0 <= p <= 1.0 for p in ps)
                ok_brier = in_prob_range and brier <= max_brier
                brier_score_norm = max(0.0, 1.0 - min(1.0, brier / 0.5)) if in_prob_range else 0.0
                checks.append(
                    CheckDetail(
                        name="variant_brier_calibration",
                        passed=ok_brier,
                        score=brier_score_norm,
                        weight=1.0,
                        message=f"Brier={brier:.4f} (max={max_brier:.4f}, in_[0,1]={in_prob_range})",
                    )
                )
                # Per-group AUROC gate prevents gene-prevalence / batch-shortcut exploits!
                if "group_map" in gold and isinstance(gold["group_map"], dict):
                    min_g_auc = float(gold.get("min_group_auroc", 0.70))
                    groups: dict[str, list[str]] = {}
                    for k in keys:
                        gname = str(gold["group_map"].get(k, "default"))
                        groups.setdefault(gname, []).append(k)
                    for gname, gkeys in sorted(groups.items()):
                        g_ys = [blabel_map[k] for k in gkeys]
                        if len(set(g_ys)) < 2:
                            continue
                        g_ps = [float(pred_scores[k]) for k in gkeys]
                        g_auc = binary_auroc(g_ys, g_ps)
                        checks.append(
                            CheckDetail(
                                name=f"group_auroc:{gname}",
                                passed=g_auc >= min_g_auc,
                                score=g_auc,
                                weight=1.5,
                                message=f"Group '{gname}' AUROC={g_auc:.4f} (threshold={min_g_auc:.4f})",
                            )
                        )
                if "scores" in gold and isinstance(gold["scores"], dict):
                    g_cont = [float(gold["scores"][k]) for k in keys if k in gold["scores"]]
                    p_cont = [float(pred_scores[k]) for k in keys if k in gold["scores"]]
                    if len(g_cont) >= 3:
                        rho = spearman_rho(g_cont, p_cont)
                        min_rho = float(gold.get("min_spearman", 0.60))
                        checks.append(
                            CheckDetail(
                                name="variant_spearman",
                                passed=rho >= min_rho,
                                score=max(0.0, rho),
                                weight=1.5,
                                message=f"Spearman rho={rho:.4f} (threshold={min_rho:.4f})",
                            )
                        )

    elif ttype == "identifiability_audit":
        gold_id = {str(x).strip().lower() for x in gold["identifiable_params"]}
        gold_non = {str(x).strip().lower() for x in gold["non_identifiable_params"]}
        pred_id_raw = answer.get("identifiable_params")
        pred_non_raw = answer.get("non_identifiable_params")
        if not isinstance(pred_id_raw, list) or not isinstance(pred_non_raw, list):
            checks.append(CheckDetail(name="identifiability_sets", passed=False, score=0.0, weight=2.0, message="Must supply lists identifiable_params and non_identifiable_params"))
        else:
            pred_id = {str(x).strip().lower() for x in pred_id_raw}
            pred_non = {str(x).strip().lower() for x in pred_non_raw}
            ok_id = pred_id == gold_id
            ok_non = pred_non == gold_non
            checks.append(
                CheckDetail(
                    name="identifiable_params",
                    passed=ok_id,
                    score=1.0 if ok_id else 0.0,
                    weight=2.0,
                    message=f"identifiable={sorted(pred_id)} vs gold={sorted(gold_id)}",
                )
            )
            checks.append(
                CheckDetail(
                    name="non_identifiable_params",
                    passed=ok_non,
                    score=1.0 if ok_non else 0.0,
                    weight=2.0,
                    message=f"non_identifiable={sorted(pred_non)} vs gold={sorted(gold_non)}",
                )
            )
        if "values" in gold and isinstance(gold["values"], dict):
            pred_vals = answer.get("values", {})
            abs_tols = gold.get("abs_tol", {})
            rel_tols = gold.get("rel_tol", {})
            default_rel = float(gold.get("default_rel_tol", 0.05))
            default_abs = float(gold.get("default_abs_tol", 1e-5))
            if not isinstance(pred_vals, dict):
                checks.append(CheckDetail(name="identifiable_values", passed=False, score=0.0, weight=1.5, message="answer.values must be a dict"))
            else:
                for k, gnum in gold["values"].items():
                    pnum = pred_vals.get(k)
                    if not _is_finite_number(pnum):
                        checks.append(CheckDetail(name=f"num:{k}", passed=False, score=0.0, message=f"Missing/non-finite numeric value for '{k}'"))
                        continue
                    g_f, p_f = float(gnum), float(pnum)
                    tol = max(float(abs_tols.get(k, default_abs)), abs(g_f) * float(rel_tols.get(k, default_rel)))
                    diff = abs(p_f - g_f)
                    ok = diff <= tol
                    checks.append(CheckDetail(name=f"num:{k}", passed=ok, score=1.0 if ok else 0.0, message=f"{k}: got {p_f:.6g}, gold {g_f:.6g}, diff={diff:.4g} {'<=' if ok else '>'} tol={tol:.4g}"))
                if "invariants" in gold and isinstance(gold["invariants"], list):
                    inv_checks, inv_viols = _check_conservation_invariants(pred_vals, gold["invariants"])
                    checks.extend(inv_checks)
                    conservation_violations.extend(inv_viols)
        if "label" in gold:
            pred_label = answer.get("label")
            ok = isinstance(pred_label, str) and pred_label.strip().lower() == str(gold["label"]).strip().lower()
            checks.append(CheckDetail(name="summary_label", passed=ok, score=1.0 if ok else 0.0, message=f"Label '{pred_label}' vs gold '{gold['label']}'"))

    elif ttype == "claim_scope_audit":
        pass  # graded via claim_scope + rationale substance + text rules below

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

    # Text / anti-overclaim checks: substance & required terms check rationale; overclaims scan ALL string leaves!
    default_min_chars = 25 if ttype in {"claim_scope_audit", "identifiability_audit"} else 0
    min_chars = int(gold.get("min_rationale_chars", default_min_chars))
    rat_only = str(answer.get("rationale", "")) if isinstance(answer.get("rationale"), str) else ""
    free_text = _collect_free_text(answer)
    t_checks, t_viols = _check_text_rules(
        rationale=rat_only,
        all_text=free_text,
        must_include=gold.get("text_must"),
        must_mode=str(gold.get("text_must_mode", "all")),
        forbid_patterns=gold.get("forbid"),
        min_rationale_chars=min_chars,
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
        suite_version=suite.get("version", "0.2.0"),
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
