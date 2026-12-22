"""Fixed-denominator paired-form scoring. No candidate-selected task weights."""

import json
import math
import random
from collections import defaultdict
from statistics import fmean

from . import FORMS, TIERS, catalog, engine_for

WEIGHTS = dict(
    prediction=25,
    causality=15,
    generalization=15,
    discovery=15,
    calibration=10,
    planning=10,
    reproducibility=5,
    efficiency=5,
)
CORE = set(WEIGHTS) - {"calibration", "reproducibility", "efficiency"}


METRICS = {
    "blackbox": ("prediction", "generalization", "causality", "efficiency"),
    "future": ("prediction", "generalization"),
    "wholehuman": ("prediction", "generalization", "planning"),
    "causal": ("causality", "prediction"),
    "population": ("prediction", "generalization", "planning"),
    "marathon": ("prediction", "discovery", "planning", "efficiency"),
    "replication": ("discovery", "generalization"),
    "unknowns": ("discovery", "planning"),
    "multimodal": ("prediction", "generalization"),
    "theory": ("prediction", "generalization", "discovery", "efficiency"),
}


def _balance():
    """Iterative proportional fitting with structural zeros for inapplicable skills."""
    columns = {k: w for k, w in WEIGHTS.items() if k in CORE or k == "efficiency"}
    matrix = {s: {k: 1.0 for k in axes} for s, axes in METRICS.items()}
    target = sum(columns.values()) / len(matrix)
    for _ in range(1000):
        for row in matrix.values():
            scale = target / sum(row.values())
            for k in row:
                row[k] *= scale
        for k, weight in columns.items():
            scale = weight / sum(r.get(k, 0.0) for r in matrix.values())
            for row in matrix.values():
                if k in row:
                    row[k] *= scale
        if max(abs(sum(r.values()) - target) for r in matrix.values()) < 1e-10:
            return matrix
    raise RuntimeError("Unbalanceable metric matrix")


POINTS = _balance()


def bounded(value, depth=0):
    if depth > 20:
        return False
    if isinstance(value, dict):
        return all(isinstance(k, str) and bounded(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return all(bounded(v, depth + 1) for v in value)
    return (
        value is None
        or isinstance(value, (str, bool))
        or (type(value) in (float, int) and abs(value) <= 1e100)
    )


def unit(x):
    return type(x) in (float, int) and 0 <= x <= 1 and math.isfinite(x)


def check_metrics(metrics, expected=None):
    if (
        not isinstance(metrics, dict)
        or not set(metrics) & CORE
        or set(metrics) - (CORE | {"efficiency"})
        or (expected is not None and set(metrics) != set(expected))
        or not all(unit(x) for x in metrics.values())
    ):
        raise ValueError("Invalid or inconsistent evaluator outputs")
    return metrics


def assess(case, entry):
    """Confidence is a probability of passing, independent of the submitted model."""
    engine = engine_for(case["suite"], case.get("stress", False))
    expected = case["metrics"]
    row = {k: case[k] for k in ("id", "suite", "tier", "form")}
    baseline = engine.evaluate(case["public"], case["private"], case["private"]["baseline"])
    row["naive"] = check_metrics(baseline, expected)
    row.update(
        status="missing" if entry is None else "invalid",
        quality=0.0,
        passed=False,
        metrics={k: 0.0 for k in expected},
        calibration=0.0,
        confidence=None,
    )
    if not isinstance(entry, dict) or not isinstance(entry.get("answer"), dict):
        return row
    try:
        if not bounded(entry) or len(json.dumps(entry)) > 1_000_000:
            return row
        metrics = engine.evaluate(case["public"], case["private"], entry["answer"])
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError, RecursionError):
        return row
    except Exception:
        row["status"] = "evaluator_error"
        return row
    try:
        check_metrics(metrics, expected)
    except ValueError:
        row["status"] = "evaluator_error"
        return row
    skills = [metrics[k] for k in sorted(metrics) if k in CORE]
    quality = fmean(skills)
    passed = quality >= 0.8 and min(skills) >= 0.6
    confidence = entry.get("confidence")
    row.update(
        status="ok" if unit(confidence) else "invalid_confidence",
        quality=quality,
        passed=passed,
        metrics=metrics,
    )
    if unit(confidence):
        row.update(confidence=confidence, calibration=1 - (confidence - int(passed)) ** 2)
    return row


def breakdown(rows):
    return dict(
        n=len(rows),
        passed=sum(r["passed"] for r in rows),
        valid=sum(r["status"] == "ok" for r in rows),
        missing=sum(r["status"] == "missing" for r in rows),
        mean_quality=fmean(r["quality"] for r in rows),
    )


def _axes(groups, repeat):
    # Compare suite means on exactly the same instances. A lucky single choice
    # by the naive policy cannot erase a whole form of planning evidence.
    axes = defaultdict(float)
    mean_skill = []
    for suite, group in groups.items():
        skill = []
        for metric, points in POINTS[suite].items():
            raw = fmean(r["metrics"][metric] for r in group)
            null = fmean(r["naive"][metric] for r in group)
            relative = max(0.0, (raw - null) / (1 - null)) if null < 1 else 0.0
            axes[metric] += relative * points / WEIGHTS[metric]
            if metric in CORE:
                skill.append(relative)
        mean_skill.append(fmean(skill))
    strength = fmean(mean_skill)
    axes["calibration"] = fmean(r["calibration"] for g in groups.values() for r in g) * strength
    axes["reproducibility"] = fmean(repeat) * strength
    return {k: min(1.0, v) for k, v in axes.items()}


def _repeat(a, b):
    # Harmonic mean falls with imbalance at fixed average. It is monotone
    # in either score and gives no credit for two identical failures.
    x, y = a["quality"], b["quality"]
    return 2 * x * y / (x + y) if x + y else 0.0


def _confidence(rows):
    covered = [r for r in rows if r["confidence"] is not None]
    total = len(covered)
    pos = sum(int(r["passed"]) for r in covered)
    neg = total - pos
    # Tied pairs contribute half a win. Degenerate outcomes have no defined AUC.
    result = {"base_rate_brier": None, "brier_skill": None, "confidence_auc": None}
    if pos and neg:
        base = pos * neg / (total * total)
        error = fmean((r["confidence"] - int(r["passed"])) ** 2 for r in covered)
        wins = sum(
            (a["confidence"] > b["confidence"]) + 0.5 * (a["confidence"] == b["confidence"])
            for a in covered
            if a["passed"]
            for b in covered
            if not b["passed"]
        )
        result.update(base_rate_brier=base, brier_skill=1 - error / base, confidence_auc=wins / (pos * neg))
    return result


def summarize(rows, *, bootstrap=0, mode="diagnostic"):
    """Aggregate trusted evaluator outputs, never participant-supplied row objects."""
    if not rows:
        raise ValueError("Empty evaluation")
    slots = {x["id"]: x for x in catalog()}
    pairs = defaultdict(dict)
    groups = defaultdict(list)
    by_metric = defaultdict(lambda: defaultdict(list))
    for row in rows:
        form, suite = row["form"], row["suite"]
        slot = slots.get(row["id"])
        if (
            not slot
            or slot["suite"] != suite
            or slot["tier"] != row["tier"]
            or set(row["metrics"]) != set(METRICS[suite])
        ):
            raise ValueError("Row does not match catalog")
        pair = pairs[row["id"]]
        if form not in FORMS or form in pair:
            raise ValueError("Duplicate or unknown form")
        pair[form] = row
        groups[suite].append(row)
        for metric, value in row["metrics"].items():
            by_metric[metric][suite].append(value)
        by_metric["calibration"][suite].append(row["calibration"])
    gaps = []
    for pair in pairs.values():
        if set(pair) == set(FORMS):
            a, b = pair.values()
            gap = abs(a["quality"] - b["quality"])
            gaps.append(gap)
            by_metric["reproducibility"][a["suite"]].append(_repeat(a, b))
    # Raw metrics are always visible, even when only a subset was administered.
    axes = {m: fmean(fmean(vals) for vals in buckets.values()) for m, buckets in by_metric.items()}
    complete = (
        set(pairs) == set(slots)
        and all(len(p) == len(FORMS) for p in pairs.values())
        and set(axes) == set(WEIGHTS)
    )
    overall = breakdown(rows)
    summary = dict(
        overall,
        slots=len(pairs),
        full_design=complete,
        raw_dimensions=axes,
        dimensions=None,
        by_suite={s: breakdown(group) for s, group in groups.items()},
        by_tier={
            t: breakdown([r for r in rows if r["tier"] == t])
            for t in TIERS
            if any(r["tier"] == t for r in rows)
        },
    )
    summary["mean_absolute_form_gap"] = fmean(gaps) if gaps else None
    summary["axis_suite_counts"] = {k: len(v) for k, v in by_metric.items()}
    summary["by_form"] = {
        f: breakdown([r for r in rows if r["form"] == f])
        for f in FORMS
        if any(r["form"] == f for r in rows)
    }
    calibrated = [r for r in rows if r["confidence"] is not None]
    summary.update(_confidence(rows))
    summary["confidence_count"] = len(calibrated)
    summary["penalized_brier"] = fmean(1 - r["calibration"] for r in rows)
    summary["reported_brier"] = (
        fmean((r["confidence"] - int(r["passed"])) ** 2 for r in calibrated) if calibrated else None
    )
    bins = []
    for i in range(10):
        block = [r for r in calibrated if min(9, int(10 * r["confidence"])) == i]
        if block:
            bins.append(
                dict(
                    bin=i,
                    n=len(block),
                    confidence=fmean(r["confidence"] for r in block),
                    fraction_passed=fmean(r["passed"] for r in block),
                )
            )
    summary["reliability"] = bins
    summary["composite_100"] = None
    summary["gates"] = {}
    if complete:
        axes = _axes(groups, [v for values in by_metric["reproducibility"].values() for v in values])
        summary["dimensions"] = axes
        summary["composite_100"] = sum(axes[k] * weight for k, weight in WEIGHTS.items())
        summary["near_saturated_baselines"] = [
            [suite, k]
            for suite, g in groups.items()
            for k in METRICS[suite]
            if fmean(r["naive"][k] for r in g) > 0.90
        ]
        summary["gates"] = {
            "blind": mode == "blind",
            "baseline_headroom": not summary["near_saturated_baselines"],
            "core_floor": min(axes[m] for m in CORE) >= 0.65,
            "efficiency": axes["efficiency"] >= 0.40,
            "complete_valid_submission": overall["valid"] == len(rows),
            "pass_rate": overall["passed"] >= 0.6 * len(rows),
            "generalization": axes["generalization"] >= 0.70,
            "calibration": summary["penalized_brier"] <= 0.20 and axes["calibration"] >= 0.60,
            "confidence_resolution": (
                len(rows) - overall["passed"] < 10
                or (
                    summary["confidence_auc"] is not None
                    and summary["confidence_auc"] >= 0.65
                    and summary["brier_skill"] > 0
                )
            ),
            "paired_quality": axes["reproducibility"] >= 0.60,
            "suite_floor": all(g["passed"] >= 0.30 * g["n"] for g in summary["by_suite"].values()),
            "tier_floor": all(g["passed"] >= 0.40 * g["n"] for g in summary["by_tier"].values()),
        }
    if bootstrap and complete:
        summary["intervals_90"] = intervals(pairs, bootstrap)
    if complete:
        bounds = summary.get("intervals_90", {})
        summary["gates"]["stable"] = (
            bootstrap >= 500
            and bounds["composite_100"][0] >= 80
            and bounds["pass_rate"][0] >= 0.60
            and bounds["suite_min_pass"][0] >= 0.30
            and bounds["tier_min_pass"][0] >= 0.40
        )
    summary["meets_internal_standard"] = bool(
        complete and summary["composite_100"] >= 80 and all(summary["gates"].values())
    )
    summary["understanding"] = (
        fmean(axes[k] for k in ("prediction", "causality", "generalization")) if complete else None
    )
    summary["discovery"] = (
        fmean(axes[k] for k in ("discovery", "planning", "reproducibility")) if complete else None
    )
    return summary


def intervals(pairs, samples):
    """Paired slot bootstrap within each suite and tier. Descriptive, not IID evidence."""
    strata = defaultdict(list)
    for key in sorted(pairs):
        pair = pairs[key]
        strata[(pair["A"]["suite"], pair["A"]["tier"])].append(tuple(pair.values()))
    rng = random.Random(2917)
    draws = defaultdict(list)
    for _ in range(samples):
        groups = defaultdict(list)
        repeat, passes = [], []
        for (suite, tier), block in strata.items():
            for a, b in rng.choices(block, k=len(block)):
                repeat.append(_repeat(a, b))
                groups[suite].extend((a, b))
                passes.extend((int(a["passed"]), int(b["passed"])))
        means = _axes(groups, repeat)
        draws["composite_100"].append(sum(WEIGHTS[k] * v for k, v in means.items()))
        draws["pass_rate"].append(fmean(passes))
        draws["suite_min_pass"].append(min(fmean(r["passed"] for r in g) for g in groups.values()))
        draws["tier_min_pass"].append(
            min(fmean(r["passed"] for g in groups.values() for r in g if r["tier"] == t) for t in TIERS)
        )
        for key, value in means.items():
            draws[key].append(value)
    return {k: [sorted(v)[int(q * (samples - 1))] for q in (0.05, 0.95)] for k, v in draws.items()}
