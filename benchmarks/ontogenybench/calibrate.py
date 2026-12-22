"""Run paired, whole-answer live-grader trials on independent synthetic fixtures."""

from __future__ import annotations

import json
from fractions import Fraction as F

import compute_gold as cg
import fixtures
import replay
from checks import invariants, tolerances
from contracts import EXPLANATIONS, FORBID, SCOPES, TASKS

from biotwinbench.grader import grade_task


def assessment(n, p, t, values):
    family, kind, scope, _, _ = TASKS[n]
    default, tol = tolerances(n, values)
    a, b, _ = EXPLANATIONS[n]
    gold = dict(
        values=values,
        default_abs_tol=default,
        default_rel_tol=0,
        abs_tol=tol,
        rel_tol={k: 0 for k in tol},
        claim_scope=SCOPES[scope],
        invariants=invariants(n, p, t, values),
        min_rationale_chars=60,
        text_must_mode="all",
        text_must=[a, b, {"S": "synthetic", "M": "model", "H": "individual"}[scope]],
        forbid=FORBID,
    )
    if n == 19:
        gold.update(cg.PARTITION)
    return dict(id=f"ont_{n:02}", family=family, task_type=kind, gold=gold)


def answer(n, task, values):
    return dict(
        values=values,
        claim_scope=task["gold"]["claim_scope"],
        rationale=EXPLANATIONS[n][2],
        **(cg.PARTITION if n == 19 else {}),
    )


PROBES = {
    5: "doubling without arrest",
    6: "one wave, omitting the late input",
    11: "independent choices across tissues",
    18: "average offspring law",
    23: "onset as birth",
    24: "phase-blind reciprocal pooling",
}


def shortcut(n, p, t, oracle):
    # Give the shortcut the correct unrelated outputs and metadata.
    result = oracle.copy()
    if n == 5:
        result.update(replay.tree(dict(p, arrest=[0] * 5), t))
    if n == 6:
        fit = replay.fit(p, t, shortcut=True)
        result.update({k: v for k, v in fit.items() if k.startswith(("eight_", "morula_"))})
    if n == 11:
        result.update(cov=0.0, EXY=oracle["EX"] * oracle["EY"])
    if n == 18:
        laws = [tuple(sum(F(x[k]) for x in t["offspring"]) / 16 for k in "pqr")] * 8
        for arm in ("early", "late"):
            replay.add(result, arm, **{k: float(v) for k, v in replay.tips(laws).items()})
    if n == 23:
        result.update(
            in_labor=0.0,
            median_birth=oracle["median_onset"],
            window=oracle["onset266"] - oracle["onset252"],
        )
        for day in (252, 266, 280):
            result[f"birth{day}"] = oracle[f"onset{day}"]
    if n == 24:
        for key in (
            "I",
            "day210_mass_g_eq",
            "day266_mass_g_eq",
            "birth266",
            "P",
            "onset_free",
            "in_labor",
            "median_birth",
            "N",
            "mean",
        ):
            result["ba_" + key] = oracle["ab_" + key]
        result["delta_mean"] = 0.0
    return result


def measure(trials=50):
    assert trials >= 50
    report = {}
    for n in fixtures.CALIBRATED:
        oracle_hits = shortcut_hits = 0
        rejected = []
        for i in range(2 * trials):
            # A required event must exist before either solver is scored.
            p, t = fixtures.case_inputs(n, f"calibration/{i}")
            try:
                values = cg.solve(n, (p, t))
            except ValueError as exc:
                if n != 5 or str(exc) != "required crossing missing":
                    raise
                rejected.append(i)
                continue
            task = assessment(n, p, t, values)
            oracle = replay.solve(n, (p, t))
            guess = shortcut(n, p, t, oracle)
            oracle_hits += grade_task(task, answer(n, task, oracle)).passed
            shortcut_hits += grade_task(task, answer(n, task, guess)).passed
            if i + 1 - len(rejected) == trials:
                break
        else:
            raise ValueError(f"insufficient valid trials for task {n}")
        rates = dict(
            trials=trials,
            rejected_missing_crossing=rejected,
            oracle_passes=oracle_hits,
            shortcut_passes=shortcut_hits,
            oracle_rate=oracle_hits / trials,
            shortcut_rate=shortcut_hits / trials,
            shortcut=PROBES[n],
        )
        assert oracle_hits / trials >= 0.95 and shortcut_hits / trials <= 0.02, (n, rates)
        report[task["id"]] = rates
    return report


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
