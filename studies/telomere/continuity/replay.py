"""Rebuild an aggregate-only forecast comparison from published supplements."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_continuity as m

from . import sources

HERE = Path(__file__).resolve().parent
PLAN = "72f5a9547042264ef798414d9e1560835b416899bff6e201702cce816bf6c62d"


def panel(t, age=None, steps=1):
    ok = np.isfinite(t).all(axis=1)
    data = t[ok]
    with_two = np.isfinite(t[:, :2]).all(1)
    latest = t[with_two, 1]
    result = m.continuous(data, age=age[ok] if age is not None else None, steps=steps)
    result["pairs"] = int(with_two.sum())
    result["missing"] = int(with_two.sum() - ok.sum())
    result["earlier_mean_returners"] = data[:, 1].mean()
    if not ok[with_two].all():
        result["earlier_mean_missing"] = latest[~ok[with_two]].mean()
    if age is None:
        result["swap"] = m.mismatch(data)
    return result


def function(p):
    # Condition on the final diagnosis, but never use it in a fitted equation.
    pd = p.diagnosis == "PD"
    t, c, h = p.length, p.cognition, p.stage
    baseline = np.column_stack([p.age, c[:, 0], h[:, 0]])
    eligible = pd & np.isfinite(baseline).all(1) & np.isfinite(t[:, 0])
    observed = eligible & np.isfinite(c[:, 3])
    month12 = np.column_stack([baseline, c[:, 1], h[:, 1]])
    landmark = (
        observed & (c[:, 1] < 2) & np.isfinite(month12).all(1) & np.isfinite(t[:, 1])
    )
    motor = eligible & np.isfinite(h[:, 2])
    status = c[:, 3] == 2

    def test(mask, target=status, history=baseline, marker=t[:, 0]):
        return m.binary(history[mask], marker[mask], target[mask])

    return {
        "flag": test(eligible, target=p.event),
        "observed": test(observed),
        "motor": test(motor, target=h[:, 2] >= 3),
        "landmark": test(
            landmark, history=month12, marker=m.pooled_state(t[:, 0], t[:, 1])
        ),
        "mean_difference_baseline_length": t[observed & status, 0].mean()
        - t[observed & ~status, 0].mean(),
        "missing_flag_no": int((eligible & ~observed & (p.event == 0)).sum()),
    }


def build(root):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Analysis choices changed")
    p = sources.sweden(root)
    a, subset = sources.maternal(root)
    pd = p.diagnosis == "PD"
    t = p.length[pd, :3]
    return {
        "plan": PLAN,
        "bootstrap": 2000,
        "swedish": panel(t),
        "maternal": panel(a),
        "sensitivities": {
            "age": panel(t, p.age[pd]),
            "year3": panel(p.length[pd][:, [0, 1, 3]], steps=2),
            "year5": panel(p.length[pd][:, [0, 1, 5]], steps=4),
            "no_gdm": panel(a[subset]),
        },
        "function": function(p),
    }


def normalize(obj):
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 6)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (
        json.dumps(
            normalize(build(sources.verify(args.folder, args.fetch))),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if args.check:
        if output != (HERE / "results.json").read_text():
            raise SystemExit("Aggregate mismatch")
        print("Held-person forecasts and refitted intervals reproduced")
    else:
        print(output, end="")
