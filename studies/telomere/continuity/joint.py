"""Aggregate endpoints with independent within-population bootstrap samples."""

import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_continuity as m

from . import sources
from .replay import HERE, normalize

PLAN = "74f36fa1dcd40b30d0fb67205a90a198ece197b3ff1adabd7bf82e7c6f390fa7"


def controls(p):
    x = np.column_stack([p.age, p.cognition[:, 0], p.stage[:, 0]])
    t = p.length[:, 0]
    ok = (
        (p.diagnosis != "control")
        & np.isfinite(x).all(1)
        & np.isfinite(t)
        & np.isfinite(p.cognition[:, 3])
    )
    tr = p.diagnosis[ok] == "PD"
    a = x[ok]
    errors = m.applied_losses(
        a,
        t[ok],
        p.cognition[ok, 3] == 2,
        tr,
        ~tr,
        controls={
            "source_prevalence": a[:, :0],
            "age": a[:, :1],
            "age_cognition": a[:, :2],
            "age_motor": a[:, [0, 2]],
        },
    )
    linked = errors.pop("linked")
    return {
        k: {"base": v[0], "linked": linked[0], **m.relative(v, linked)}
        for k, v in errors.items()
    }


def study(t, groups, seed):
    valid = np.isfinite(t[:, :2]).all(1)
    t = t[valid]
    f = groups[valid] if groups is not None else np.arange(len(t))
    group, ix = np.unique(f, return_inverse=True)
    weights = m.samples(len(group), 2000, seed)[:, ix]
    r, p = m.from_history(t[:, :2], weights)
    ok = np.isfinite(t[:, 2])
    err = {k: m.loss(t[ok, 2], v[..., ok], weights[:, ok]) for k, v in p.items()}
    predicted = err.pop("two")
    adjusted = err.pop("centered")
    comparisons = {f"history_vs_{k}": 100 * (1 - predicted / z) for k, z in err.items()}
    comparisons["centered_vs_one"] = 100 * (1 - adjusted / err["one"])
    fitted = m.family_errors(t[ok], f[ok], 2000, seed + 1)
    comparisons.update(
        {
            f"pooled_vs_{k}": 100 * (1 - fitted["pooled"] / fitted[k])
            for k in ["first", "latest", "both", "quadratic"]
        }
    )
    comparisons["pooled_vs_better_single"] = 100 * (
        1 - fitted["pooled"] / np.minimum(fitted["first"], fitted["latest"])
    )
    return {
        "histories": len(t),
        "complete": int(ok.sum()),
        "repeatability": r[0, 0],
    }, comparisons


def summarize(draws):
    return {
        k: {"gain": v[0], "interval": np.quantile(v[1:], [0.025, 0.975]).tolist()}
        for k, v in draws.items()
    }


def build(root):
    if sha256((HERE / "JOINT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Joint plan changed")
    p = sources.sweden(root)
    datasets = {
        "swedish": (p.length[p.diagnosis == "PD", :3], None),
        "maternal": (sources.maternal(root)[0], None),
        "prague": (sources.prague(root)[:, :3], None),
        "bee": (sources.bee(root, True), None),
        "satsa": sources.twins(root, True),
    }
    results = {"plan": PLAN, "transfer": controls(p)}
    all_scores = []
    for i, (name, args) in enumerate(datasets.items()):
        summary, draws = study(*args, seed=9422 + 10 * i)
        results[name] = {**summary, **summarize(draws)}
        all_scores.append(draws)
    for n, key in [(3, "short_blood"), (5, "all_panels")]:
        results[key] = summarize(
            {k: np.mean([s[k] for s in all_scores[:n]], axis=0) for k in all_scores[0]}
        )
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = sources.verify(
        args.folder, False, sources.FILES | sources.EXTRA | sources.PRAGUE
    )
    output = (
        json.dumps(normalize(build(root)), allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    )
    if args.check:
        if output != (HERE / "joint.json").read_text():
            raise SystemExit("Joint results changed")
        print("Cross-study and history-only analyses reproduced")
    else:
        print(output, end="")
