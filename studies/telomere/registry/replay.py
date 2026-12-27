"""Score every compatible aggregate table. This script does not read individual records."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_registry import (
    combine,
    complete,
    conditional_tail,
    counts,
    first_change,
    loss,
    rates,
    restore,
)

ROOT = Path(__file__).resolve().parent
if not (ROOT / "PLAN.md").exists():
    ROOT = ROOT / "studies/telomere/registry"
PLAN = "f767f62722438ab66d53630695e18725ccc0003de8e5628249596f69b98d2164"
INPUT = "447da0acbb502470a840fe345c43cf3c09eb5f40dbdb82154806ca61563e50e3"


def read():
    for name, h in [("PLAN.md", PLAN), ("counts.json", INPUT)]:
        if sha256((ROOT / name).read_bytes()).hexdigest() != h:
            raise ValueError(name)
    d = json.loads((ROOT / "counts.json").read_text())
    s = d["zhang"]
    cm, dm, cd = [
        np.array(s[k])
        for k in ["cohort_by_marker", "diagnosis_by_marker", "cohort_by_diagnosis_size"]
    ]
    return cm, dm, cd, {k: counts(v) for k, v in d["newton"].items()}


def bounds(a):
    return [float(np.min(a)), float(np.max(a))]


def skill(full, base):
    return 100 * (1 - full / base)


def boot(rng, a):
    size = a[:, 0].sum()
    e = a[:, 1]
    v = rng.multinomial(
        size, np.column_stack([a[:, 0] - e, e]).ravel() / size, size=20000
    ).reshape(-1, 2, 2)
    v[:, :, 0] += v[:, :, 1]
    return v


def flat(a):
    return a.reshape(*a.shape[:-3], 4, 2)


def mse_optimal(d):
    return loss(d, d[..., 1] / d[..., 0])


def fit_pair(train, test, rng):
    x = train.sum(1)
    y = test.sum(1)
    a, b = x[0], y[0]
    p = rates(a)
    if p[0] <= p[1]:
        raise ValueError("swap direction")
    base = rates(a.sum(0))
    dx = train.sum(2)
    dy = test.sum(2)
    u, v = boot(rng, a), boot(rng, b)
    r = skill(loss(v, rates(u)), loss(v, rates(u.sum(1))[:, None]))
    result = {
        "n": int(b[:, 0].sum()),
        "events": int(b[:, 1].sum()),
        "prediction": p.tolist(),
        "control": base,
        "bootstrap_ci": np.quantile(r, [0.025, 0.975]).tolist(),
        "swaps": first_change(b, p, base, True),
        "extra_events": first_change(b, p, base, False),
        "conditional_p": bounds(conditional_tail(test)),
    }
    for log, label in [(False, "brier"), (True, "log")]:
        control = loss(b, base, log)
        tel = loss(b, p, log)
        refit = loss(dy, rates(dx), log)
        joint = loss(flat(test), rates(flat(train)), log)
        result[label] = {
            "constant": control,
            "telomere": tel,
            "diagnosis": bounds(refit),
            "joint": bounds(joint),
            "over_constant": skill(tel, control),
            "over_diagnosis": bounds(skill(tel, refit)),
            "joint_over_diagnosis": bounds(skill(joint, refit)),
            "joint_over_marker": bounds(skill(joint, tel)),
        }
    result["oracle"] = {
        "constant": mse_optimal(b.sum(0, keepdims=True)),
        "diagnosis": bounds(mse_optimal(dy)),
        "over_best_diagnosis": bounds(
            skill(result["brier"]["telomere"], mse_optimal(dy))
        ),
    }
    result["pass"] = bool(
        min(
            result["brier"]["over_diagnosis"][0],
            result["brier"]["joint_over_diagnosis"][0],
            result["bootstrap_ci"][0],
        )
        > 0
        and result["conditional_p"][1] < 0.05
    )
    return result


def interaction(data):
    """Compare recorded event proportions. Exposure is only known after the start."""
    train, test = data
    a, b = flat(train), flat(test)
    design = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0]])
    beta = np.linalg.solve(design.T @ (a[:, 0, None] * design), design.T @ a[:, 1])
    additive = np.clip(design @ beta, 0, 1)

    def gap(t):
        return np.diff(np.diff(t[:, :, 1] / t[:, :, 0], axis=1), axis=0).item()

    return {
        "raw_gaps": [gap(t) for t in data],
        "additive": loss(b, additive),
        "separate": loss(b, rates(a)),
        "separate_mle": loss(b, a[:, 1] / a[:, 0]),
        "marker_only": loss(test.sum(0), rates(train.sum(0))),
        "exposure_only": loss(test.sum(1), rates(train.sum(1))),
    }


def external(train, other):
    p = rates(train)
    c = rates(train.sum(0))
    a = other.sum(0)
    base = loss(a, c)
    err = loss(a, p)
    return {
        "total": int(a[:, 0].sum()),
        "events": int(a[:, 1].sum()),
        "marker": err,
        "constant": base,
        "gain": skill(err, base),
        "best_constant": mse_optimal(a.sum(0, keepdims=True)),
    }


def solve():
    from studies.telomere.registry.examples import examples, shape

    if (
        sha256((ROOT / "SHAPE.md").read_bytes()).hexdigest()
        != "aeb62e0968563538738395cd2d160516f0295a274c0e1babb829ee5a2b6cdee9"
    ):
        raise ValueError("shape plan")
    from studies.telomere.registry.margins import order, prevalence, refine
    from studies.telomere.registry.shared import evaluate

    if (
        sha256((ROOT / "MARGINS.md").read_bytes()).hexdigest()
        != "dcc4629bf3c5950cceb96501c793fa688f6c3c78dbd34d788ea677fe49a4c56f"
    ):
        raise ValueError("margins plan")
    if (
        sha256((ROOT / "SHARED.md").read_bytes()).hexdigest()
        != "25fea705a56cbd9ea568bd62deb7302fbac4eca9079a06dc51ce0f09e39cfca5"
    ):
        raise ValueError("shared plan")
    cm, dm, cd, ipf = read()
    blocks = [complete(a, b, c) for a, b, c in zip(cm, dm, cd, strict=True)]
    free = combine(*blocks)
    t = restore(free, cm.sum(0), dm.sum(0), cd.sum(0))
    rng = np.random.default_rng(4501)
    ans = {
        "plan": PLAN,
        "counts": INPUT,
        "blocks": list(map(len, blocks)),
        "tables": len(blocks[0]) * len(blocks[1]),
        "collapsed": len(free),
    }
    ans["shared"] = evaluate(
        t,
        ipf,
        [restore(f, a, b, c) for f, a, b, c in zip(blocks, cm, dm, cd, strict=True)],
    )
    ans["audit"] = {
        "prevalence": prevalence(cm, dm, cd),
        "order": order(cm, dm, cd),
        "refine": refine(t[:, 1]),
    }
    from studies.telomere.registry.scans import evaluate as scan_results

    ans["scans"] = scan_results(cm, dm, cd, ipf)
    ans["shape"] = shape(t)
    ans["example"] = examples(t)
    for i, key in enumerate(["replication", "discovery"]):
        ans[key] = fit_pair(t[:, i], t[:, 1 - i], rng)
        ans[key]["exposure_check"] = interaction(
            cm[:, [i, 1 - i]].transpose(1, 0, 2, 3)
        )
        ans[key]["other_endpoints"] = {
            k: external(cm[:, i].sum(0), v) for k, v in ipf.items()
        }
    return json.loads(
        json.dumps(ans, allow_nan=False),
        parse_float=lambda a: float(f"{float(a):.10g}"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--print", action="store_true")
    args = p.parse_args()
    z = solve()
    if args.print:
        print(json.dumps(z, indent=2))
    elif z != json.loads((ROOT / "results.json").read_text()):
        raise SystemExit("score mismatch")
    else:
        print("All compatible tables, scores and uncertainty checks reproduced.")
