"""Test a whole class of length-only measurement models against held-out reads."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .evaluate import ROOT, clean
from .sources import LABELS, others, read

LOCK = "8df18319efe8445a63effcb30b8ea7c9e0847da83964076f6c21bdf7c6b8aead"
SEED = 190712
ALPHA = 0.05 / 4


def cdfs(group):
    ticks = np.unique(np.concatenate(group))
    return np.vstack(
        [
            np.zeros(len(group)),
            np.asarray(
                [np.searchsorted(x, ticks, side="right") / len(x) for x in group]
            ).T,
        ]
    )


def choose(x, y, s):
    """Cutting planes. Add constraints until the largest empirical gap is covered."""
    k = len(y)
    if k < 5:
        raise ValueError("Insufficient ends")
    grid = [0]
    obj = np.r_[0.5 * s - y, 0.5 * s + y, 1]
    eq = np.zeros((2, 2 * k + 1))
    eq[0, :k] = 1
    eq[1, k : 2 * k] = 1
    for _ in range(300):
        a = np.column_stack([x[grid], -x[grid], -np.ones(len(grid))])
        fit = linprog(
            obj,
            A_ub=a,
            b_ub=np.zeros(len(grid)),
            A_eq=eq,
            b_eq=np.ones(2),
            bounds=[(0, 0.2)] * (2 * k) + [(0.0, 1.0)],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if not fit.success:
            raise ValueError(fit.message)
        w = fit.x[:k] - fit.x[k : 2 * k]
        gap = x @ w
        j = np.argmax(gap)
        if gap[j] <= fit.x[-1] + 1e-8:
            return w
        if j in grid:
            raise ValueError("LP stalled")
        grid.append(int(j))
    raise ValueError("Failed to separate")


def split(x, rng):
    p = rng.permutation(x)
    return np.sort(p[: len(x) // 2]), np.sort(p[len(x) // 2 :])


def test_one(past, later, c, rng):
    mask = [
        i
        for i, (a, b) in enumerate(zip(past, later, strict=True))
        if min(len(a), len(b)) >= 20
    ]
    a, x = zip(*(split(past[i], rng) for i in mask), strict=True)
    b, y = zip(*(split(later[i], rng) for i in mask), strict=True)
    if c is None:
        c = float(np.quantile(np.concatenate(b), 0.25))
    scale = 1 / np.array(list(map(len, x))) + 1 / np.array(list(map(len, y)))
    features = cdfs(a)
    target = np.array([(v < c).mean() for v in b])
    w = choose(features, target, np.sqrt(scale))
    observed = float(w @ np.array([(v < c).mean() for v in y]))
    ceiling = float(np.max(cdfs(x) @ w))
    return {
        "n": len(w),
        "cutoff": c,
        "train_gap": float(w @ target - np.max(features @ w)),
        "observed": observed,
        "ceiling": ceiling,
        "gap": observed - ceiling,
        "scale": float(scale @ w**2),
        "weights": {
            LABELS[i]: float(z) for i, z in zip(mask, w, strict=True) if abs(z) > 1e-8
        },
    }


def assess(pairs, c, seed):
    rng = np.random.default_rng(seed)
    records = [test_one(a, b, c, rng) for a, b in pairs]
    scale = sum(z["scale"] for z in records) / len(records) ** 2
    diff = float(np.mean([z["gap"] for z in records]))
    radius = np.sqrt(np.log(1 / ALPHA) * scale / 2)
    return {
        "gap": diff,
        "radius": radius,
        "lower": diff - radius,
        "effect_limit": (max(diff, 0) / radius) ** 2,
        "records": records,
    }


def run(data, hg, donors):
    if sha256((ROOT / "LIMIT.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Plan changed")
    out = {}
    for name, pairs, c in [
        ("near", [(data[3], data[4])], 1000),
        ("far", [(data[3], data[5])], 1000),
        ("repeat", hg, None),
        ("donors", donors, None),
    ]:
        v = assess(pairs, c, SEED)
        checks = [assess(pairs, c, SEED + i) for i in range(1, 21)]
        v["repeat_gaps"] = [z["gap"] for z in checks]
        v["repeat_lower"] = [z["lower"] for z in checks]
        out[name] = v
    return clean(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.folder.resolve().is_relative_to(ROOT.parents[2]):
        raise ValueError("Use an external cache")
    v = run(read(args.folder, args.download), *others(args.folder, args.download))
    f = ROOT / "limit.json"
    if args.check:
        if v != json.loads(f.read_text()):
            raise ValueError("Limit check differs")
        print("Length-only bound reproduced")
    else:
        f.write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
