"""Measure prediction across collection sites. No patient output."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_progression as sim

from .sources import load

HERE = Path(__file__).parent
PLAN = "283c51d5640f7a8b006ab42dbdc742ffdc104c8dbe7c830353461d44542f6412"
PRIMARY = ("control", "main", "linked")
ALL = (
    "clinical",
    "proliferation",
    "control",
    "extend",
    "main",
    "linked",
    "richer",
    "richer_linked",
)
GRID = (0.003, 0.03, 0.3)


def eligible(a, year=3, death=False, early=False):
    status, t = a[:, 15:17].T if death else a[:, 13:15].T
    keep = (t > 365) & ((status == 1) | (t >= year * 365)) & (status >= 0)
    if early:
        keep &= (a[:, 3] >= 0) & (a[:, 3] <= 180)
    return keep, ((status == 1) & (t <= year * 365)).astype(float)


def select(records, year=3, death=False, early=False):
    k, c, a, _ = records
    sites = np.array([v[5:7] for v in k])
    if len({x[:12] for x in k}) != len(k):
        raise ValueError("Duplicate participant")
    main, _ = eligible(a)
    levels, nums = np.unique(c[main], return_counts=True)
    keep, y = eligible(a, year, death, early)
    keep &= np.isin(c, levels[nums >= 30])
    return (sites[keep], c[keep], a[keep, :13], y[keep]), keep


def predict(
    data, keys, penalty=0.03, *, rep=None, shuffle=False, extra=None, weights=None
):
    sites, c, a, y = data
    fold = sim.folds(sites)
    p = {k: np.zeros(len(y)) for k in keys}
    seen = np.zeros(len(y), int)
    rng = np.random.default_rng(935)
    null = np.zeros((1999, len(y))) if shuffle else None
    sample = np.arange(len(y)) if rep is None else rep
    for j in range(5):
        train = sample[fold[sample] != j]
        test = np.unique(sample[fold[sample] == j])
        if not len(test):
            continue
        if (
            not len(train)
            or not set(c[test]).issubset(c[train])
            or len(set(sites[test]) & set(sites[train]))
        ):
            raise ValueError("Invalid folds")
        seen[test] += 1
        features = sim.design(c, a, train, extra, weights)
        if penalty is None:
            errors = {key: np.zeros(len(GRID)) for key in keys}
            for i in sorted(set(fold[train])):
                tr = train[fold[train] != i]
                te = train[fold[train] == i]
                design = sim.design(c, a, tr, extra, weights)
                for key in keys:
                    for g, lam in enumerate(GRID):
                        h, _ = sim.solve(design[key], y, tr, te, lam)
                        errors[key][g] += np.sum((y[te] - np.clip(h, 0, 1)) ** 2)
        for key in keys:
            lam = penalty if penalty is not None else GRID[errors[key].argmin()]
            h, coef = sim.solve(features[key], y, train, test, lam)
            p[key][test] = np.clip(h, 0, 1)
            if key == "linked" and shuffle:
                w = features[key][test, -6:]
                fixed = h - w @ coef[-6:]
                for group in sorted(set(c[test])):
                    for stage in range(1, 5):
                        m = (c[test] == group) & (a[test, 0] == stage)
                        rows = test[m]
                        if not len(rows):
                            continue
                        ix = rng.permuted(
                            np.tile(np.arange(len(rows)), (1999, 1)), axis=1
                        )
                        term = w[m, :3] @ coef[-6:-3]
                        alt = w[m, :3] @ coef[-3:]
                        damage = features["control"][rows, -6:-3].mean(axis=1)
                        null[:, rows] = np.clip(
                            fixed[m] + term[ix] + damage * alt[ix], 0, 1
                        )
    if not np.all(seen[sample] == 1):
        raise ValueError("Incomplete forecasts")
    return {key: h[sample] for key, h in p.items()}, null


def metrics(y, p):
    gap = p[y == 1, None] - p[y == 0]
    return {
        "brier": np.mean((y - p) ** 2),
        "bias": np.mean(p - y),
        "auc": np.mean((gap > 1e-12) + 0.5 * (abs(gap) <= 1e-12)) if gap.size else None,
    }


def gain(y, ref, new):
    return 100 * (1 - np.mean((new - y) ** 2) / np.mean((ref - y) ** 2))


def intervals(data, p, keys=PRIMARY, extra=None, weights=None):
    sites, c, _a, y = data
    rng = np.random.default_rng(935)
    unique, pos = np.unique(sites, return_inverse=True)
    m = len(unique)
    losses = np.array([np.bincount(pos, weights=(y - p[key]) ** 2) for key in keys])
    totals = rng.multinomial(m, np.ones(m) / m, 10000) @ losses.T
    fixed = 100 * (1 - totals[:, [-1]] / totals[:, :-1])
    rng = np.random.default_rng(935)
    stats = []
    for _ in range(500):
        count = rng.multinomial(m, np.ones(m) / m)
        ix = np.repeat(np.arange(len(y)), count[pos])
        if (
            np.unique(y[ix]).size != 2
            or min(len(set(sites[ix][c[ix] == g])) for g in set(c)) < 2
        ):
            continue
        if any(len(set(sim.folds(sites)[ix][c[ix] == g])) < 2 for g in set(c)):
            continue
        h, _ = predict(data, keys, rep=ix, extra=extra, weights=weights)
        stats.append([gain(y[ix], h[k], h[keys[-1]]) for k in keys[:-1]])

    def bounds(x):
        return dict(
            zip(
                keys[:-1],
                np.quantile(x, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        )

    return {"valid": len(stats), "fixed": bounds(fixed), "refit": bounds(stats)}


def one(data, detail=False):
    site, c, a, y = data
    p, null = predict(data, ALL, shuffle=detail)
    out = {
        "n": len(y),
        "events": int(y.sum()),
        "sites": len(set(site)),
        "scores": {k: metrics(y, h) for k, h in p.items()},
        "gain": gain(y, p["control"], p["linked"]),
    }
    if detail:
        out["by_type"] = {str(k): int((c == k).sum()) for k in sorted(set(c))}
        out["extra"] = {
            b + " over " + k: gain(y, p[k], p[b])
            for k, b in [
                ("clinical", "linked"),
                ("proliferation", "control"),
                ("main", "linked"),
                ("richer", "richer_linked"),
            ]
        }
        out["sensitivity"] = {}
        for penalty in (0.003, 0.3, None):
            h, _ = predict(data, PRIMARY, penalty)
            out["sensitivity"][str(penalty or "tuned")] = gain(
                y, h["control"], h["linked"]
            )
        out["omit"] = {
            str(k): gain(y[c != k], p["control"][c != k], p["linked"][c != k])
            for k in sorted(set(c))
        }
        old = a[:, 1] >= 60
        out["age60"] = gain(y[old], p["control"][old], p["linked"][old])
        out["shuffle"] = (
            1
            + np.sum(
                np.mean((null - y) ** 2, axis=1)
                <= out["scores"]["linked"]["brier"] + 1e-12
            )
        ) / 2000
        out["uncertainty"] = intervals(data, p)
    return out


def run(records):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    main = one(select(records)[0], True)
    unc = main["uncertainty"]
    passed = bool(
        main["gain"] >= 2
        and min(unc[k]["control"][0] for k in ("refit", "fixed")) > 0
        and main["scores"]["linked"]["auc"] > main["scores"]["control"]["auc"]
        and min(main["sensitivity"].values()) > 0
        and main["extra"]["richer_linked over richer"] > 0
        and main["shuffle"] < 0.025
        and min(main["omit"].values()) > 0
    )
    return {
        "plan": PLAN,
        "counts": records[-1],
        "main": main,
        "two": one(select(records, year=2)[0]),
        "death": one(select(records, death=True)[0]),
        "early": one(select(records, early=True)[0]),
        "met": passed,
        "interaction": passed and unc["refit"]["main"][0] > 0,
    }


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(z) for z in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 8)
    return obj


def cli(fn, name):
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    payload = fn(args.directory, args.download)
    text = json.dumps(clean(payload), allow_nan=False, indent=2) + "\n"
    path = HERE / name
    if args.check:
        if path.read_text() != text:
            raise ValueError("Results changed")
        print(name, "reproduced")
    else:
        path.write_text(text)


if __name__ == "__main__":
    cli(lambda folder, fetch: run(load(folder, fetch)), "results.json")
