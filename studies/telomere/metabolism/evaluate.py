"""Evaluate the same locked metabolic links across populations without target refits."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_metabolism import Forecaster, prepare
from studies.telomere.inheritance.evaluate import clean

from .sources import HERE, samples

PLAN = "ce11471635fcc5521127b80880766878298c77f97b4334316128b9f94252fc39"
NAMES = ["T/S", "HbA1c", "TG", "TC/HDL", "SBP", "DBP"]
LINKS = {
    "telomere": [(0, (), (1, 2, 3))],
    "reverse": [(i, tuple(k for k in [1, 2, 3] if i != k), (0,)) for i in [1, 2, 3]],
    "lipids": [(2, (), (3,)), (3, (), (2,))],
    "pressure": [(4, (), (5,)), (5, (), (4,))],
    "glycemia": [(1, (), (2, 3))],
}


def substituted(model, z, y, base, added):
    w = z[:, base + (6, 7)]
    d = ((w[:, None] - w[None, :]) ** 2).sum(2)
    np.fill_diagonal(d, np.inf)
    ix = np.argsort(d, kind="stable")[:, :3]
    loss = 0
    for idx in ix.T:
        other = z.copy()
        other[:, added] = z[idx][:, added]
        loss = loss + (model.project(other) - y) ** 2
    return loss / 3


def channel(src, z, y, j, prior, added):
    target = y[:, j]
    base = prior if src.hidden else (j,) + prior

    def loss(cols, q=False):
        return (src.model(j, cols, q).project(z) - target) ** 2

    linked = base + added
    unrestricted = tuple(k for k in range(6) if not (src.hidden and k == j))
    out = {
        "base": loss(base),
        "link": loss(linked),
        "base2": loss(base, True),
        "link2": loss(linked, True),
        "all": loss(unrestricted),
        "all2": loss(unrestricted, True),
        "average": (target - src.outcomes[:, j].mean()) ** 2,
        "wrong": substituted(src.model(j, linked), z, target, base, added),
    }
    if not src.hidden:
        out["retain"] = target**2
    avail = [k for k in range(6) if k != j and k not in prior]
    alt = {
        comb: loss(base + comb)
        for comb in combinations(avail, len(added))
        if comb != added
    }
    best = min(alt, key=lambda k: alt[k].mean())
    out["alternative"] = alt[best]
    return out, [NAMES[k] for k in best]


def comparison(a, b, w):
    def change(new, base):
        return 100 * (1 - new / base)

    gains = change(a.mean(0), b.mean(0))
    dist = change(w @ a, w @ b).mean(1)
    omit = change(a.sum(0) - a, b.sum(0) - b).mean(1)
    return {
        "gain": gains.mean(),
        "members": gains.tolist(),
        "range": np.percentile(dist, [2.5, 97.5]).tolist(),
        "deletions": [omit.min(), omit.max()],
    }


def group(src, z, y, targets, w):
    rows, selected = zip(*(channel(src, z, y, *t) for t in targets), strict=True)
    costs = {k: np.array([r[k] for r in rows]).T for k in rows[0]}
    contrasts = {
        k: comparison(costs["link2" if k == "base2" else "link"], c, w)
        for k, c in costs.items()
        if k not in ["link", "link2"]
    }
    useful = (
        all(
            contrasts[k]["gain"] >= 5
            and contrasts[k]["range"][0] > 0
            and contrasts[k]["deletions"][0] > 0
            for k in ["base", "base2"]
        )
        and min(contrasts["base"]["members"]) > 0
        and all(d["gain"] > 0 for k, d in contrasts.items() if k not in ["all", "all2"])
    )
    return {
        "targets": [NAMES[j] for j, _, _ in targets],
        "best_other": list(selected),
        "mse": {k: c.mean(0).tolist() for k, c in costs.items()},
        "vs": contrasts,
        "useful": useful,
        "superior": useful
        and all(contrasts[k]["range"][0] > 0 for k in ["all", "all2"]),
    }


def evaluate(train, tests):
    res = {}
    for mode in ["full", "hidden"]:
        source = Forecaster(*train, mode == "hidden")
        out = {}
        for label, panel in tests.items():
            z, y = prepare(*panel, source.hidden)
            n = len(z)
            w = (
                np.random.default_rng(292)
                .multinomial(n, np.ones(n) / n, 10000)
                .astype(float)
            )
            out[label] = {g: group(source, z, y, t, w) for g, t in LINKS.items()}
        res[mode] = out
        res[mode + "_pass"] = {
            k: [g for g in LINKS if all(s[g][k] for s in out.values())]
            for k in ["useful", "superior"]
        }
    return {
        "plan": PLAN,
        "training": len(train[0]),
        "test": {k: len(p[0]) for k, p in tests.items()},
        **res,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise SystemExit("Plan changed")
    result = evaluate(*samples(args.directory, args.download))
    body = json.dumps(clean(result), indent=2, allow_nan=False) + "\n"
    path = HERE / "results.json"
    if args.check:
        if path.read_text() != body:
            raise SystemExit("Metabolic results changed")
        print("Metabolic panel replay matches.")
    else:
        path.write_text(body)
