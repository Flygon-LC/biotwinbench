"""Does a second block predict polymerase RNA even within the same specimen?"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_adjacent import (
    GENES,
    MODULES,
    POL,
    SHELTER,
    normalize,
    ranks,
)

from .evaluate import HERE, B, N, intervals, load, nulls, rounded
from .replicate import FP, PINS, RC, matrix
from .sources import read, verify

NEW = "GSE36376_series_matrix.txt.gz"
PIN = {NEW: "00682b17bf2fd5cc437a6a0908a41ca429fd762b85c3c4cbe8032cf8bc0417e8"}
EXTRA = [
    "MCM3",
    "MCM4",
    "MCM5",
    "MCM6",
    "MCM7",
    "CDC45",
    "GINS1",
    "GINS2",
    "GINS3",
    "GINS4",
]
PARTNERS = ["POLE2", "POLE3", "POLD2", "POLD3", "POLD4"]
ALL = GENES + EXTRA + PARTNERS


def design(v):
    a = ranks(v)

    def get(genes):
        return a[:, [ALL.index(k) for k in genes]]

    b = np.column_stack([get(g).mean(1) for g in MODULES])
    return (
        get(POL),
        b,
        np.c_[b[:, 1:], get(MODULES[0] + EXTRA)],
        get(SHELTER),
        get(PARTNERS),
    )


def fit(a, b, j, p):
    x, z = normalize(a, b)
    return z @ np.linalg.solve(x.T @ x + len(x) * p * np.eye(x.shape[1]), x.T @ j)


def loss(a, b, p=0.1, only=False):
    y, c, x, s, r = a
    Y, C, X, S, R = b
    out = {}
    for j in range(2):

        def err(name, u, v, j=j):
            z = fit(np.c_[u, y[:, 1 - j]], np.c_[v, Y[:, 1 - j]], y[:, j], p)
            out.setdefault(name, []).append(np.mean((z - Y[:, j]) ** 2))

        err("both", np.c_[x, s, r], np.c_[X, S, R])
        if not only:
            err("core", c, C)
            err("strong", x, X)
            err("shelterin", np.c_[x, s], np.c_[X, S])
            err("partners", np.c_[x, r], np.c_[X, R])
    return {k: np.array(v) for k, v in out.items()}


def gain(z):
    return {
        k: 100 * (1 - z["both"].mean() / z[ctrl].mean())
        for k, ctrl in [
            ("shelterin", "partners"),
            ("partners", "shelterin"),
            ("combined", "strong"),
            ("vs_core", "core"),
        ]
    }


def controls(sets):
    names = sorted(set.intersection(*(set(v) for v in sets)))
    source = np.column_stack([sets[0][g] for g in names])
    z = ranks(source)
    prox = z[:, [names.index(g) for g in MODULES[0]]].mean(1)
    props = np.c_[source.mean(0), source.std(0), prox @ z / len(z) / prox.std()]
    u = normalize(props, props)[0]
    rng = np.random.default_rng(345)
    out = {}
    for name, genes in [("shelterin", SHELTER), ("partners", PARTNERS)]:
        pools = []
        for k in genes:
            order = np.argsort(((u - u[names.index(k)]) ** 2).sum(1), kind="stable")
            pools.append([names[j] for j in order if names[j] not in ALL][:100])
        draws = []
        while len(draws) < B:
            chosen = [pool[rng.integers(len(pool))] for pool in pools]
            if len(set(chosen)) == len(genes):
                draws.append(chosen)
        sel = sorted(set().union(*draws))
        out[name] = (
            np.asarray([[sel.index(k) for k in draw] for draw in draws]),
            [ranks(np.column_stack([a[g] for g in sel])) for a in sets],
        )
    return out


def run(folder):
    raw, _, _ = load(folder)
    sets = [
        {g: z[:, 0] for g, z in c.items()}
        for c in [*raw, matrix(folder, FP), matrix(folder, RC)]
    ] + [read(folder, NEW)[0]]
    controls_by_key = controls(sets)
    inputs = [np.column_stack([a[k] for k in ALL]) for a in sets]
    a = design(inputs[0])
    out = {"plan": sha256((HERE / "WITHIN.md").read_bytes()).hexdigest()}
    for i, k in enumerate(
        ["Singapore", "TCGA", "GSE124535", "GSE144269", "GSE36376"], 1
    ):
        b = design(inputs[i])
        z = loss(a, b)
        g = gain(z)
        rng = np.random.default_rng(419)
        sims = []
        for _ in range(N):
            train, test = [
                design(x[rng.integers(len(x), size=len(x))])
                for x in (inputs[0], inputs[i])
            ]
            sims.append(gain(loss(train, test)))
        d = {
            "n": len(inputs[i]),
            "gain": g,
            "mse": {key: v.mean() for key, v in z.items()},
            "range": intervals(sims),
            "sensitivity": {str(p): gain(loss(a, b, p)) for p in (0.01, 1.0)},
        }
        for j, (name, key) in enumerate(
            [("shelterin", "partners"), ("partners", "shelterin")], 3
        ):
            choices, panels = controls_by_key[name]

            def delta(u, v, j=j, key=key, b=b, z=z):
                train, test = list(a), list(b)
                train[j] = u
                test[j] = v
                return 100 * (
                    1 - loss(train, test, only=True)["both"].mean() / z[key].mean()
                )

            d[name] = {
                "by_gene": dict(zip(POL, 100 * (1 - z["both"] / z[key]), strict=True)),
                "matched": nulls(
                    g[name], [delta(panels[0][:, t], panels[i][:, t]) for t in choices]
                ),
                "shuffle": nulls(
                    g[name], [delta(a[j], rng.permutation(b[j])) for _ in range(B)]
                ),
            }
        out[k] = d
        print(k, g, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    verify(args.folder)
    verify(args.folder, pins=PINS)
    verify(args.folder, args.download, PIN)
    s = (
        json.dumps(rounded(run(args.folder)), sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    dest = HERE / "within.json"
    if args.check:
        if dest.read_text() != s:
            raise ValueError("Within-specimen mismatch")
    else:
        dest.write_text(s)
