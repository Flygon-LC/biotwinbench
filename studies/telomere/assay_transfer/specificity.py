"""Conditional comparison in glioma, and transfer to a separate microscopy readout."""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators import telomere_clinical as sim

from . import evaluate as ev

PLAN = "2b8ab5f8698e93074d2de0b12710f89bb7b36ba2930ab6a704c50fe61bc71248"


def clinical(rows):
    x = [
        [
            r[18],
            r[6] == "ATRX_mut",
            r[9],
            np.log1p(r[8]),
            r[10] != "none",
            r[11] != "none",
        ]
        for r in rows
    ]
    dummy = []
    for j in (12, 16, 17):
        dummy.extend(
            [[int(r[j] == t) for r in rows] for t in sorted({r[j] for r in rows})]
        )
    return np.c_[x, np.array(dummy).T]


def split(n, seed):
    return np.random.default_rng(seed).permutation(n) % 5


def estimated(x, y, train, test, penalty=0.05):
    fit = sim.fit(x[train], y[train], np.ones(len(train)), penalty)
    return fit.probability(x[test]), fit


def choose(x, y):
    f = split(len(x), 809)

    def loss(p):
        v = np.empty(len(y))
        for k in range(5):
            v[f == k] = estimated(x, y, np.where(f != k)[0], np.where(f == k)[0], p)[0]
        return ((v - y) ** 2).mean()

    return min([0.005, 0.05, 0.5], key=loss)


def held(x, b, f, *, tune=False, shuffle=False):
    y = b[:, 2]
    pred = {k: np.zeros(len(y)) for k in ("control", "plus", "ratio")}
    rng = np.random.default_rng(809)
    null = np.empty((4999, len(y))) if shuffle else None
    for k in range(5):
        tr = np.where(f != k)[0]
        te = np.where(f == k)[0]
        for key, m in zip(pred, (x, np.c_[x, b[:, 1]], b[:, 1:2]), strict=True):
            penalty = choose(m[tr], y[tr]) if tune else 0.05
            pred[key][te], reg = estimated(m, y, tr, te, penalty)
            if shuffle and key == "plus":
                u = reg.coef[0] + ((m[te] - reg.center) / reg.scale) @ reg.coef[1:]
                for a in [0, 1]:
                    idx = b[te, 0] == a
                    if not idx.any():
                        continue
                    v = m[te[idx], -1]
                    new = rng.permuted(np.tile(v, (4999, 1)), axis=1)
                    null[:, te[idx]] = sim.sigmoid(
                        u[idx] + (new - v) * reg.coef[-1] / reg.scale[-1]
                    )
    return pred, null


def frozen(a, b, key):
    x = ev.columns(a)[key]
    return sim.fit(x, a[:, 2], np.ones(len(a))).probability(ev.columns(b)[key])


def gain(p, y):
    z = {k: np.mean((v - y) ** 2) for k, v in p.items()}
    return {
        k: 100 * (1 - z[k] / z[ref])
        for k, ref in [("plus", "control"), ("frozen", "control"), ("ratio", "control")]
        if k in p
    } | {"plus_vs_ratio": 100 * (1 - z["plus"] / z["ratio"])}


def intervals(draws):
    return {
        k: np.quantile([d[k] for d in draws], [0.025, 0.975]).tolist() for k in draws[0]
    }


def internal(a, b, x):
    f = split(len(b), 809)
    y = b[:, 2]
    p, null = held(x, b, f, shuffle=True)
    p["frozen"] = frozen(a, b, "ratio")
    metrics = {k: sim.measure(y, np.ones(len(y)), v) for k, v in p.items()}
    tail = (
        1 + sum(np.mean((null - y) ** 2, axis=1) <= metrics["plus"]["brier"] + 1e-12)
    ) / 5000
    other = [
        gain(held(x, b, split(len(y), seed))[0], y)["plus"] for seed in range(810, 830)
    ]
    tuned = gain(held(x, b, f, tune=True)[0], y)
    rng = np.random.default_rng(1505)
    draws = []
    groups = [np.flatnonzero(f == j) for j in range(5)]
    for i in range(1000):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        tr = a[rng.integers(len(a), size=len(a))]
        q, _ = held(x[idx], b[idx], f[idx])
        q["frozen"] = frozen(tr, b[idx], "ratio")
        draws.append(gain(q, y[idx]))
    bounds = intervals(draws)
    d = gain(p, y)
    return {
        "scores": metrics,
        "gain": d,
        "ranges": bounds,
        "tuned": tuned,
        "shuffle": tail,
        "other": other,
        "refit_met": bool(
            d["plus"] > 5
            and bounds["plus"][0] > 0
            and metrics["plus"]["auc"] > metrics["control"]["auc"]
            and min(tuned["plus"], *other) > 0
            and tail < 0.025
        ),
        "frozen_met": bool(bounds["frozen"][0] > 0),
    }


def microscopy(a, b, rows):
    use = [
        j
        for j, r in enumerate(rows)
        if r[2] in ("NEGATIVE", "POSITIVE") and r[3] in ("LOST", "RETAINED")
    ]
    if len(use) != 27:
        raise ValueError("Unexpected microscopy coverage")
    b = b[use]
    y = np.array([rows[j][2] == "POSITIVE" for j in use], float)
    staining = np.array([rows[j][3] == "LOST" for j in use], float)

    def calc(tr, idx):
        te = b[idx]
        estimates = {
            "atrx": te[:, 0],
            "cca": te[:, 2],
            "staining": staining[idx],
            "ratio": frozen(tr, te, "ratio"),
            "both": frozen(tr, te, "both"),
        }
        loss = {k: np.mean((v - y[idx]) ** 2) for k, v in estimates.items()}
        delta = {
            key + " over " + k: loss[k] - loss[key]
            for key in ("ratio", "both")
            for k in ("atrx", "cca", "staining")
        }
        return estimates, delta

    p, d = calc(a, np.arange(len(y)))
    rng = np.random.default_rng(873)
    bounds = intervals(
        [
            calc(
                a[rng.integers(len(a), size=len(a))], rng.integers(len(y), size=len(y))
            )[1]
            for _ in range(2000)
        ]
    )
    return {
        "n": len(y),
        "scores": {k: sim.measure(y, np.ones(len(y)), v) for k, v in p.items()},
        "disagreements": {k: int(((v >= 0.5) != y).sum()) for k, v in p.items()},
        "difference": d,
        "ranges": bounds,
    }


def run(folder):
    if sha256((ev.HERE / "SPECIFICITY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, b = ev.load(folder, False)
    with closing(load_workbook(folder / ev.FILE, read_only=True, data_only=True)) as wb:
        rows = [
            r
            for r in wb.active.iter_rows(min_row=2, values_only=True)
            if r[4] in ("POS", "NEG")
        ]
    return {
        "plan": PLAN,
        "internal": internal(a, b, clinical(rows)),
        "microscopy": microscopy(a, b, rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = ev.HERE / "specificity.json"
    txt = json.dumps(ev.clean(run(args.folder)), allow_nan=False, indent=2) + "\n"
    if args.check:
        if out.read_text() != txt:
            raise ValueError("Scores changed")
        print("Specificity checks reproduced")
    else:
        out.write_text(txt)
