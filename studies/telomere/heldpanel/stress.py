"""Secondary checks prompted by the primary results and independent review."""

import json
from hashlib import sha256
from itertools import combinations, product
from math import comb

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_heldpanel import folds, outside, predict

from . import sources, transfer
from .evaluate import (
    HERE,
    bootstrap,
    describe,
    direction,
    gain,
    info,
    ranges,
    specificity,
)


def exact(x, y, group):
    """Enumerate all positive-label assignments at fixed stratum counts."""
    wins = total = 0
    null = np.zeros(1)
    for _, _, test in folds(group):
        r = rankdata(x[test])
        n = int(y[test].sum())
        constant = n * (n + 1) / 2
        wins += float(r @ y[test] - constant)
        total += n * (len(r) - n)
        values = np.fromiter(
            (sum(v) - constant for v in combinations(r, n)),
            float,
            count=comb(len(r), n),
        )
        null = np.add.outer(null, values).ravel()
    return {
        "positive": int(y.sum()),
        "n": len(y),
        "wins": wins,
        "pairs": total,
        "auc": wins / total,
        "tail": float((null >= wins).mean()),
        "draws": len(null),
    }


def intensity(x, signal, seed):
    a = rankdata(x)
    b = rankdata(signal)
    a -= a.mean()
    b -= b.mean()
    factor = np.linalg.norm(a) * np.linalg.norm(b)
    val = a @ b
    r = (
        np.random.default_rng(seed).permuted(np.broadcast_to(b, (9999, len(b))), axis=1)
        @ a
    )
    return {
        "n": len(b),
        "rho": val / factor,
        "tail": (1 + int((r >= val - 1e-10).sum())) / 10000,
    }


def corners(x, y):
    raw = (HERE / "limits.json").read_bytes()
    if (
        sha256(raw).hexdigest()
        != "da006bd914bb115e4b69221d5017491a7fb0f6dc9fa90b8230bfc270e2112689"
    ):
        raise ValueError("Sensitivity summary changed")
    data = json.loads(raw)
    codes = np.array(list(data["per_rank_codes"]), int)
    ranks = np.arange(len(codes))
    for i in data["ties_with_previous_zero_based"]:
        ranks[i] = ranks[i - 1]
    dest, labels = transfer.liposarcoma()
    if not np.array_equal(codes[codes < 4], 2 * dest[:, 1] + labels):
        raise ValueError("Rank mismatch")
    missing = codes >= 4
    trials = []
    for possible in product([0, 1], repeat=int(missing.sum())):
        status = codes // 2
        status[missing] = possible
        p = transfer.transfer(x, y, np.column_stack([ranks, status]), True)
        trials.append(describe(codes % 2, p)["gain"])
    clean = dest[:, 1] == 0
    s, t = dest[clean, 0], labels[clean]
    hist = np.array(list(data["dd"]))
    full = transfer.transfer(x, y, dest, True)
    return {
        "scenarios": len(trials),
        "benefit_over_both": sum(int(min(trial.values()) > 0) for trial in trials),
        "extremes": {
            k: [min(q[k] for q in trials), max(q[k] for q in trials)] for k in trials[0]
        },
        "among_negative": exact(s, t, np.zeros(len(t))),
        "histology_matched": exact(s, t, hist[clean]),
        "types": {
            name: describe(
                labels[hist == h], {k: v[hist == h] for k, v in full.items()}
            )
            for name, h in [("DD", "1"), ("PLEO", "0")]
        },
        "intensity": intensity(s[t == 1], data["detected_order"], 7812),
    }


def controls(x, y, g, low):
    out, _ = predict(x, y, g)
    empirical = np.full(len(y), np.nan)
    for _, train, test in folds(g):
        for status in (True, False):
            empirical[test & (low == status)] = np.mean(y[train & (low == status)])
    reduced = outside(np.column_stack([x[:, 0], low]), y, g)
    extra = outside(np.column_stack([x, low]), y, g)
    preds = {"activity": empirical, "content": reduced, "both": out["both"]}
    cmp = describe(y, preds)
    cmp["paired"] = bootstrap(y, preds, g, 70921)
    cmp["extra"] = info(y, extra)
    cmp["adding_continuous"] = gain(
        cmp["models"]["content"]["brier"], cmp["extra"]["brier"]
    )
    cmp["shuffle_preserve_activity"] = {
        k: specificity(
            x,
            y,
            g,
            k,
            cmp["models"]["both"]["brier"],
            825502 + i,
            match=np.unique(g, return_inverse=True)[1] * 2 + low,
        )
        for i, k in enumerate(("content", "activity"))
    }
    for table in (cmp["models"], cmp["gain"], cmp["paired"]):
        table["flag"] = table.pop("activity")
        table["flag_and_content"] = table.pop("content")
    return cmp


def refit(x, y, g, reps=1000):
    rng = np.random.default_rng(29841)
    idx = [np.flatnonzero(test) for _, _, test in folds(g)]
    draws = []
    for _ in range(reps):
        d = np.concatenate([rng.choice(ids, size=len(ids)) for ids in idx])
        out, _ = predict(x[d], y[d], g[d])
        draws.append(describe(y[d], out)["gain"])
    return {k: ranges([r[k] for r in draws]) for k in draws[0]}


def omission(x, y, g):
    entries = []
    for a, b in combinations(np.unique(g), 2):
        keep = (g != a) & (g != b)
        p, _ = predict(x[keep], y[keep], g[keep])
        entries.append(
            {"removed": [str(a), str(b)], "gain": describe(y[keep], p)["gain"]}
        )
    return {
        "total": len(entries),
        "wins": sum(int(min(r["gain"].values()) > 0) for r in entries),
        "worst": {
            k: min(entries, key=lambda r: r["gain"][k]) for k in entries[0]["gain"]
        },
    }


def run(folder, download=False):
    x, y, g, flags, _ = sources.load(folder, download)
    keep = ~flags.any(axis=1)
    x, y, g = x[keep], y[keep], g[keep]
    rows = list(
        sources.workbook(sources.check_cache(folder), 3, download)["Table S2"].values
    )[1:]
    low = np.array([a[13] == "Negative" for a in rows])[keep]
    tissue = np.array([str(a[2]) for a in rows])[keep]
    signal = np.array([a[8] for a in rows])[keep]
    if not np.array_equal(low, x[:, 1] < np.log2(3)) or not np.array_equal(
        signal >= 2, y == 1
    ):
        raise ValueError("Unexpected threshold")
    hits = low & (y == 1)
    return {
        "plan": sha256((HERE / "STRESS.md").read_bytes()).hexdigest(),
        "corners": corners(np.column_stack([x[:, 0], ~low]), y),
        "n_low": int(low.sum()),
        "positive_low": int(hits.sum()),
        "n_tissues": len(np.unique(tissue)),
        "content_low": direction(x[low, 0], y[low], g[low], reps=9999),
        "intensity": intensity(x[hits, 0], signal[hits], 45181),
        "tissue": describe(y, predict(x, y, tissue)[0]),
        "detected": describe(y[~low], predict(x[~low], y[~low], g[~low])[0]),
        "omission": omission(x, y, g),
        "refit": refit(x, y, g),
        "shortcut": controls(x, y, g, low),
    }
