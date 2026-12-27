"""Post-score paired comparison on a shared set of ends within each donor."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import consensus, percentiles
from studies.telomere.inheritance.evaluate import clean

from .sources import ARMS, HERE, TABLES, read_table
from .transfer import load

PLAN = "5cb106cef1dfbc113de66c0f5db850572be33fdf81c8fce916d78fe46d9573ff"


def rank(x):
    return percentiles(x, x)


def comparison(
    pair, ranks, anatomy, count=20, metric=1, which=None, balanced=False, adjust=False
):
    eligible = pair[:, :, :, 0].min(0) >= count
    if balanced:
        eligible = np.tile(np.all(eligible, 0), (len(eligible), 1))
    out = []
    for i, mask in enumerate(eligible):
        sample = pair[:, i, mask]
        a, b = [rank(col) for col in ranks[mask].T]
        ref = (
            rank(consensus(np.column_stack([a, b]))) if which is None else (a, b)[which]
        )
        ss = []
        for state in sample:
            fit = np.stack([ref, rank(state[:, metric])], axis=1)
            if adjust:
                z = np.c_[np.ones(len(state)), np.log(state[:, 0]), anatomy[mask]]
                fit -= z @ np.linalg.lstsq(z, fit, rcond=None)[0]
            ss.append(np.corrcoef(fit.T)[0, 1])
        between = np.corrcoef(*[rank(s[:, metric]) for s in sample])[0, 1]
        out.append([*ss, between, mask.sum()])
    return np.array(out)


def summary(scores):
    a, b, c, n = scores.T
    delta = a - b
    flips = np.array(list(product([-1, 1], repeat=len(a))))
    samples = np.array(list(product(range(len(a)), repeat=len(a))))
    return {
        "fibroblast": a.mean(),
        "ipsc": b.mean(),
        "between_raw": c.mean(),
        "ends": [int(n.min()), int(n.max())],
        "gap": delta.mean(),
        "wins": int(np.sum(delta > 0)),
        "paired": np.percentile(delta[samples].mean(1), [2.5, 97.5]).tolist(),
        "swap_p": np.mean(abs(flips @ delta) >= abs(delta.sum()) - 1e-12),
    }


def study(directory):
    if sha256((HERE / "PAIRED.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed audit")
    anatomy, ranks, ids, _ = load(directory)
    f, t = [read_table(directory / n, True) for n in TABLES]
    pair = np.asarray(
        [[[tab[k][ARMS[i]] for i in ids] for k in t] for tab in (f, t)], float
    )
    opts = {
        "main": {},
        "all": {"count": 1},
        "five": {"count": 5},
        "ten": {"count": 10},
        "thirty": {"count": 30},
        "balanced": {"balanced": True},
        "median": {"metric": 2},
        "GA4K": {"which": 0},
        "Karimian": {"which": 1},
        "adjusted": {"adjust": True},
    }
    tests = {
        k: summary(comparison(pair, ranks, anatomy, **kw)) for k, kw in opts.items()
    }
    gaps = []
    for ch in np.unique(ids // 2):
        m = ids // 2 != ch
        a, b = comparison(pair[:, :, m], ranks[m], anatomy[m]).T[:2]
        gaps.append((a - b).mean())
    quality = {}
    mask = pair[:, :, :, 0].min(0) >= 20
    for label, values in zip(("fibroblast", "ipsc"), pair, strict=True):
        s = values[mask]
        quality[label] = {
            "median_reads": np.median(s[:, 0]),
            "median_relative_se": np.median(s[:, 3] / np.sqrt(s[:, 0]) / s[:, 1]),
            "mean_sd_log": np.mean(
                [np.std(np.log(r[m, 1])) for r, m in zip(values, mask, strict=True)]
            ),
        }
    return {
        "plan": PLAN,
        "checks": tests,
        "omit_chromosome": [min(gaps), max(gaps)],
        "diagnostics": quality,
        "lead": bool(
            tests["main"]["swap_p"] <= 0.05
            and min(gaps) > 0
            and all(t["gap"] > 0 for t in tests.values())
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    body = json.dumps(clean(study(opt.directory)), indent=2, allow_nan=False) + "\n"
    dest = HERE / "paired.json"
    if opt.check:
        if dest.read_text() != body:
            raise SystemExit("Paired results changed")
        print("Paired results match.")
    else:
        dest.write_text(body)
