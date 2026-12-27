"""Can a measured discrepancy be predicted for a later stage or a different donor?"""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_kinetics import (
    fractions,
    mass,
    memory,
    predict_donors,
)

from .evaluate import ROOT, clean, paired
from .sources import CHROM, LABELS, TIMES, others, read

LOCK = "813fa987d000e42f44f90029c8d17cb9a84a3b85aa82035a7de109d2ba8ade8d"


def chronological(data):
    results = [memory(data[:s], TIMES[:s], TIMES[s], CHROM) for s in [3, 4, 5]]
    y = fractions(data[3:], 1000)
    preds = {k: np.stack([d[k] for d in results]) for k in results[0]}
    errors = {k: (p - y) ** 2 for k, p in preds.items()}
    return {
        "rmse_pp": {k: (100 * np.sqrt(v.mean(1))).tolist() for k, v in errors.items()},
        "comparison": {
            j: {
                k: paired(errors[j], v, CHROM)
                for k, v in errors.items()
                if k not in ("memory", "learned")
            }
            for j in ("memory", "learned")
        },
        "forecast": {k: v.tolist() for k, v in preds.items()},
    }


def donor_data(donors):
    z, m, u, y = [], [], [], []
    for j, (a, b) in enumerate(donors):
        for i, (x, t) in enumerate(zip(a, b, strict=True)):
            if min(len(x), len(t)) < 20:
                continue
            z.append(mass(x, np.arange(500, 15001, 500)))
            m.append(i)
            u.append(j)
            y.append(mass(t, 8000))
    return np.array(z), np.array(m), np.array(u), np.array(y)


def measure(group, v):
    z, m, u, y = [a[group] for a in v]
    p = predict_donors(z, np.eye(len(LABELS))[m], u, y)
    out = {}
    for centered in [False, True]:
        d = {}
        for k, value in p.items():
            err = value - y
            d[k] = np.array(
                [
                    np.var(err[u == i]) if centered else np.mean(err[u == i] ** 2)
                    for i in np.unique(u)
                ]
            )
        out["shape" if centered else "total"] = d
    return out


def panel(donors, common):
    raw = donor_data(donors)
    _, m, u, _ = raw
    keep = np.bincount(m)[m] == len(donors) if common else np.ones(len(m), bool)
    out = measure(keep, raw)
    drops = [measure(keep & (u != i), raw) for i in np.unique(u)]
    draws = np.asarray(list(product(range(len(donors)), repeat=len(donors))))
    report = {"ends": int(keep.sum())}
    for method, d in out.items():
        v = {}
        for k, b in d.items():
            a = d["joint"]
            scores = 100 * (1 - a[draws].sum(1) / b[draws].sum(1))
            deletion = [
                100 * (1 - r[method]["joint"].sum() / r[method][k].sum()) for r in drops
            ]
            v[k] = {
                "gain": 100 * (1 - a.sum() / b.sum()),
                "bounds": np.percentile(scores, [2.5, 97.5]).tolist(),
                "wins": int(sum(a < b)),
                "drop": [min(deletion), max(deletion)],
                "rmse_pp": 100 * np.sqrt(b.mean()),
            }
        report[method] = v
    return report


def run(data, donors):
    if sha256((ROOT / "MEMORY.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Memory plan changed")
    return clean(
        {
            "stages": chronological(data),
            "donors": panel(donors, False),
            "common": panel(donors, True),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    v = run(read(args.folder), others(args.folder, False)[1])
    f = ROOT / "memory.json"
    if args.check:
        if v != json.loads(f.read_text()):
            raise ValueError("Memory estimates differ")
    else:
        f.write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
