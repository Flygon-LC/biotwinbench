"""Verify the recorded contrasts via signed masses, then move weights between samples."""

import argparse
import itertools
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .evaluate import ROOT, clean
from .limit import ALPHA, SEED, choose
from .sources import LABELS, others, read

LOCK = "059f22d6206176fe645a6f6769c05d61ab88c84e2b5a0c2063b73be41642c491"


def signed(x, y, c, w):
    values = np.concatenate(x)
    mass = np.concatenate(
        [np.full(len(r), a / len(r)) for a, r in zip(w, x, strict=True)]
    )
    order = np.argsort(values)
    boundary = np.r_[np.diff(values[order]) > 0, True]
    ceiling = max(0.0, np.cumsum(mass[order])[boundary].max())
    actual = sum(
        z * np.count_nonzero(r < c) / len(r) for z, r in zip(w, y, strict=True)
    )
    return actual, ceiling


def audit_pair(records, pairs):
    rng = np.random.default_rng(SEED)
    details = []
    for r, (x, y) in zip(records, pairs, strict=True):
        mask = [i for i in range(len(LABELS)) if min(len(x[i]), len(y[i])) >= 20]
        a, b = [
            [rng.permutation(seq[i])[len(seq[i]) // 2 :] for i in mask]
            for seq in (x, y)
        ]
        w = np.array([r["weights"].get(LABELS[i], 0) for i in mask])
        assert abs(w.sum()) < 1e-7 and abs(w).max() <= 0.200000001
        actual, ceiling = signed(a, b, r["cutoff"], w)
        var = sum(
            z * z * (1 / len(u) + 1 / len(v)) for z, u, v in zip(w, a, b, strict=True)
        )
        np.testing.assert_allclose(
            [actual, ceiling, var],
            [r["observed"], r["ceiling"], r["scale"]],
            rtol=0,
            atol=2e-8,
        )
        details.append([actual, ceiling, var, abs(w).sum()])

    def bounds(x):
        effect = np.mean(x[:, 0] - x[:, 1])
        lower = effect - np.sqrt(-np.log(ALPHA) * x[:, 2].sum() / 2) / len(x)
        return {
            "gap": effect,
            "lower": lower,
            "max_error_floor": max(0.0, effect) / np.mean(x[:, 3]),
            "conditional_floor": max(0.0, lower) / np.mean(x[:, 3]),
        }

    full = bounds(np.array(details))
    if len(details) > 1:
        full["omit_lower"] = [
            bounds(np.delete(details, i, axis=0))["lower"] for i in range(len(details))
        ]
    return full


def combine(pairs, side, mask):
    return [np.sort(np.concatenate([z[side][i] for z in pairs])) for i in mask]


def one(pairs, test, cut, mask):
    # Each pooled CDF is a mean over donors with equal weight, regardless of depth.
    def cdf_at(x):
        return np.array([np.searchsorted(v, ticks, side="right") / len(v) for v in x]).T

    ticks = np.unique(np.concatenate(combine(pairs, 0, mask)))
    x = np.mean([cdf_at([a[i] for i in mask]) for a, b in pairs], axis=0)
    y = np.mean([[np.mean(b[i] < cut) for i in mask] for a, b in pairs], axis=0)
    s = np.sqrt(
        np.sum(
            [[1 / len(a[i]) + 1 / len(b[i]) for i in mask] for a, b in pairs], axis=0
        )
    ) / len(pairs)
    w = choose(np.vstack([np.zeros(len(mask)), x]), y, s)
    src, dst = [[group[i] for i in mask] for group in test]
    actual, ceiling = signed(src, dst, cut, w)
    return {"observed": actual, "ceiling": ceiling, "gap": actual - ceiling}


def shared(pairs):
    return [
        i
        for i in range(len(LABELS))
        if min(len(side[i]) for pair in pairs for side in pair) >= 20
    ]


def later_pairs(data):
    if len(data) != 6:
        raise ValueError("Expected all six chronological samples")
    return list(itertools.pairwise(data[2:]))


def run(data, hg, donors):
    if sha256((ROOT / "BLIND.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Plan mismatch")
    cert = json.loads((ROOT / "limit.json").read_text())
    tests = {
        "near": [(data[3], data[4])],
        "far": [(data[3], data[5])],
        "repeat": hg,
        "donors": donors,
    }
    checks = {k: audit_pair(cert[k]["records"], v) for k, v in tests.items()}
    for k, value in checks.items():
        np.testing.assert_allclose(
            [value["gap"], value["lower"]],
            [cert[k]["gap"], cert[k]["lower"]],
            rtol=0,
            atol=2e-8,
        )
    ids = shared(donors)
    fly = [
        one(donors[:j] + donors[j + 1 :], pair, 8000, ids)
        for j, pair in enumerate(donors)
    ]
    local = [one([pair], pair, 8000, ids) for pair in donors]
    seq = later_pairs(data)
    keep = shared(seq)
    stages = [one([seq[i]], seq[j], 1000, keep) for i, j in [(0, 1), (0, 2), (1, 2)]]
    return clean(
        {
            "audit": checks,
            "donor_ends": len(ids),
            "donors": fly,
            "in_sample": local,
            "mean_donor_gap": np.mean([d["gap"] for d in fly]),
            "time_ends": len(keep),
            "times": stages,
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    v = run(read(args.folder), *others(args.folder, False))
    f = ROOT / "audit.json"
    if args.check:
        if v != json.loads(f.read_text()):
            raise ValueError("Audit mismatch")
    else:
        f.write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
