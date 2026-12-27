"""No local estimates needed to predict pair differences."""

import argparse
import json
import os

import numpy as np

from biotwinbench.simulators import telomere_paired as sim
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, SEED
from .sources import contrasts, load
from .state import OFFSET


def all_pairs(base, residual):
    """Reduction in pair MSE via sample variances. Resample people together."""
    rng = np.random.default_rng(SEED)

    def improvement(a, b):
        return 100 * (1 - np.var(b, axis=-1) / np.var(a, axis=-1))

    vals = []
    for _ in range(100):
        idx = rng.integers(len(base), size=(100, len(base)))
        vals.extend(improvement(base[idx], residual[idx]))
    return {
        "gain": improvement(base, residual),
        "interval": np.quantile(vals, [0.025, 0.975]).tolist(),
    }


def fold_errors(y, status, folds, slopes):
    sums = dict.fromkeys([*slopes, "free", "zero"], 0.0)
    for k in np.unique(folds):
        test = folds == k
        free = y[(~test) & (status == 1)].mean() - y[(~test) & (status == 0)].mean()
        n = test.sum()
        for name, d in dict(slopes, free=free, zero=0.0).items():
            sums[name] += n * n * np.var(y[test] - d * status[test])
    return {k: 100 * (1 - v / sums["zero"]) for k, v in sums.items()}


def splits(x, y, status, n, index):
    out = []
    for k in range(10):
        folds = (np.random.default_rng(SEED + 1 + k).permutation(n) % 10)[index]
        base = sim.crossfit(x, y, folds, False) - y
        adjusted = y - status * OFFSET
        model = sim.crossfit(x, adjusted, folds, False) - adjusted
        out.append(100 * (1 - model @ model / (base @ base)))
    return out


def analyze(u, x, slopes):
    if slopes["European"] != OFFSET:
        raise ValueError("External contrast")
    folds = np.random.default_rng(SEED).permutation(len(u)) % 10
    out = {}
    for k, assay in [(0, "content"), (2, "length")]:
        ok = np.isfinite(u[:, k : k + 2]).all(1)
        h, y = u[ok, k : k + 2].T
        s = x[ok, 0]
        summary = {
            "n": len(s),
            "held_pairs": fold_errors(y, s, folds[ok], slopes),
            "repeated": splits(np.column_stack((x[ok, 1:], h)), y, s, len(x), ok),
        }
        for name, offset in slopes.items():
            pred = s * offset
            summary[name] = {
                "tumor": all_pairs(y, y - pred),
                "saliva": all_pairs(h, h - pred),
                "vs_saliva": all_pairs(y - h, y - pred),
            }
        out[assay] = summary
    return {"offsets": slopes, "assays": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    _, u, x = load(args.folder, args.download)
    a = analyze(u, x, contrasts(args.folder, args.download))
    text = json.dumps(clean(a), indent=2, allow_nan=False) + "\n"
    if args.check:
        if text != (HERE / "transfer.json").read_text():
            raise SystemExit("Contrast replay mismatch")
        print("Pair differences matched.")
    else:
        print(text, end="")
