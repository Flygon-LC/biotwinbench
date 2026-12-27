"""Reproduce the masked donor comparison, conditional on the fitted forecasts."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from biotwinbench.simulators.tissue_telomeres import (
    DIRECT,
    SHARED,
    TARGETS,
    TissueModel,
)

from .sources import load

HERE = Path(__file__).resolve().parent
NAMES = ("nuisance",) + SHARED + DIRECT
BOOT = 5000


def errors(model, test, distinct=False):
    out = np.full((len(test), len(TARGETS), len(NAMES)), np.nan)
    for i, d in enumerate(test):
        for j, k in enumerate(TARGETS):
            if d.eligible(k, distinct):
                p = model.predict(d, k)
                out[i, j] = [p[n] - d.readings[k][1] for n in NAMES]
    return out


def estimates(err, seed=25122026):
    # One weight for all of a person's targets. Missing pairs add no weight.
    if np.isinf(err).any() or not (np.isnan(err) == np.isnan(err[:, :, :1])).all():
        raise ValueError(
            "Each target requires identical finite predictions across methods"
        )
    err = err[np.isfinite(err[:, :, 0]).any(axis=1)]
    n, t, m = err.shape
    counts = np.isfinite(err[:, :, 0]).sum(axis=0)
    if np.min(counts) < 15:
        raise ValueError("insufficient support")
    weights = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=BOOT),
        ]
    )
    ss = (weights @ np.nan_to_num(err**2).reshape(n, t * m)).reshape(-1, t, m)
    if np.min(ss[:, :, 0]) <= 0:
        raise ValueError("undefined resampled ratio")
    ratios = ss / ss[:, :, :1]
    return n, counts, np.sqrt(ss[0] / counts[:, None]), ratios


def interval(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


def compare(err, names=NAMES, linked="pair", targets=TARGETS):
    n, counts, rms, ratios = estimates(err)
    avg = ratios.mean(axis=1)
    pair = names.index(linked)
    return {
        "donors": n,
        "targets": {
            k: {
                "n": counts[j],
                "rmse": dict(zip(names, rms[j], strict=True)),
                "gain": interval(100 * (1 - ratios[:, j, pair])),
            }
            for j, k in enumerate(targets)
        },
        "normalized_mse": dict(zip(names, avg[0], strict=True)),
        "gain_over": {
            name: interval(100 * (1 - avg[:, pair] / avg[:, j]))
            for j, name in enumerate(names)
            if j != pair
        },
        "omit": {
            k: 100 * (1 - np.delete(ratios[0, :, pair], j).mean())
            for j, k in enumerate(targets)
        },
    }


def swaps(model, test):
    # Independent draws at each source from other test donors with eligible
    # pairs, identical tissue and source plate. Integrate over every draw.
    groups = defaultdict(list)
    c = model.calibration
    eligible = [d for d in test if any(d.eligible(k) for k in TARGETS)]
    for i, d in enumerate(eligible):
        for s in ("blood", d.skin()):
            groups[s, d.readings[s][0]].append((i, c.residual(d, s)))
    err = np.full((len(eligible), len(TARGETS), 3), np.nan)
    for i, d in enumerate(eligible):
        other = [
            [v for h, v in groups[s, d.readings[s][0]] if h != i]
            for s in ("blood", d.skin())
        ]
        if not all(other):
            continue
        for j, k in enumerate(TARGETS):
            if not d.eligible(k):
                continue
            a = c.baseline(d, k) - d.readings[k][1]
            b = c.scales[k] * model.slopes[k][2] / 2
            expected = (a + b * sum(np.mean(x) for x in other)) ** 2 + b * b * sum(
                np.var(x) for x in other
            )
            err[i, j] = [a, a + b * sum(c.inputs(d)), np.sqrt(expected)]
    # Replacement donors also contribute errors, so give descriptive points only.
    n = int(np.isfinite(err[:, :, 0]).any(axis=1).sum())
    counts = np.isfinite(err[:, :, 0]).sum(axis=0)
    if min(counts) < 10:
        return {"donors": n, "insufficient": True}
    ss = np.nansum(err**2, axis=0)
    _, matched, swapped = (ss / ss[:, :1]).mean(axis=0)
    return {
        "donors": n,
        "pairs": counts.sum(),
        "matched": matched,
        "swapped": swapped,
        "gain": 100 * (1 - matched / swapped),
    }


def run(folder, download=False):
    train, folds, test = load(folder, download)
    full = TissueModel.fit(train, folds)
    main = compare(errors(full, test))
    gains = main["gain_over"]
    useful = bool(
        gains["nuisance"][0] >= 5
        and all(
            gains[k][1] > 0
            for k in ("nuisance", "blood", "skin", "direct_blood", "direct_skin")
        )
        and sum(row["gain"][0] > 0 for row in main["targets"].values()) >= 4
    )
    shared = useful and all(gains[k][1] > 0 for k in ("direct_pair", "quadratic"))
    return {
        "plan": hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "calibration_train": len(train),
        "calibration_test": len(test),
        "paired_train": sum(any(d.eligible(k) for k in TARGETS) for d in train),
        "pair_passed": useful,
        "shared_passed": bool(shared),
        "main": main,
        "slopes": {
            k: dict(zip(SHARED, v, strict=True)) for k, v in full.slopes.items()
        },
        "no_container": compare(
            errors(TissueModel.fit(train, folds, plates=False), test)
        ),
        "distinct": compare(
            errors(TissueModel.fit(train, folds, distinct=True), test, True)
        ),
        "swaps": swaps(full, test),
    }


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return round(float(value), 7)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = clean(run(args.directory, args.download))
    if args.check:
        if result != json.loads((HERE / "results.json").read_text()):
            raise SystemExit("Mismatch with the archive")
        print("Tissue reconstruction replay matches.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
