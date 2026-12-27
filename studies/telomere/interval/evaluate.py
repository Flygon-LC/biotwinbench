"""Score longitudinal forecasts across studies. Report only aggregate metrics."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_interval import (
    design,
    neighbors,
    predict,
    profile,
    tune,
)

from .sources import digest, read, verify

ROOT = Path(__file__).parent
PLAN = "2f7513978accdf30a07d8158d0b4c8527b8f6cc08cd22114aa677400a4ca13c6"
GROUPS = {
    "primary": ["ATRX", "ACD", "DAXX", "BLM", "BRCA1"],
    "copy": ["POLE", "POLD1"],
    "extra": ["TERT", "FANCM"],
}


def loss(errors):
    return np.nanmean(errors**2, axis=-2)


def gain(ref, test):
    return 100 * (1 - np.mean(test, axis=-1) / np.mean(ref, axis=-1))


def bounds(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def summarize(y, pred, swaps, boots, rng):
    error = {k: v - y for k, v in pred.items()}
    mse = {k: loss(v) for k, v in error.items()}
    diff = gain(mse["correlation"], mse["mapped"])
    idx = rng.integers(len(y), size=(2000, len(y)))
    sample = {k: loss(v[idx]) for k, v in error.items()}
    base = mse["correlation"]
    m = mse["mapped"]
    shifted = [np.mean(loss(v - y)) for v in swaps]
    return {
        "n": len(y),
        "counts": np.isfinite(y).sum(0).tolist(),
        "mse": mse,
        "gain": diff,
        "interval": bounds(gain(sample["correlation"], sample["mapped"])),
        "refit_interval": bounds(boots),
        "wrong_as_good": int(np.sum(np.array(shifted) <= np.mean(m) + 1e-12)),
        "swaps": len(swaps),
        "drop": [gain(np.delete(base, i), np.delete(m, i)) for i in range(len(m))],
    }


def prepare(co, loc, group):
    targets = GROUPS[group]
    keys = list(co) if group != "extra" else ["153470", "87411", "59515", "59515_late"]
    genes = sorted(set.intersection(set(loc), *[set(co[k][0]) for k in keys]))
    x = np.nan_to_num(
        np.vstack([np.column_stack([co[k][0][g] for g in genes]) for k in keys])
    )
    labels = {
        k: np.column_stack(
            [np.where(np.isfinite(co[k][0][g]), co[k][1][g], np.nan) for g in targets]
        )
        for k in keys
    }
    y = labels.pop(keys[0])
    if not np.isfinite(y).all():
        raise ValueError("missing training labels")
    return genes, x, y, labels


def run(co, loc, group):
    targets = GROUPS[group]
    genes, x, y, labels = prepare(co, loc, group)
    n, _d = y.shape
    train = np.arange(n)
    bg = x @ x[:n].T
    w = tune(x[:n], y, targets, genes, loc, bg[:n])
    print(group, len(genes), w, flush=True)

    def features(g, anchor):
        return design(
            x, n, genes, loc, g, anchor, profile(x, genes.index(g), train), bg
        )

    designs = [features(g, g) for g in targets]

    def fit(model, rows):
        return np.column_stack(
            [predict(*f, y[:, j], rows, w[model])[n:] for j, f in enumerate(designs)]
        )

    preds = {k: fit(k, train) for k in w}
    preds["persistence"] = x[n:, [genes.index(g) for g in targets]]
    wrong = {
        (j, h): predict(*features(g, h), y[:, j], train, w["mapped"])[n:]
        for j, g in enumerate(targets)
        for h in targets
        if g != h
    }
    swaps = [
        np.column_stack([wrong[j, h] for j, h in enumerate(p)])
        for p in itertools.permutations(targets)
        if all(g != h for g, h in zip(targets, p, strict=True))
    ]
    slices = {}
    offset = 0
    for k, v in labels.items():
        slices[k] = slice(offset, offset + len(v))
        offset += len(v)
    rng = np.random.default_rng(4702)
    boots = {k: [] for k in labels}
    for _ in range(500):
        rows = rng.integers(n, size=n)
        ref = fit("correlation", rows)
        test = fit("mapped", rows)
        for k, v in labels.items():
            idx = rng.integers(len(v), size=len(v))
            boots[k].append(
                gain(loss((ref[slices[k]] - v)[idx]), loss((test[slices[k]] - v)[idx]))
            )
    reports = {
        k: summarize(
            labels[k],
            {m: p[s] for m, p in preds.items()},
            [v[s] for v in swaps],
            boots[k],
            rng,
        )
        for k, s in slices.items()
    }
    for k, v in reports.items():
        print(
            k,
            round(v["gain"], 2),
            np.round(v["refit_interval"], 2),
            v["wrong_as_good"],
            flush=True,
        )
    return {
        "n": n,
        "targets": targets,
        "p": len(genes),
        "sizes": [list(map(len, neighbors(genes, loc, g, g))) for g in targets],
        "weights": w,
        "reports": reports,
    }


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v) for v in x]
    if isinstance(x, float):
        return round(x, 9)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if digest(ROOT / "PLAN.md") != PLAN:
        raise ValueError("plan changed")
    co, loc = read(
        verify(a.folder, a.download),
        list(itertools.chain.from_iterable(GROUPS.values())),
    )
    scores = rounded({g: run(co, loc, g) for g in GROUPS})
    data = json.dumps(scores, allow_nan=False, indent=2) + "\n"
    if a.output:
        a.output.write_text(data)
    elif data != (ROOT / "results.json").read_text():
        raise ValueError("results changed")
    else:
        print("Interval forecasts reproduced")


if __name__ == "__main__":
    main()
