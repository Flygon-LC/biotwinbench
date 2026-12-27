"""Transport Costa Rican fits to subsequent US survey exams."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_crossing import train

from .evaluate import draw, gain, interval, summary, tidy
from .sources import load, usa, verify


def subset(x, cols):
    v = x.copy()
    # Hold omitted assays constant so their log columns vanish exactly.
    for i in (7, 8, 9):
        if i not in cols:
            v[:, i] = 1
    return v


def refits(cr):
    models = {}
    for mode in ("plain", "rich", "boost"):
        for n in [0, 1, 2, 3] if mode == "plain" else [0, 3]:
            for cols in combinations((7, 8, 9), n):
                key = mode + "".join("CKG"[j - 7] for j in cols)
                model, h = train(
                    subset(cr[:, :11], cols), cr[:, 11], "FB" if n else "F", mode
                )
                models[key] = (model, cols, h)
    return models


def test(data, models):
    y = data[:, 11]
    idx = draw(data, 2000, np.random.default_rng(677))
    metrics = {}
    losses = {}
    replicates = {}
    for key, (model, cols, _) in models.items():
        if "T" in model.blocks:
            raise ValueError("No T/S assay in later waves")
        pred = model.risk(subset(data[:, :11], cols))
        metrics[key] = summary(y, pred)
        loss = (pred - y) ** 2
        losses[key] = loss.mean()
        replicates[key] = np.array([loss[i].mean() for i in idx])
    contrasts = {}
    for kind, keys in [
        ("plain", ["plain"]),
        ("rich", ["rich"]),
        ("boost", ["boost"]),
        ("single", ["plainC", "plainK", "plainG"]),
        ("pair", ["plainCK", "plainCG", "plainKG"]),
    ]:
        full = (kind if kind in ("boost", "rich") else "plain") + "CKG"
        best = min(keys, key=losses.get)
        contrasts[kind] = {
            "control": best,
            "gain": gain(losses[full], losses[best]),
            "interval": interval(
                gain(replicates[full], np.min([replicates[k] for k in keys], axis=0))
            ),
        }
    return {
        "n": len(y),
        "events": int(y.sum()),
        "metrics": metrics,
        "comparisons": contrasts,
    }


def evaluate(folder, download):
    _, c, _ = load(folder, download)
    verify(folder, download, "later_inputs.json")
    models = refits(c[c[:, 0] < 85])
    out = {"tuning": {k: h for k, (_, _, h) in models.items()}}
    all_rows = []
    for year in range(2003, 2011, 2):
        d = np.array(list(usa(folder, year)), float)
        all_rows.append(d)
        out[str(year)] = test(d[d[:, 0] < 80], models)
        if year == 2009:
            out["2009_all"] = test(d, models)
    pooled = np.vstack(all_rows)
    out["pooled"] = test(pooled[pooled[:, 0] < 80], models)
    out["pooled_all"] = test(pooled, models)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = Path(__file__).with_name("later.json")
    output = (
        json.dumps(
            tidy(evaluate(args.folder, args.download)), allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        if output != path.read_text():
            raise SystemExit("later results differ")
        print("Later waves matched.")
    else:
        path.write_text(output)
