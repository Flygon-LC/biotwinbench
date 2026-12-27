"""Separate survival check. Project-balanced comparable pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_contrast import Ordering, score

from .sources import load

HERE = Path(__file__).parent
N = 1000


def diff(scores):
    return {
        k: scores[k][0] - scores["both"][0]
        for k in ("context", "host", "tumor", "ratio", "basic", "interact")
    }


def run(d, j):
    model = Ordering(d, j)
    out = {
        "test": {
            k: [len(s), int(sum(model.data["event"][s])), len(model.test_pairs[k][0])]
            for k, s in model.test.items()
        }
    }
    pred, base = model.fit()
    out["scores"] = base
    out["gains"] = diff(base)
    out["by_project"] = {}
    for k, (a, b) in model.test_pairs.items():
        out["by_project"][k] = {
            name: score(z, (a, b, np.ones(len(a)) / len(a))) for name, z in pred.items()
        }
    out["alt"] = Ordering(d, j, "alt").fit()[1]
    out["penalties"] = {str(p): model.fit(penalty=p)[1] for p in (0.01, 1.0)}
    rng = np.random.default_rng(48936)
    skips = 0
    res = []
    while len(res) < N:
        try:
            _, v = model.fit(rng, models=["context", "tumor", "host", "both"])
        except ValueError as e:
            if str(e) != "Project without comparisons" or skips > 3 * N:
                raise
            skips += 1
            continue
        res.append({k: v[k][0] - v["both"][0] for k in ["context", "tumor", "host"]})
    out["skips"] = skips
    out["bounds"] = {k: np.percentile([r[k] for r in res], [2.5, 97.5]) for k in res[0]}
    print(j, base["both"], out["gains"], out["bounds"], skips, flush=True)
    return out


def write(out, name, check):
    def rounded(a):
        if isinstance(a, str):
            return a
        if isinstance(a, dict):
            return {str(k): rounded(v) for k, v in a.items()}
        if isinstance(a, (list, np.ndarray, tuple)):
            return [rounded(v) for v in a]
        if isinstance(a, (float, np.floating)):
            return round(float(a), 7)
        return int(a)

    file = HERE / name
    text = json.dumps(rounded(out), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if check:
        if file.read_text() != text:
            raise ValueError(name + " changed")
        print(name, "verified.")
    else:
        file.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = load(args.folder)
    write(
        {"bootstrap": N, "forward": run(data, 1), "reverse": run(data, 0)},
        "ordering.json",
        args.check,
    )
