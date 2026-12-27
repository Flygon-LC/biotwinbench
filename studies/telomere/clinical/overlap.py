"""Separate RNA accessions in the Meeser tables without identifying participants."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from . import routes
from .evaluate import HERE, clean

PLAN = "23b161201fd797506a38a1b932f7e3f68c19d45d44734f7ad2c49e3fdba6d92e"


def matrices(batch, selected):
    d, y = routes.make(batch, 5)
    known = (batch[:, 7] >= 5 * 365.25) | ((batch[:, 7] >= 0) & (batch[:, 8] == 1))
    use = selected[known]
    x = d["clinical"][use]
    i, j = np.triu_indices(x.shape[1], 1)
    return (
        {
            "clinical": x,
            "content": d["content"][use],
            "products": np.c_[x, x[:, i] * x[:, j]],
        },
        d["rna"][use, -1],
        y[use],
    )


def check(a, b, group=None):
    rng = np.random.default_rng(972)

    def compare(x, z, index, details=False):
        u, t, y = matrices(x, np.ones(len(x), bool))
        v, r, h = matrices(z, index)
        if len(np.unique(h)) < 2 or len(np.unique(y)) < 2:
            return None
        out = {}
        for key in [*u, *(["tuned"] if details else [])]:
            k = key if key != "tuned" else "clinical"

            def score(m, n, key=key):
                ones = np.ones(len(y))
                penalty = 0.05 if key != "tuned" else sim.tune(m, y, ones)
                pred = sim.fit(m, y, ones, penalty).probability(n)
                return sim.measure(h, np.ones(len(h)), pred)

            old = score(u[k], v[k])
            new = score(np.c_[u[k], t], np.c_[v[k], r])
            out[key] = {
                "gain": 100 * (1 - new["brier"] / old["brier"]),
                "auc_change": new["auc"] - old["auc"],
            }
            if details:
                out[key].update(base=old, linked=new)
        if details:
            out["known"] = len(h)
        return out

    if group is None:
        group = np.ones(len(b), bool)
    result = compare(a, b, group, True)
    blocks = [np.flatnonzero(mask) for mask in (group, ~group) if mask.any()]
    draws = []
    for _ in range(2000):
        x = a[rng.integers(len(a), size=len(a))]
        idx = np.concatenate([rng.choice(g, len(g)) for g in blocks])
        d = compare(x, b[idx], group[idx])
        if d is not None:
            draws.append(d)
    result["draws"] = len(draws)
    for key in draws[0]:
        for metric in ("gain", "auc_change"):
            result[key][metric + "_range"] = np.quantile(
                [d[key][metric] for d in draws], [0.025, 0.975]
            ).tolist()
    return result


def run(folder, download):
    if sha256((HERE / "OVERLAP.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, b, s = routes.load(folder, download, with_series=True)
    results = {"plan": PLAN, "all": check(a, b), "reverse": check(b, a)}
    for source in sorted(set(s)):
        results[source] = check(a, b, s == source)
        results[source + "_rerank"] = check(a, b[s == source])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    target = HERE / "overlap.json"
    if args.check:
        if content != target.read_text():
            raise SystemExit("Series comparison changed")
        print("Series comparison reproduced.")
    else:
        target.write_text(content)
