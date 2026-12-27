"""How much does the observed junction signal depend on which projects transfer?"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_junctions import (
    estimate,
    prepare,
    project,
)
from biotwinbench.simulators.telomere_terra import split, weights

from .evaluate import delta, take, tidy
from .sources import load

HERE = Path(__file__).parent
MODELS = ["lean", "leanDNA", "leanFull"]
PAIRS = {
    "mixture": ("mixFull", "mix"),
    "DNA": ("mixDNA", "mix"),
    "patterns": ("mixFull", "mixDNA"),
    "logistic": ("leanFull", "lean"),
    "tree": ("treeFull", "tree"),
    "broad": ("baseFull", "base"),
    "breaks": ("mixFull", "breaks"),
}


def permutation(s, t, score, rng):
    a, b = prepare(s, t)
    w = weights(s["g"])
    y = (s["events"] > 0).astype(float)
    groups = np.array_split(np.argsort(score, kind="stable"), 4)
    # Stack shuffled predictions. Training features and scaling stay frozen.
    stack = np.tile(b, (999, 1, 1))
    for sample in stack:
        for i in groups:
            sample[i, 49:] = b[rng.permutation(i), 49:]
    z = stack.reshape(-1, b.shape[1])
    p = estimate(a, z, y, w, "leanFull")
    q = estimate(a, z, y, w, "leanFull", model="boost")
    return np.mean((((p + q) / 2).reshape(999, -1) - (t["events"] > 0)) ** 2, axis=1)


def effects(m):
    return {k: delta(m[a], m[b]) for k, (a, b) in PAIRS.items()}


def refit(data, ids, rng):
    groups = sorted(ids, key=lambda i: (-len(i), data["g"][i[0]]))
    folds = [groups[j::5] for j in range(5)]

    def stack(i, groups):
        d = take(data, np.concatenate([groups[h] for h in i]))
        # Distinct cluster copies get separate weights.
        d["g"] = np.repeat(np.arange(len(i)), [len(groups[h]) for h in i])
        return d

    results = []
    for rep in range(401):
        picks = [
            list(range(len(f))) if rep == 0 else rng.integers(len(f), size=len(f))
            for f in folds
        ]
        loss = np.zeros(2)
        for k, f in enumerate(folds):
            test = stack(picks[k], f)
            train_ids = [folds[j][h] for j in range(5) if j != k for h in picks[j]]
            train = stack(range(len(train_ids)), train_ids)
            out = project(train, test, ["lean", "leanFull"])
            for j, key in enumerate(["lean", "leanFull"]):
                loss[j] += (
                    len(f)
                    * weights(test["g"])
                    @ ((out[key] - (test["events"] > 0)) ** 2)
                )
        results.append(delta(loss[1], loss[0]))
    return {
        "gain": results[0],
        "interval": list(np.percentile(results[1:], [2.5, 97.5])),
    }


def run(d):
    rng = np.random.default_rng(601)
    ids = split(d["g"])
    rows = {}
    shuffles = []
    for i in ids:
        name = d["g"][i[0]]
        s = take(d, d["g"] != name)
        t = take(d, i)
        p = project(s, t, [*MODELS, "breaks", "base", "baseFull"])
        for k, v in project(s, t, MODELS, model="boost").items():
            p["tree" + k[4:]] = v
            p["mix" + k[4:]] = (v + p[k]) / 2
        y = (t["events"] > 0).astype(float)
        m = {k: np.mean((v - y) ** 2) for k, v in p.items()}
        rows[name] = {
            "n": len(i),
            "side": int(t["side"][0]),
            "observed": y.mean(),
            "predicted": p["mixFull"].mean(),
            "mse": m,
            "centered": {k: (v - y).var() for k, v in p.items()},
            "effects": effects(m),
        }
        shuffles.append(permutation(s, t, p["mix"], rng))
    values = list(rows.values())

    def agg(data, key="mse", pooled=False):
        return {
            k: np.average(
                [r[key][k] for r in data],
                weights=[r["n"] if pooled else 1 for r in data],
            )
            for k in values[0][key]
        }

    m = agg(values)
    mult = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=5000)
    sample = {k: mult @ np.array([r["mse"][k] for r in values]) / len(ids) for k in m}
    shuffled = np.mean(shuffles, axis=0)
    return tidy(
        {
            "plan": sha256((HERE / "ROTATION.md").read_bytes()).hexdigest(),
            "mse": m,
            "effects": effects(m),
            "interval": {
                k: list(np.percentile(v, [2.5, 97.5]))
                for k, v in effects(sample).items()
            },
            "centered": effects(agg(values, "centered")),
            "pooled": effects(agg(values, pooled=True)),
            "observed": np.mean([r["observed"] for r in values]),
            "predicted": np.mean([r["predicted"] for r in values]),
            "groups": {
                str(k): effects(agg([r for r in values if r["side"] == k]))
                for k in range(3)
            },
            "omission": [
                effects(agg(values[:k] + values[k + 1 :]))["mixture"]
                for k in range(len(ids))
            ],
            "shuffle": {
                "beaten": int(np.sum(shuffled > m["mixFull"])),
                "median": np.median(shuffled),
            },
            "refit": refit(d, ids, rng),
            "projects": rows,
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "rotation.json"
    text = (
        json.dumps(run(load(args.folder, junctions=True)), allow_nan=False, indent=2)
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("rotation differs")
        print("Matched project rotation.")
    else:
        path.write_text(text)
