"""Held-out project tests of DNA-to-RNA transfer."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_terra import center, fit, split, weights

from .sources import load

HERE = Path(__file__).parent
PRIMARY = ["context", "both", "two", "plusTumor", "plusNormal", "tumor", "ratio"]
PAIRS = {
    "DNA": ("both", "context"),
    "zero": ("both", "zero"),
    "host": ("both", "plusTumor"),
    "tumor": ("both", "plusNormal"),
    "context": ("both", "two"),
    "ratio": ("both", "ratio"),
    "tree": ("treeDNA", "tree"),
}


def take(d, i):
    return {k: v[i] for k, v in d.items()}


def target(d, key):
    if key == "ranks":
        y = np.empty(len(d["g"]))
        for i in split(d["g"]):
            y[i] = rankdata(d["rna"][i]) / len(i)
        return y
    if key == "detected":
        return (d["rna"] > 0).astype(float)
    return d[key]


def errors(train, test, names, *, key="rna", penalty=0.1):
    y = target(train, key)
    obs = center(target(test, key), test["g"])
    out = {"zero": obs**2}
    for k in names:
        name = {"tree": "context", "treeDNA": "both"}.get(k, k)
        model = fit(train, y, name, penalty, tree=k.startswith("tree"))
        out[k] = (model.predict(test) - obs) ** 2
    return out


def delta(a, b):
    return 100 * (1 - a / b)


def means(e, g):
    w = weights(g)
    return {k: w @ v for k, v in e.items()}


def compare(m):
    return delta(m["both"], m["context"])


def basic(train, test, **kw):
    return compare(means(errors(train, test, ["context", "both"], **kw), test["g"]))


def boot(train, test, e, rng):
    a = split(train["g"])
    b = split(test["g"])

    def sample(groups):
        return np.concatenate([rng.choice(i, len(i)) for i in groups])

    rows = []
    for _ in range(1000):
        source = take(train, sample(a))
        j = sample(b)
        dest = take(test, j)
        loss = errors(source, dest, PRIMARY)
        for k in ("tree", "treeDNA"):
            loss[k] = e[k][j]
        rows.append(means(loss, dest["g"]))
    return {
        k: list(np.percentile([delta(m[v], m[u]) for m in rows], [2.5, 97.5]))
        for k, (v, u) in PAIRS.items()
    }


def shuffle(train, test, base, rng):
    model = fit(train, train["rna"], "both")
    groups = [
        i
        for j in split(test["g"])
        for i in np.array_split(j[np.argsort(test["core"][j, 3], kind="stable")], 2)
    ]
    y = center(test["rna"], test["g"])
    w = weights(test["g"])
    out = []
    for _ in range(999):
        z = test["dna"].copy()
        for ids in groups:
            z[ids] = test["dna"][rng.permutation(ids)]
        out.append(w @ ((model.predict({**test, "dna": z}) - y) ** 2))
    return {
        "beaten": int(np.sum(out > np.float64(base))),
        "median_loss": np.median(out),
    }


def run(train, test):
    g = test["g"]
    rng = np.random.default_rng(523)
    e = errors(
        train, test, [*PRIMARY, "tree", "treeDNA", "rich", "richDNA", "lean", "leanDNA"]
    )
    m = means(e, g)
    contrasts = {k: delta(m[a], m[b]) for k, (a, b) in PAIRS.items()}
    intervals = boot(train, test, e, rng)
    groups = {}
    for i in split(g):
        losses = {k: v[i].mean() for k, v in e.items()}
        groups[g[i[0]]] = {"n": len(i), "gain": compare(losses), "mse": losses}
    pure = test["core"][:, 3] >= 0.7
    pure = np.concatenate([i[pure[i]] for i in split(g) if pure[i].sum() >= 8])
    checks = {
        "highPurity": basic(train, take(test, pure)) if len(pure) else None,
        "nPure": len(pure),
        "rich": delta(m["richDNA"], m["rich"]),
        "lean": delta(m["leanDNA"], m["lean"]),
        "weakPenalty": basic(train, test, penalty=0.01),
        "strongPenalty": basic(train, test, penalty=1.0),
        **{k: basic(train, test, key=k) for k in ["ranks", "detected", "other"]},
    }
    return {
        "source": len(train["g"]),
        "n": len(g),
        "mse": m,
        "effects": contrasts,
        "interval": intervals,
        "sensitivity": checks,
        "shuffle": shuffle(train, test, m["both"], rng),
        "projects": groups,
        "omitTraining": {
            k: basic(take(train, train["g"] != k), test) for k in np.unique(train["g"])
        },
        "omitTest": {
            k: compare(means({n: z[g != k] for n, z in e.items()}, g[g != k]))
            for k in np.unique(g)
        },
    }


def tidy(v):
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [tidy(x) for x in v]
    return round(float(v), 7) if isinstance(v, float) else v


def evaluate(data):
    side = data["side"]
    out = {"plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest()}
    for name, a, b in [
        ("A to B", side == 0, side == 1),
        ("B to A", side == 1, side == 0),
        ("US to Europe", side != 2, side == 2),
    ]:
        out[name] = run(take(data, a), take(data, b))
    return tidy(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "results.json"
    text = (
        json.dumps(
            evaluate(load(args.folder, args.download)), allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("results differ")
        print("Matched RNA study.")
    else:
        path.write_text(text)
