"""Forecast published DNA-based junction calls in projects absent from model fitting."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_junctions import estimate, prepare, project
from biotwinbench.simulators.telomere_terra import center, split, weights

from .evaluate import delta, take, tidy
from .sources import load

HERE = Path(__file__).parent
BASE = ["breaks", "base", "baseDNA", "baseFull", "offsetFull"]
PAIRS = {
    "panel": ("baseFull", "base"),
    "breaks": ("baseFull", "breaks"),
    "DNA": ("baseDNA", "base"),
    "pattern": ("baseFull", "baseDNA"),
    "offset": ("offsetFull", "baseFull"),
    "trees": ("treeFull", "tree"),
}


def losses(d, p, count=False, centered=False):
    y = np.log1p(d["events"]) if count else (d["events"] > 0).astype(float)
    w = weights(d["g"])

    def error(z):
        r = z - y
        if centered:
            r = center(r, d["g"])
        return w @ (r**2)

    return {n: error(v) for n, v in p.items()}


def effects(m):
    return {k: delta(m[a], m[b]) for k, (a, b) in PAIRS.items()}


def compare(d, p, idx):
    return effects(losses(take(d, idx), {k: v[idx] for k, v in p.items()}))


def boot(src, tgt, p, rng, n):
    a = split(src["g"])
    b = split(tgt["g"])

    def sample(ids):
        return np.concatenate([rng.choice(i, len(i)) for i in ids])

    draws = []
    for _ in range(n):
        s = take(src, sample(a))
        idx = sample(b)
        t = take(tgt, idx)
        pred = project(s, t, BASE)
        pred.update({k: p[k][idx] for k in ["tree", "treeFull"]})
        draws.append(effects(losses(t, pred)))
    return {k: list(np.percentile([v[k] for v in draws], [2.5, 97.5])) for k in PAIRS}


def swap(src, tgt, actual, rng, n):
    a, b = prepare(src, tgt)
    groups = [
        i
        for j in split(tgt["g"])
        for i in np.array_split(j[np.argsort(tgt["core"][j, 7], kind="stable")], 4)
    ]
    y = (src["events"] > 0).astype(float)
    w = weights(src["g"])
    scores = []
    for _ in range(n):
        x = b.copy()
        for i in groups:
            x[i, 49:] = b[rng.permutation(i), 49:]
        scores.append(losses(tgt, {"f": estimate(a, x, y, w, "baseFull")})["f"])
    return {
        "beaten": int(np.sum(np.array(scores) > actual)),
        "median": np.median(scores),
    }


def run(data, n=1000):
    src = take(data, data["side"] == 0)
    d = take(data, data["side"] != 0)
    if set(src["g"]) & set(d["g"]):
        raise ValueError("projects overlap")
    rng = np.random.default_rng(176)
    names = BASE + [
        "breaksDNA",
        "breaksVariants",
        "breaksFull",
        "lean",
        "leanDNA",
        "leanFull",
        "flex",
        "flexFull",
        "offset",
    ]
    pred = project(src, d, names)
    pred.update(
        {
            "tree" + k[4:]: v
            for k, v in project(
                src, d, ["base", "baseDNA", "baseFull"], model="boost"
            ).items()
        }
    )
    m = losses(d, pred)
    tc = project(src, d, ["breaks", "base", "baseDNA", "baseFull"], model="count")
    groups = {
        g: {
            "n": int(np.sum(d["g"] == g)),
            "effects": compare(d, pred, d["g"] == g),
            "omit": compare(d, pred, d["g"] != g)["panel"],
        }
        for g in np.unique(d["g"])
    }
    return tidy(
        {
            "plan": sha256((HERE / "INSERTIONS.md").read_bytes()).hexdigest(),
            "source": len(src["g"]),
            "n": len(d["g"]),
            "events": int((d["events"] > 0).sum()),
            "mse": m,
            "effects": effects(m),
            "centered": effects(losses(d, pred, centered=True)),
            "counts": losses(d, tc, True),
            "subsets": {
                k: {"n": int(idx.sum()), "effects": compare(d, pred, idx)}
                for k, idx in {
                    "JP_CN": d["side"] == 1,
                    "other": d["side"] == 2,
                    "pure": d["core"][:, 3] >= 0.7,
                    "no_truncation": d["core"][:, 9] == 0,
                }.items()
            },
            "projects": groups,
            "interval": boot(src, d, pred, rng, n),
            "shuffle": swap(src, d, m["baseFull"], rng, n - 1),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "insertions.json"
    text = (
        json.dumps(
            run(load(args.folder, args.download, junctions=True)),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    if args.check:
        if text != path.read_text():
            raise SystemExit("insertion results differ")
        print("Matched junction study.")
    else:
        path.write_text(text)
