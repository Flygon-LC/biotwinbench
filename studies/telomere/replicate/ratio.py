"""Evaluate same-person normalization across sequencing platforms."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_replicate import (
    exome_design,
    measured_contrast,
    moments,
    solve,
    tree,
)
from biotwinbench.simulators.telomere_terra import split, weights

from .evaluate import bootstrap, gain, interval, people, report, tidy
from .sources import tcga

HERE = Path(__file__).parent


def merge(panels):
    out = {
        k: np.concatenate([d[k] for d in panels.values()])
        for k in next(iter(panels.values()))
    }
    out["g"] = np.asarray(
        [name + "/" + g for name, d in panels.items() for g in d["g"]]
    )
    return out


def response(d):
    return measured_contrast(d["tumor"], d["blood"], d["g"])


def randomized(d, coef, rng):
    z = exome_design(d, "contrast")
    v = z[:, -2]
    pred = z[:, :-1] @ coef[:-1]
    sims = np.tile(np.log(d["xblood"]), (999, 1))
    for i in split(d["g"]):
        for j in np.array_split(i[np.argsort(v[i], kind="stable")], 4):
            sims[:, j] = rng.permuted(sims[:, j], axis=1)
        r = rankdata(np.log(d["xtumor"][i]) - sims[:, i], axis=1)
        sims[:, i] = np.sqrt(12) * ((r - 0.5) / len(i) - 0.5)
    return pred + sims * coef[-1]


def run_pair(s, d):
    rng = np.random.default_rng(81028)
    sw = bootstrap(s, rng, 2000)
    dw = bootstrap(d, rng, 2000)
    y = response(s)
    u = response(d)
    w = weights(d["g"])
    ridge = {}
    trees = {}
    refits = {}
    params = {}
    for key in ["context", "single", "pair", "contrast", "normalized", "alone"]:
        x = exome_design(s, key)
        z = exome_design(d, key)
        m = moments(x, y, s["g"])
        h = moments(z, u, d["g"])
        coef = solve(m.mean(0))
        params[key] = coef
        ridge[key] = (z @ coef - u) ** 2
        trees[key] = (tree(x, y, s["g"], z, d["g"]) - u) ** 2
        fits = solve(np.einsum("ij,jkl->ikl", sw, m))
        beta = np.column_stack((fits, -np.ones(len(fits))))
        refits[key] = np.einsum(
            "ij,ijk,ik->i", beta, np.einsum("ij,jkl->ikl", dw, h), beta
        )
    out = {
        "n": len(u),
        "groups": len(set(d["g"])),
        "diseases": len(set(d["site"])),
        "ridge": {k: w @ v for k, v in ridge.items()},
        "tree": {k: w @ v for k, v in trees.items()},
    }
    for name, a, b in [
        ("main", "single", "contrast"),
        ("separate", "pair", "contrast"),
        ("simple", "alone", "contrast"),
        ("context", "context", "contrast"),
        ("onlyRatio", "single", "normalized"),
        ("rawPair", "single", "pair"),
    ]:
        err = np.column_stack((ridge[a], ridge[b]))
        metrics = report(d, err) if name == "main" else {"gain": gain(w @ err)}
        metrics.update(
            refit=interval(np.column_stack((refits[a], refits[b]))),
            people=people(err, d["g"], rng),
            treeGain=gain(w @ np.column_stack((trees[a], trees[b]))),
        )
        out[name] = metrics
        if name == "main":
            sub = {}
            for k in np.unique(d["g"]):
                tag = (
                    "/".join(k.split("/")[:2]) if k.startswith(("G/", "L/")) else "all"
                )
                ix = d["g"] == k
                sub.setdefault(tag, []).append(err[ix].mean(0))
            out["strata"] = {
                k: {"groups": len(v), "gain": gain(np.mean(v, axis=0))}
                for k, v in sub.items()
            }
    err = (randomized(d, params["contrast"], rng) - u) ** 2 @ w
    out["beaten"] = int((err > out["ridge"]["contrast"]).sum())
    return out


def run(folder):
    a, _ = tcga(folder, False)
    b, _ = tcga(folder, False, reserve=True)
    return tidy(
        {
            "plan": sha256((HERE / "RATIO.md").read_bytes()).hexdigest(),
            "G": run_pair(a["L"], a["G"]),
            "L": run_pair(a["G"], a["L"]),
            "additional": run_pair(merge(a), merge(b)),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "ratio.json"
    txt = json.dumps(run(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("contrast differs")
        print("Matched normalization and additional donors.")
    else:
        path.write_text(txt)
