"""Assess whether shifts between sequencing methods track each other."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_replicate import (
    design,
    moments,
    paired_design,
    solve,
    target,
    tree,
)
from biotwinbench.simulators.telomere_terra import split, weights

from .evaluate import bootstrap, gain, interval, people, report, tidy
from .ratio import merge
from .sources import pcawg, tcga

HERE = Path(__file__).parent


def fit_compare(s, d, kind):
    rng = np.random.default_rng(831)
    sw = bootstrap(s, rng, 2000)
    dw = bootstrap(d, rng, 2000)
    y = target(s, "tumor")
    obs = target(d, "tumor")
    if kind == "disagreement":
        y -= target(s, "xtumor")
        obs -= target(d, "xtumor")
    losses = {}
    refits = {}
    trees = {}
    w = weights(d["g"])
    keys = (
        ["same", "cross"]
        if kind == "frozen"
        else ["mean", "same", "cross", "raw", "difference"]
    )
    if kind == "disagreement":
        keys.append("alone")
    for key in keys:
        if kind == "frozen":
            x = design(s, extra=("blood",))
            z = design(d, extra=("blood" if key == "same" else "xblood",))
        else:
            x = paired_design(s, key, kind == "correction")
            z = paired_design(d, key, kind == "correction")
        src = moments(x, y, s["g"])
        dest = moments(z, obs, d["g"])
        coef = solve(src.mean(0))
        losses[key] = (z @ coef - obs) ** 2
        ref = solve(np.einsum("ij,jkl->ikl", sw, src))
        beta = np.column_stack((ref, -np.ones(len(ref))))
        refits[key] = np.einsum(
            "ij,ijk,ik->i", beta, np.einsum("ij,jkl->ikl", dw, dest), beta
        )
        if key in ("mean", "difference"):
            trees[key] = (tree(x, y, s["g"], z, d["g"]) - obs) ** 2
        if key == "mean":
            baseline = z @ coef
        if key == "difference":
            changes = z[:, -1]
            null = np.tile(changes, (999, 1))
            for i in split(d["g"]):
                for j in np.array_split(i[np.argsort(baseline[i], kind="stable")], 4):
                    null[:, j] = rng.permuted(null[:, j], axis=1)
            shuffled = ((z @ coef - obs + coef[-1] * (null - changes)) ** 2) @ w
    main = "cross" if kind == "frozen" else "difference"
    primary = "same" if kind == "frozen" else "mean"
    results = {}
    for k, err in losses.items():
        if k == main:
            continue
        e = np.column_stack((err, losses[main]))
        r = report(d, e) if k == primary else {"gain": gain(w @ e)}
        r.update(
            people=people(e, d["g"], rng),
            refit=interval(np.column_stack((refits[k], refits[main]))),
        )
        results[k] = r
    if kind != "frozen":
        results["mean"]["tree"] = gain(
            w @ np.column_stack((trees["mean"], trees["difference"]))
        )
        results["mean"]["beaten"] = int(sum(shuffled > w @ losses["difference"]))
    return results


def run(folder):
    a, _ = tcga(folder, False)
    s = pcawg(folder, False)
    other, _ = tcga(folder, False, reserve=True)
    out = {"plan": sha256((HERE / "DISAGREEMENT.md").read_bytes()).hexdigest()}
    for name, src, dest in [
        ("G", a["L"], a["G"]),
        ("L", a["G"], a["L"]),
        ("additional", merge(a), merge(other)),
    ]:
        out[name] = {
            k: fit_compare(src, dest, k) for k in ["disagreement", "correction"]
        }
        out[name]["frozen"] = fit_compare(s, dest, "frozen")["same"]
    return tidy(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "disagreement.json"
    txt = json.dumps(run(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("measurement check differs")
        print("Matched measurement disagreement.")
    else:
        path.write_text(txt)
