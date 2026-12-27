"""Cross-assay transfer with disease-level sampling and exact linear refits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_replicate import (
    design,
    moments,
    solve,
    target,
    tree,
)
from biotwinbench.simulators.telomere_terra import split, weights

from .sources import pcawg, tcga

HERE = Path(__file__).parent


def tidy(obj):
    if isinstance(obj, dict):
        return {str(k): tidy(v) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [tidy(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 7)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def gain(err):
    return 100 * (1 - err[..., 1] / err[..., 0])


def interval(err):
    return np.percentile(gain(err), [2.5, 97.5])


def bootstrap(d, rng, n):
    """Resample disease labels while preserving equal weight across sampled groups."""
    i = [v[0] for v in split(d["g"])]
    _, a = np.unique(d["site"][i], return_inverse=True)
    k = a.max() + 1
    w = rng.multinomial(k, np.ones(k) / k, n)[:, a]
    return w / w.sum(1, keepdims=True)


def people(losses, g, rng, n=2000):
    out = np.zeros((n, 2))
    groups = split(g)
    for i in groups:
        out += losses[rng.choice(i, (n, len(i)))].mean(axis=1)
    return interval(out / len(groups))


def report(d, losses):
    groups = split(d["g"])
    avg = np.array([losses[i].mean(0) for i in groups])
    first = [i[0] for i in groups]
    sites = d["site"][first]
    q = d["cov"][:, 3] >= 0.7
    pure = [losses[i[q[i]]].mean(0) for i in groups if q[i].sum() >= 5]
    return {
        "mse": avg.mean(0),
        "gain": gain(avg.mean(0)),
        "wins": sum(gain(avg) > 0),
        "effects": dict(zip(d["g"][first], gain(avg), strict=True)),
        "omit": {s: gain(avg[sites != s].mean(0)) for s in np.unique(sites)},
        "centers": {
            k: gain(avg[d["joint"][first] == joint].mean(0))
            for k, joint in [("same", True), ("different", False)]
            if np.any(d["joint"][first] == joint)
        },
        "highPurity": gain(np.mean(pure, axis=0)) if pure else None,
        "pureGroups": len(pure),
    }


def compare(
    s, d, ex_s, ex_d, ys="tumor", yd="tumor", *, keep=(), basic=False, main=False
):
    rng = np.random.default_rng(812)
    sw = bootstrap(s, rng, 2000)
    dw = bootstrap(d, rng, 2000)
    y = target(s, ys)
    u = target(d, yd)
    if ys in (*keep, ex_s) or yd in (*keep, ex_d):
        raise ValueError("outcome input")
    errors = []
    preds = []
    trees = []
    for active in [False, True]:
        x = design(s, not basic, keep + ((ex_s,) if active else ()))
        z = design(d, not basic, keep + ((ex_d,) if active else ()))
        m = moments(x, y, s["g"])
        h = moments(z, u, d["g"])
        coef = solve(m.mean(0))
        preds.append(z @ coef)
        if main:
            trees.append(tree(x, y, s["g"], z, d["g"]))
        fits = solve(np.einsum("ij,jkl->ikl", sw, m))
        beta = np.column_stack((fits, -np.ones(len(fits))))
        err = np.einsum("ij,ijk,ik->i", beta, np.einsum("ij,jkl->ikl", dw, h), beta)
        errors.append(err)
    losses = (np.column_stack(preds) - u[:, None]) ** 2
    out = report(d, losses)
    out.update(
        refit=interval(np.column_stack(errors)),
        people=people(losses, d["g"], rng),
        slope=coef[-1],
    )
    if main:
        out["tree"] = gain(
            weights(d["g"]) @ ((np.column_stack(trees) - u[:, None]) ** 2)
        )
        v = z[:, -1]
        sims = np.tile(v, (999, 1))
        for i in split(d["g"]):
            for j in np.array_split(i[np.argsort(preds[0][i], kind="stable")], 4):
                sims[:, j] = rng.permuted(sims[:, j], axis=1)
        scores = (preds[1] - u + coef[-1] * (sims - v)) ** 2 @ weights(d["g"])
        out["beaten"] = int((scores > out["mse"][1]).sum())
    return out


def run(folder, download):
    train = pcawg(folder, download)
    data, counts = tcga(folder, download)
    result = {
        "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "counts": counts,
        "source": [len(train["g"]), len(set(train["site"]))],
    }
    for k, d in data.items():
        peer = data["L" if k == "G" else "G"]
        result[k] = {
            "n": len(d["g"]),
            "groups": len(set(d["g"])),
            "diseases": len(set(d["site"])),
            "centersMatched": int(d["joint"].sum()),
            "cross": compare(train, d, "blood", "xblood", main=True),
            "same": compare(train, d, "blood", "blood"),
            "reverse": compare(train, d, "blood", "blood", yd="xtumor"),
            "bothX": compare(train, d, "blood", "xblood", yd="xtumor"),
            "minimal": compare(train, d, "blood", "xblood", basic=True),
            "other": compare(peer, d, "xblood", "xblood"),
            "givenTumor": compare(peer, d, "xblood", "xblood", keep=("xtumor",)),
            "givenBlood": compare(peer, d, "xblood", "xblood", keep=("blood",)),
        }
    return tidy(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "results.json"
    txt = json.dumps(run(args.folder, args.download), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("replicate study changed")
        print("Matched replicate study.")
    else:
        path.write_text(txt)
