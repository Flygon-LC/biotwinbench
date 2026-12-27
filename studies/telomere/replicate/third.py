"""Check matched high-coverage, low-pass and exome measurements."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_replicate import (
    design,
    moments,
    relative,
    solve,
    target,
)
from biotwinbench.simulators.telomere_terra import weights

from .evaluate import bootstrap, compare, interval, people, report, tidy
from .sources import pcawg, tcga

HERE = Path(__file__).parent


def agreement(d):
    t, b, x, y = (target(d, k) for k in ["tumor", "blood", "xtumor", "xblood"])
    a, c = [
        relative(np.log(d[k] / d[h]), d["g"])
        for k, h in [("tumor", "blood"), ("xtumor", "xblood")]
    ]
    w = weights(d["g"])

    def corr(x, y):
        return (w @ (x * y)) / np.sqrt((w @ (x * x)) * (w @ (y * y)))

    return {
        "n": len(t),
        "groups": len(np.unique(d["g"])),
        "blood": corr(b, y),
        "tumor": corr(t, x),
        "withinA": corr(t, b),
        "withinB": corr(x, y),
        "crossA": corr(t, y),
        "crossB": corr(x, b),
        "ratio": corr(a, c),
    }


def head_to_head(s, d, e):
    rng = np.random.default_rng(661)
    sw = bootstrap(s, rng, 2000)
    dw = bootstrap(d, rng, 2000)
    x = design(s, extra=("blood",))
    m = moments(x, target(s, "tumor"), s["g"])
    main = solve(m.mean(0))
    fits = solve(np.einsum("ij,jkl->ikl", sw, m))
    beta = np.column_stack([fits, -np.ones(len(fits))])
    obs = target(d, "tumor")
    losses = []
    boot = []
    for u in (e, d):
        z = design(u, extra=("xblood",))
        losses.append((z @ main - obs) ** 2)
        h = np.einsum("ij,jkl->ikl", dw, moments(z, obs, u["g"]))
        boot.append(np.einsum("ij,ijk,ik->i", beta, h, beta))
    err = np.column_stack(losses)
    return {
        **report(d, err),
        "refit": interval(np.column_stack(boot)),
        "people": people(err, d["g"], rng),
    }


def run(folder):
    training = pcawg(folder, False)
    data, _ = tcga(folder, False)
    more, counts = tcga(folder, False, third=True)
    a, d = more["genomes"], more["three"]
    e = {**d, "xblood": d["exome"], "xtumor": d["exome_tumor"]}
    return tidy(
        {
            "plan": sha256((HERE / "THIRD.md").read_bytes()).hexdigest(),
            "counts": counts,
            "correlations": {
                k: agreement(v) for k, v in {**data, **more, "threeX": e}.items()
            },
            "lowToDeep": compare(training, a, "blood", "xblood", main=True),
            "deepToLow": compare(training, a, "blood", "blood", yd="xtumor", main=True),
            "matched": {
                k: compare(training, v, "blood", h, main=True)
                for k, v, h in [
                    ("G", d, "blood"),
                    ("L", d, "xblood"),
                    ("X", e, "xblood"),
                ]
            },
            "lowOverExome": head_to_head(training, d, e),
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "third.json"
    txt = json.dumps(run(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if txt != path.read_text():
            raise SystemExit("third study changed")
        print("Matched three-method check.")
    else:
        path.write_text(txt)
