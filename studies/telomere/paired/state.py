"""Transport a single published log contrast, calibrating the nuisance terms locally."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_paired as sim
from studies.telomere.colonylink.evaluate import compare
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, SEED
from .sources import load

OFFSET = np.log(3.31 / 2.66)
PLAN = "1ea7bc359cb54d9118bf4a741cf356970bc4a0e088bd3271344f4b83485405c6"


def compare_offset(x, y, status, folds, quadratic):
    rng = np.random.default_rng(SEED)
    d = status * OFFSET
    base = sim.crossfit(x, y, folds, quadratic) - y
    offset = sim.crossfit(x, y - d, folds, quadratic) - (y - d)
    free = sim.crossfit(np.column_stack((x, status)), y, folds, quadratic) - y
    mixed = np.empty((999, len(y)))
    for k in np.unique(folds):
        mask = folds == k
        mixed[:, mask] = rng.permuted(np.tile(d[mask], (999, 1)), axis=1)
    err = (offset - d + mixed) ** 2
    return {
        "n": len(y),
        "increment": compare(base**2, offset**2),
        "vs_free": compare(free**2, offset**2),
        "free_increment": compare(base**2, free**2),
        "shuffle_fraction_worse": (err.mean(1) > (offset**2).mean() + 1e-14).mean(),
        "rmse": [np.sqrt(np.mean(e**2)) for e in [base, offset, free]],
    }


def analyze(u, x, mask):
    folds = np.random.default_rng(SEED).permutation(len(u)) % 10
    result = {}
    for study in ["tumor", "saliva", "no_saliva", "sanger"]:
        out = {}
        for assay, k in [("content", 0), ("length", 2)]:
            j = k + int(study != "saliva")
            ok = np.isfinite(u[:, j])
            z = x[:, 1:]
            if study in ("tumor", "sanger"):
                z = np.column_stack((z, u[:, k]))
                ok &= np.isfinite(u[:, k])
            if study == "sanger":
                ok &= mask
            for key in ["linear", "quadratic"]:
                out[assay + "_" + key] = compare_offset(
                    z[ok], u[ok, j], x[ok, 0], folds[ok], key == "quadratic"
                )
        result[study] = out
    signal = all(
        r["increment"]["gain"] >= 5
        and r["increment"]["interval"][0] > 0
        and r["shuffle_fraction_worse"] > 0.95
        and result["saliva"][k]["increment"]["gain"] < 5
        and result["sanger"][k]["increment"]["gain"] > 0
        for k, r in result["tumor"].items()
    )
    superior = all(r["vs_free"]["interval"][0] > 0 for r in result["tumor"].values())
    return {
        "plan": PLAN,
        "offset": OFFSET,
        "signal": bool(signal),
        "superior": bool(signal and superior),
        "studies": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "STATE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    data = analyze(*load(args.folder, with_sanger=True)[1:])
    s = json.dumps(clean(data), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "state.json").read_text() != s:
            raise SystemExit("Status check mismatch")
        print("CLL contrast matched.")
    else:
        print(s, end="")
