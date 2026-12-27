"""Transport the paired signal across two CLL studies. Report aggregates only."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_paired as sim
from studies.telomere.colonylink.evaluate import compare
from studies.telomere.recovery.evaluate import clean

from .sources import load

HERE = Path(__file__).resolve().parent
PLAN = "06f500cc95ceb326c9064f33a0ee41bf080ffd8d8f29626dd4ab89e1f51f0d0d"
SEED = 740713


def shuffle(x, y, coef, groups):
    rng = np.random.default_rng(SEED)
    panels = np.empty((999, len(x)))
    for g in np.unique(groups):
        mask = groups == g
        panels[:, mask] = rng.permuted(np.tile(x[mask], (999, 1)), axis=1)
    errors = np.mean((y - sim.predict(coef, panels)) ** 2, 1)
    real = np.mean((y - sim.predict(coef, x)) ** 2)
    return {
        "fraction_worse": np.mean(errors > real + 1e-13),
        "gain_vs_median": 100 * (1 - real / np.median(errors)),
    }


def transfer(train, test, groups=None):
    x, y = test.T
    coefs = {m: sim.fit(train, m) for m in sim.METHODS}
    err = {k: sim.predict(w, x) - y for k, w in coefs.items()}
    squared = {k: v * v for k, v in err.items()}
    out = {
        "n": len(x),
        "slope": coefs["linked"][1],
        "bias": err["linked"].mean(),
        "rmse": {k: np.sqrt(v.mean()) for k, v in squared.items()},
        "gain": {
            k: compare(v, squared["linked"])
            for k, v in squared.items()
            if k != "linked"
        },
        "variance_gain": 100 * (1 - err["linked"].var() / y.var()),
        "shuffle": shuffle(x, y, coefs["linked"], np.zeros(len(x))),
    }
    if groups is not None:
        out["within_status"] = shuffle(x, y, coefs["linked"], groups)
    return out


def adjusted(panel, controls):
    # Compare inputs on the same target people and folds, including every eligible pair.
    fold = np.random.default_rng(SEED).permutation(len(panel)) % 10
    out = {}
    for name, i, j in [
        ("content", 0, 1),
        ("length_input", 2, 1),
        ("length_target", 0, 3),
        ("length_both", 2, 3),
    ]:
        ok = np.isfinite(panel[:, [i, j]]).all(1)
        x, y = panel[ok, i], panel[ok, j]
        z = controls[ok]
        out[name] = {"n": len(y)}
        for kind in ["linear", "quadratic"]:
            a, b = [
                (sim.crossfit(d, y, fold[ok], kind == "quadratic") - y) ** 2
                for d in [z, np.column_stack((z, x))]
            ]
            out[name][kind] = dict(
                compare(a, b),
                base_rmse=np.sqrt(a.mean()),
                linked_rmse=np.sqrt(b.mean()),
            )
    return out


def report(p, u, z):
    if not (
        np.isfinite(p).all() and np.isfinite(u[:, :2]).all() and np.isfinite(z).all()
    ):
        raise ValueError("Missing primary input")
    score = adjusted(u, z)
    tests = {"UK": transfer(p, u[:, :2], z[:, 0]), "PCAWG": transfer(u[:, :2], p)}
    signal = all(
        score["content"][k]["interval"][0] > 0 for k in ["linear", "quadratic"]
    )
    unique = True
    for t in tests.values():
        g = t["gain"]["mean"]
        signal = (
            signal
            and g["gain"] >= 5
            and g["interval"][0] > 0
            and g["worst_delete"] > 0
            and t["variance_gain"] > 0
        )
        unique = unique and all(
            t["gain"][m]["interval"][0] > 0 for m in ["free", "quadratic", "robust"]
        )
    return {
        "plan": PLAN,
        "transfer": tests,
        "adjusted": score,
        "signal": bool(signal),
        "superior": bool(signal and unique),
    }


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--download", action="store_true")
    cmd.add_argument("--check", action="store_true")
    args = cmd.parse_args()
    os.umask(0o077)
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    text = (
        json.dumps(
            clean(report(*load(args.folder, args.download))), allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        if (HERE / "results.json").read_text() != text:
            raise SystemExit("Pair mismatch")
        print("CLL comparison matched.")
    else:
        print(text, end="")
