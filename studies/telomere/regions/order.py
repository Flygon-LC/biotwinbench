"""Paired comparisons of order prediction using the matched contrasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .containers import fgds, weights
from .crossfit import study as crossfit
from .evaluate import HERE, clean

PLAN = "c31d0c779f051cb2ee7f0805ca02a8619cce1897c85e56de07107ace032ddee7"
NAMES = ("calibration", "linked", "slope", "raw", "ridge", "joint")


def summarize(rows, hit, axis):
    w = weights(rows)
    idx = np.array([r.donors if axis == "donor" else r.groups for r in rows])
    labels, ids = np.unique(idx, return_inverse=True)
    ids = ids.reshape(idx.shape)
    n = len(labels)
    rng = np.random.default_rng(24205)
    counts = np.c_[np.ones(len(w)), hit] * w[:, None]
    draws = []
    for _ in range(100):
        sample = rng.multinomial(n, [1 / n] * n, size=100)
        draws.append(np.prod(sample[:, ids], axis=2) @ counts)
    v = np.vstack([counts.sum(0), *draws])
    scores = 100 * v[:, 1:] / v[:, 0:1]

    def describe(x):
        return [x[0], *np.percentile(x[1:], [2.5, 97.5])]

    return {
        "people": len({i for r in rows for i in r.donors}),
        "clusters": n,
        "pairs": len({r.donors for r in rows}),
        "accuracy": {k: describe(s) for k, s in zip(NAMES, scores.T, strict=True)},
        "delta": {
            NAMES[i] + "_vs_" + NAMES[j]: describe(scores[:, i] - scores[:, j])
            for i, j in [
                (1, 0),
                (1, 4),
                (5, 4),
                (1, 2),
                (1, 3),
                (1, 5),
                (3, 0),
                (3, 4),
                (3, 5),
            ]
        },
    }


def study(folder):
    if hashlib.sha256((HERE / "ORDER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    out = {"plan": PLAN}
    rows, hits = crossfit(folder, direction=True)
    for key, mask in [
        ("all", np.ones(len(rows), bool)),
        ("strict", np.array([not r.z[:2].any() for r in rows])),
    ]:
        subset = [r for r, keep in zip(rows, mask, strict=True) if keep]
        out[key] = {
            axis: summarize(subset, hits[mask], axis) for axis in ["donor", "container"]
        }
    rho = json.loads((HERE / "containers.json").read_text())["gtex"]["rho"]
    for key, adj in [("fgds", False), ("adjusted", True)]:
        a, b = fgds(folder, rho, adj, direction=True)
        out[key] = summarize(a, b, "assay")
    for k, tests in [
        ("link", ("linked_vs_calibration", "linked_vs_ridge", "joint_vs_ridge")),
        ("model", ("linked_vs_slope", "linked_vs_raw", "linked_vs_joint")),
    ]:
        out[k] = bool(
            all(
                r["delta"][name][1] > 0
                for r in [*out["all"].values(), out["fgds"]]
                for name in tests
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    body = json.dumps(clean(study(args.directory)), allow_nan=False, indent=2) + "\n"
    path = HERE / "order.json"
    if args.check:
        if body != path.read_text():
            raise SystemExit("Order comparison changed")
        print("Order checks pass.")
    else:
        path.write_text(body)
