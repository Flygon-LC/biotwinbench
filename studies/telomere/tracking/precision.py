"""Study a measurement-uncertainty correction after the unguarded fit failed."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_tracking import predict_guarded, refit
from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.tissues.sources import load as load_gtex
from studies.telomere.tissues.sources import verify

from .evaluate import HERE, passes, report
from .sources import FILES, IA, iowa, oral
from .stress import all_fits, assignments, delta

PLAN = "15e15ca4b630cf2448da1c6fc794d228bedc1cfe1c88cfd3bf5b0504e419ff2c"
KEYS = ("base", "raw", "scaled", "bounded")


def estimates(z, x, y, rho, *, tuned=False):
    return dict(
        zip(
            KEYS,
            np.stack(
                [predict_guarded(z, x, y, i, rho, tuned=tuned) for i in range(len(y))]
            ).T,
            strict=True,
        )
    )


def deletions(z, x, y, rho, *, tuned=False):
    gains = []
    for a, b in combinations(range(len(y)), 2):
        keep = np.ones(len(y), bool)
        keep[[a, b]] = False
        pred = estimates(z[keep], x[keep], y[keep], rho, tuned=tuned)
        gains.append([delta(y[keep], pred[k], pred["base"]) for k in KEYS[1:]])
    return {
        k: {
            "min": v.min(),
            "max": v.max(),
            "nonpositive": int(sum(v <= 0)),
            "count": len(v),
        }
        for k, v in zip(KEYS[1:], np.array(gains).T, strict=True)
    }


def one(z, x, y, rho, blood, *, tuned=False):
    pred = estimates(z, x, y, rho, tuned=tuned)
    design = np.c_[z, np.isfinite(x), x]
    pred["joint"] = np.array([refit(design, y, h, False) for h in range(len(y))])
    out = report(
        y,
        pred,
        "bounded",
        [(k, v) for k in ["raw", "scaled"] for v in ["base", "joint"]],
    )
    out["usable"] = int(np.isfinite(x).any(1).sum())
    if blood:
        out["pairs"] = deletions(z, x, y, rho, tuned=tuned)
        if tuned:
            return out
        order, _ = assignments(x)
        out["assignments"] = len(order)
        out["as_good"] = {}
        for k in KEYS[1:]:
            _, mat = all_fits(z, x, y, rho, order, guard=None if k == "raw" else k)
            np.testing.assert_allclose(mat[0], pred[k], atol=1e-9)
            loss = abs(mat - y)
            out["as_good"][k] = [
                int(sum((loss**p).mean(1) <= (loss[0] ** p).mean() + 1e-14))
                for p in [1, 2]
            ]
    return out


def comparison(v, k, baseline):
    if k == "bounded":
        return v["vs"][baseline]
    return v["refits"][k + "_vs_" + baseline]


def study(folder):
    if hashlib.sha256((HERE / "PRECISION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    verify(folder, False, {IA: FILES[IA]})
    train, _, _ = load_gtex(folder)
    rho = pooled_correlation(Calibration.fit(train, True), train)
    panels = iowa(folder / IA)
    panels.pop("two")
    panels.update(oral(folder / IA))
    result = {k: one(*v, rho, k == "blood") for k, v in panels.items()}
    blood = result["blood"]
    pairs = blood["pairs"]
    result["passed"] = {}
    for k in ("scaled", "bounded"):
        result["passed"][k] = {
            "guard": passes(comparison(blood, k, "base"))
            and pairs[k]["min"] > pairs["raw"]["min"]
            and pairs[k]["nonpositive"] < pairs["raw"]["nonpositive"],
            "reverse": all(
                passes(comparison(result[label], k, c))
                for label in ("saliva", "buccal")
                for c in ("base", "joint")
            ),
        }
    return {"plan": PLAN, **result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = json.dumps(clean(study(o.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "precision.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Precision comparison changed")
        print("Precision comparison matches.")
    else:
        path.write_text(body)
