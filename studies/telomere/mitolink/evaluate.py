"""Score the day-matched external study, reverse transfer and specificity controls."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import sources

HERE = Path(__file__).resolve().parent
PLAN = "e3c9b3753574494a9aaa5828cc323ddd35d99065cc8749617da2b77b411a9f09"


def gain(a, b):
    return 100 * (1 - b / a)


def scores(b, pred):
    out = {}
    errs = {}
    for k, y in pred.items():
        e = y - b.y
        errs[k] = b.losses(e**2)
        out[k] = {"mse": errs[k].mean(), "mae": b.w @ abs(e)}
    return errs, out


def comparison(base, model):
    draw = np.random.default_rng(6601).integers(len(base), size=(5000, len(base)))
    return {
        "gain": gain(base.mean(), model.mean()),
        "interval": np.percentile(
            gain(base[draw].mean(1), model[draw].mean(1)), [2.5, 97.5]
        ).tolist(),
        "wins": int(np.sum(model < base)),
    }


def report(a, b, full=True):
    pred, pen = m.predict(a, b)
    for model in ("growth", "linked", "history", "assay"):
        pred["local_" + model] = m.local(b, model)
    sq, stats = scores(b, pred)
    local = comparison(sq["local_growth"], sq["local_linked"])
    report = {
        "donors": b.n,
        "series": len(np.unique(b.series)),
        "forecasts": len(b.y),
        "penalties": pen,
        "scores": stats,
        "local": local,
    }
    if not full:
        return report
    first = scores(b.subset(b.first), {k: v[b.first] for k, v in pred.items()})[1]
    o = [scores(b, m.predict(tr, b)[0])[1] for tr, _ in a.split()]
    checks = {}
    for k in (
        "zero",
        "average",
        "time",
        "history",
        "growth",
        "assay",
        "growth_quadratic",
        "local_growth",
    ):
        v = sq[k]
        z = sq["linked"]
        q = comparison(v, z)
        q["first_gain"] = gain(first[k]["mse"], first["linked"]["mse"])
        q["min_source"] = min(
            gain(t[k]["mse"] if k in t else v.mean(), t["linked"]["mse"]) for t in o
        )
        if k == "local_growth":
            q["min_test"] = min(
                gain(
                    scores(tr, {k: m.local(tr, "growth")})[1][k]["mse"],
                    scores(tr, {"linked": pred["linked"][~mask]})[1]["linked"]["mse"],
                )
                for tr, mask in b.split()
            )
        else:
            q["min_test"] = min(gain(v.sum() - v, z.sum() - z))
        q["passes"] = bool(
            min(q["gain"], q["interval"][0], q["min_test"], q["min_source"]) > 0
            and stats["linked"]["mae"] < stats[k]["mae"]
        )
        checks[k] = q
    keep = np.isfinite(b.extra[:, 0])
    s = b.subset(keep)
    alt = m.grid(a, s.substitute(), "linked", False)[:, m.GRID.index(pen["linked"])]
    dif, rows = scores(
        s,
        {"correct": pred["linked"][keep], "other": alt, "growth": pred["growth"][keep]},
    )
    specific = {
        "forecasts": len(s.y),
        "donors": s.n,
        "scores": rows,
        "vs_other": comparison(dif["other"], dif["correct"]),
        "vs_reduced": comparison(dif["growth"], dif["correct"]),
    }
    report.update(
        {
            "checks": checks,
            "first": first,
            "specificity": specific,
            "passes": bool(
                all(
                    checks[k]["passes"]
                    for k in ("zero", "average", "growth", "growth_quadratic")
                )
                and local["gain"] > 0
                and min(specific[k]["gain"] for k in ("vs_other", "vs_reduced")) > 0
            ),
        }
    )
    return report


def diffs(paths):
    both = np.concatenate([np.diff(a[:, 2:], axis=0) for _, a in paths])
    return {
        "n": len(both),
        "pooled_covariance": np.cov(both.T)[0, 1],
        "pooled_r": np.corrcoef(both.T)[0, 1],
    }


def build(folder):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    root = sources.cache(folder)
    left = sources.sturm(root)
    right, info = sources.salpea(root)
    out = {
        "plan": PLAN,
        "symbols": info,
        "differences": {"sturm": diffs(left), "salpea": diffs(right)},
    }
    for reverse, label in [(False, "telomere"), (True, "mitochondrial")]:
        a, b = [m.Windows.make(t, reverse) for t in (left, right)]
        out[label] = {"salpea": report(a, b), "sturm": report(b, a)}
    a, b = [m.Windows.make(t) for t in (left, right)]
    variants = {}
    for label, src, dest in [
        ("standard", m.Windows.make(sources.sturm(root, True)), b),
        ("unique", a, m.Windows.make(sources.salpea(root, True)[0])),
        ("controls", a, m.Windows.make(sources.salpea(root, only_controls=True)[0])),
    ]:
        variants[label] = {
            "salpea": report(src, dest, False),
            "sturm": report(dest, src, False),
        }
    out["sensitivity"] = variants
    out["passes"] = all(v["passes"] for v in out["telomere"].values())
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
