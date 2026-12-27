"""External association transfer, censoring bounds, refitted uncertainty and specificity."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_course import project
from studies.telomere.recovery.evaluate import clean

from .sources import load

HERE = Path(__file__).resolve().parent
PLAN = "c7e391f19593dabb33d21f1d2004a09466ef0f74ef02b200b0aeef67c6c09c03"
MODES = ("clinical", "fixed", "free", "split")
SEED = 199968


def outcome(records, month):
    time, status = records.T
    event = (time <= month) & (status == 1)
    return event | (time >= month), event.astype(float)


def bounds(y, p, q):
    """Brier gain bounds over all completions with fixed predictions."""
    known = len(y)
    gap = np.sum((p[:known] - y) ** 2 - (q[:known] - y) ** 2)
    unseen = np.array([(p[known:] - c) ** 2 - (q[known:] - c) ** 2 for c in (0, 1)])
    return [float((gap + fn(unseen, axis=0).sum()) / len(p)) for fn in (np.min, np.max)]


def metrics(p, y):
    order = p[y == 1, None] - p[None, y == 0]
    return {
        "brier": np.mean((p - y) ** 2),
        "bias": np.mean(p - y),
        "auc": np.mean((order > 0) + 0.5 * (order == 0)),
        "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)),
    }


def diff(e, f):
    d = e - f
    n = len(d)
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    return {
        "gain": d.mean(),
        "relative": 100 * d.mean() / e.mean(),
        "interval": np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        "worst_delete": (d.sum() - d.max()) / (n - 1),
        "wins": int(np.sum(d > 0)),
    }


def complete(x, y, a):
    base = np.arange(len(y))
    strata = 2 * x[:, 1].astype(int)
    for sex in (0, 1):
        j = x[:, 1] == sex
        strata[j] += x[j, 0] >= np.median(x[j, 0])
    rng = np.random.default_rng(SEED)
    shuffled = np.tile(a, (999, 1))
    for group in np.unique(strata):
        j = base[strata == group]
        shuffled[:, j] = rng.permuted(shuffled[:, j], axis=1)
    out = {}
    for m in ("fixed", "free"):
        actual = np.mean((project(x, y, a, mode=m)[0] - y) ** 2)
        losses = []
        for mix in np.array_split(shuffled, 32):
            losses.extend(np.mean((project(x, y, mix, mode=m) - y) ** 2, axis=1))
        out[m] = {
            "worse": np.mean(losses > actual + 1e-12),
            "median": np.median(losses),
        }
    return out


def bootstrap(x, y, a, reps=2000):
    n = len(y)
    w = np.random.default_rng(SEED + 1).multinomial(n, np.ones(n) / n, size=reps)
    valid = np.all(
        np.column_stack([(w[:, y == v] > 0).sum(1) for v in (0, 1)]) >= 2, axis=1
    )
    w = w[valid].astype(float)
    out = {}
    for m in MODES:
        scores = []
        for wt in np.array_split(w, max(1, len(w) // 32)):
            p = project(x, y, a, mode=m, counts=wt)
            scores.extend((wt * (p - y) ** 2).sum(1) / n)
        out[m] = np.array(scores)
    return {
        "valid": len(w),
        "interval": {
            m: np.quantile(out[m] - out["fixed"], [0.025, 0.5, 0.975]).tolist()
            for m in MODES
            if m != "fixed"
        },
    }


def binary(d, kind="progression", month=120, full=False):
    keep, status = outcome(getattr(d, kind), month)
    x = d.clinical[keep]
    y = status[keep]
    a = d.ratios[keep].mean(1)
    ext = (d.clinical[~keep], d.ratios[~keep].mean(1))
    all_pred = {m: project(x, y, a, mode=m, external=ext)[0] for m in MODES}
    p = {m: v[: len(y)] for m, v in all_pred.items()}
    p.update(half=np.full(len(y), 0.5), prevalence=(y.sum() - y) / (len(y) - 1))
    out = {
        "n": len(y),
        "positive": int(y.sum()),
        "unknown": int(sum(~keep)),
        "scores": {k: metrics(v, y) for k, v in p.items()},
        "against": {
            k: diff((v - y) ** 2, (p["fixed"] - y) ** 2)
            for k, v in p.items()
            if k != "fixed"
        },
        "bounds": {
            k: bounds(y, v, all_pred["fixed"])
            for k, v in all_pred.items()
            if k != "fixed"
        },
    }
    if full:
        out["sensitivity"] = {}

        def test(name, z=x, t=a, **kw):
            clinical = project(z, y, t, mode="clinical", **kw)[0]
            linked = project(z, y, t, **kw)[0]
            out["sensitivity"][name] = diff((clinical - y) ** 2, (linked - y) ** 2)

        for i in range(3):
            test("run" + str(i + 1), t=d.ratios[keep, i])
        test("lean", z=x[:, :3])
        test("quadratic", quadratic=True)
        test("light", penalty=0.03)
        test("heavy", penalty=1.0)
        test("low", coefficient=np.log(0.61))
        test("high", coefficient=np.log(3.4))
        out["shuffle"] = complete(x, y, a)
        out["refit"] = bootstrap(x, y, a)
    return out


def disability(d):
    loss = {m: np.full_like(d.disability, np.nan) for m in (*MODES, "repeat")}
    base = d.clinical[:, 4]
    for year, row in enumerate(d.disability.T):
        eligible = np.isfinite(base + row)
        y = row[eligible] - base[eligible]
        x = d.clinical[eligible][:, [0, 1, 2, 3, 4, 6]]
        a = d.ratios[eligible].mean(1)
        for m in MODES:
            pred = project(x, y, a, mode=m, binary=False, coefficient=0.25)[0]
            loss[m][eligible, year] = (pred - y) ** 2
        loss["repeat"][eligible, year] = y**2

    def report(cols):
        keep = np.isfinite(loss["repeat"][:, cols]).any(1)
        err = {k: np.nanmean(v[keep, cols], axis=1) for k, v in loss.items()}
        return {
            "n": int(keep.sum()),
            "visits": int(np.isfinite(loss["repeat"][:, cols]).sum()),
            "rmse": {k: np.sqrt(v.mean()) for k, v in err.items()},
            "against": {
                k: diff(v, err["fixed"]) for k, v in err.items() if k != "fixed"
            },
        }

    return {
        k: report(cols)
        for k, cols in [
            ("all", slice(None)),
            ("early", slice(5)),
            ("late", slice(5, 10)),
        ]
    }


def analyze(d):
    p = binary(d, full=True)
    five = binary(d, month=60)
    rel = binary(d, "relapse")
    edss = disability(d)
    ok = all(
        p["against"][m]["interval"][0] > 0 and p["refit"]["interval"][m][0] > 0
        for m in ("clinical", "free", "split")
    )
    robust = all(
        p["sensitivity"][k]["gain"] > 0 for k in ("run1", "run2", "run3", "quadratic")
    )
    success = (
        ok
        and robust
        and p["against"]["half"]["gain"] > 0
        and five["against"]["clinical"]["gain"] > 0
        and p["shuffle"]["fixed"]["worse"] >= 0.95
    )
    return {
        "plan": PLAN,
        "progression": p,
        "five_year": five,
        "relapse": rel,
        "disability": edss,
        "conversion_gate": bool(success),
        "broad_gate": bool(
            success and edss["all"]["against"]["clinical"]["interval"][0] > 0
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    report = (
        json.dumps(
            clean(analyze(load(args.folder, args.download))), indent=2, allow_nan=False
        )
        + "\n"
    )
    if args.check:
        if (HERE / "results.json").read_text() != report:
            raise SystemExit("Neurological course mismatch")
        print("Clinical course forecasts matched.")
    else:
        print(report, end="")
