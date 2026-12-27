"""Reproduce the external molecular check, internal physical endpoint and failure analyses."""

import argparse
import json
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_mitotic as m
from biotwinbench.simulators.telomere_hayflick import HayflickParams
from studies.telomere.hayflick.sources import parse_sturm

from . import sources

HERE = Path(__file__).resolve().parent
PLAN = "99b4f0c0dab27964ab5fe67b5f36e701ba339d6c50b08470a000f9bcea80e818"


def panel(test, j, pred, first=False):
    errs = {k: p - test.actual[:, j] for k, p in pred.items()}
    sq = {k: test.losses(e * e, first) for k, e in errs.items()}
    scores = {
        k: {
            "mse": float(q.mean()),
            "mae": float(test.losses(abs(errs[k]), first).mean()),
        }
        for k, q in sq.items()
    }
    return sq, scores


def gain(a, b):
    return 100 * (1 - b / a)


def external(train, test, j):
    predictions, params = m.forecast(train, test, j)
    predictions["local"] = m.local(test, j)
    if j:
        # Diagnostic only. This target-time reading is never passed to a forecaster.
        predictions["observed"] = params["molecular_rate"] * test.actual[:, 0]
    sq, scores = panel(test, j, predictions)
    _, first = panel(test, j, predictions, True)
    source = [panel(test, j, m.forecast(t, test, j)[0])[1] for t, _ in train.split()]
    indices = np.random.default_rng(6501).integers(test.n, size=(5000, test.n))
    checks = {}
    for name in (*m.COMPARATORS, "local"):
        v, z = sq[name], sq["saturating"]
        low, high = np.percentile(
            gain(v[indices].mean(1), z[indices].mean(1)), [2.5, 97.5]
        )
        drop_test = gain(v.sum() - v, z.sum() - z).min()
        drop_source = (
            min(gain(s[name]["mse"], s["saturating"]["mse"]) for s in source)
            if name != "local"
            else min(gain(v.mean(), s["saturating"]["mse"]) for s in source)
        )
        point = gain(v.mean(), z.mean())
        checks[name] = {
            "gain": point,
            "interval": [low, high],
            "min_omit_train": drop_source,
            "min_omit_test": drop_test,
            "won": int((z < v).sum()),
            "first_gain": gain(first[name]["mse"], first["saturating"]["mse"]),
            "passes": bool(
                min(point, low, drop_test, drop_source) > 0
                and scores[name]["mae"] > scores["saturating"]["mae"]
            ),
        }
    return {
        "params": params,
        "scores": scores,
        "checks": checks,
        "first": first,
        "passes": all(checks[k]["passes"] for k in m.COMPARATORS),
    }


def internal(paths):
    test = m.History.make(paths, 3)
    if test.n < 4:
        return {"n": test.n, "skip": True}
    all_pred = {}
    for a, b in test.split():
        p, c = m.forecast(a, b, 1)
        p["observed"] = c["molecular_rate"] * b.actual[:, 0]
        for k, z in p.items():
            all_pred.setdefault(k, np.zeros(len(test.groups)))[
                test.groups == b.groups[0]
            ] = z
    return {
        "n": test.n,
        "n_series": test.nseries,
        "visits": len(test.weights),
        "scores": panel(test, 1, all_pred)[1],
    }


def additional(root):
    sturm = parse_sturm(root / "sturm.csv")
    h = HayflickParams.fit(sturm)
    sp = m.History.make(
        [
            (t["line"], np.array(t["points"])[:, [0, 2, 3]])
            for t in sturm
            if t["tert"] == 0 and not t["arrested"]
        ]
    )
    v = sp.design[:, 3]
    wt = np.ones_like(v)
    # Match earlier diagnostic's equal weighting of each of 57 trajectories.
    for part in np.split(wt, np.flatnonzero(sp.first)[1:]):
        part[:] = 1 / len(part)
    a = m.slope(v, sp.actual[:, 0], wt)
    broad, subset, cz = sources.korean(root)
    out = {
        "coefficient": a,
        "n_train": sp.nseries,
        "rate": h.beta_div,
        "ceiling": h.d_max,
    }
    for name, rows in [("paired", subset), ("all", broad)]:
        ds = m.History.make(rows, 2 if name == "paired" else None)
        x = ds.design[:, 3]
        rem = np.maximum(5, h.d_max - ds.design[:, 2])
        d = np.maximum(0.0, ds.actual[:, 0])
        curves = {
            "linear": x,
            "saturating": -rem * np.expm1(-x / rem),
            "proportional": a * x,
        }
        z = {k: ds.losses((p - d) ** 2) for k, p in curves.items()}
        out[name] = {
            "visits": len(x),
            "mean_peak": np.mean([t[:, 1].max() for _, t in rows]),
            "mean_last": np.mean([t[-1, 1] for _, t in rows]),
            "division_mse": {k: e.mean() for k, e in z.items()},
            "wins_proportional_over_saturating": int(
                (z["proportional"] < z["saturating"]).sum()
            ),
        }
        if name == "paired":
            # Include the prior 45.7-ceiling post-hoc fit, whose age dependence was zero.
            cap = np.mean(
                [
                    max(p[2] for t in sturm if t["line"] == k for p in t["points"])
                    for k in sorted(
                        {
                            t["line"]
                            for t in sturm
                            if t["tert"] == 0 and t["age"] is not None
                        }
                    )
                ]
            )
            r = np.maximum(5, cap - ds.design[:, 2])
            curves["alternate"] = -r * np.expm1(-x / r)
            curves["observed"] = d
            for prefix in [False, True]:
                adj = (
                    0.5
                    * (
                        -ds.design[:, 6]
                        + h.beta_div * ds.design[:, 1] * ds.design[:, 4]
                    )
                    if prefix
                    else 0
                )
                p = {k: adj + h.beta_div * g for k, g in curves.items()}
                hours = ds.design[:, 0]
                p["calendar"] = h.beta_cal * hours + (
                    0.5 * (h.beta_cal * ds.design[:, 4] - ds.design[:, 6])
                    if prefix
                    else 0
                )
                out[name]["two" if prefix else "latest"] = panel(ds, 1, p)[1]
    change = np.array([max(0, t["pd_p7"] - t["pd_p2"]) for t in cz])
    true = np.array([np.log(t["ts_p7"] / t["ts_p2"]) for t in cz])
    errors = (h.beta_div * change[None, :] - true[:, None]) ** 2
    base = errors.trace()
    # Exact enumeration with bounded memory.
    n = len(true)
    pool = np.array(list(permutations(range(n - 1))), dtype=np.int16)
    worse = 0
    for first in range(n):
        ids = pool + (pool >= first)
        total = errors[0, first] + errors[np.arange(1, n), ids].sum(1)
        worse += int((total >= base - 1e-12).sum())
    out["czech"] = {
        "n": n,
        "paired": base / n,
        "mean_input": float(np.mean((h.beta_div * change.mean() - true) ** 2)),
        "average_permuted": errors.mean(),
        "as_bad_or_worse": worse,
        "assignments": n * len(pool),
    }
    return out


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    root = sources.cache(folder, download)
    (src, dest, original, strict), discrepancy = sources.joined(root)
    a, b = map(m.History.make, (src, dest))
    experiments = {
        k: external(a, b, j) for j, k in enumerate(("divisions", "methylation"))
    }
    return {
        "plan": PLAN,
        "cohorts": [[d.n, d.nseries, len(d.weights)] for d in (a, b)],
        **experiments,
        "passes": all(v["passes"] for v in experiments.values()),
        "max_discrepancies": discrepancy,
        "physical": {
            k: internal(t)
            for k, t in [("workbook", src), ("original", original), ("strict", strict)]
        },
        "additional": additional(root),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache")
    cli.add_argument("--download", action="store_true")
    arg = cli.parse_args()
    print(json.dumps(build(arg.cache, arg.download), indent=2, allow_nan=False))
