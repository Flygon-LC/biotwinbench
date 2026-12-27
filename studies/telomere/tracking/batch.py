"""Optional same-visit replication with family and assay holdouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_tracking import PENALTIES, precision_factor, ridge
from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.tissues.sources import load as load_gtex
from studies.telomere.tissues.sources import verify

from .evaluate import HERE, passes

PLAN = "e0cdf48c294e92c0151ec968aba102441a7638f267c55437b8bd54cf2edfb283"
FILE = "fgds-sample.sav"
FILES = {
    FILE: (
        "https://ndownloader.figshare.com/files/28414689",
        "31222f430a907d78c5c656f0374de353d2a61185e4688dfa72b97da7ee382727",
    )
}
METHODS = ("RGc", "RGb", "LRr", "LRs", "LRp", "LRa", "LRc")


def load(path, adjusted=False):
    import pyreadstat

    ratios = ["TS_Adj_RGc"] if adjusted else ["TS_Raw_" + m for m in METHODS]
    cols = [
        "ParticipantID",
        "FamilyID",
        "Tissue",
        "Wave",
        "Age",
        "Gender",
        "AssayNumber",
        *ratios,
    ]
    d, _ = pyreadstat.read_sav(str(path), usecols=cols)
    d["position"] = np.arange(len(d))
    rows = (
        d[d.Wave == 7]
        .set_index(["FamilyID", "ParticipantID", "Tissue"])
        .unstack("Tissue")
    )
    rows = rows[rows["AssayNumber", 5] == rows["AssayNumber", 6]]
    rows = rows.iloc[np.argsort(rows["position"].min(axis=1).to_numpy())]
    v = rows["AssayNumber", 5].to_numpy()
    family = rows.index.get_level_values(0).to_numpy()
    z = np.column_stack([rows[k, 5] for k in ["Age", "Gender"]])
    if (
        len(rows) != 70
        or len(np.unique(v)) != 17
        or len(np.unique(family)) != 58
        or rows.index.get_level_values(1).nunique() != 70
    ):
        raise ValueError("Panel changed")
    if not np.isfinite(z).all() or not np.array_equal(
        z, np.column_stack([rows[k, 6] for k in ["Age", "Gender"]])
    ):
        raise ValueError("Covariate mismatch")
    signals = np.array([[rows[k, t].to_numpy() for t in (5, 6)] for k in ratios])
    if not np.isfinite(signals).all() or signals.min() <= 0:
        raise ValueError("Check method availability")
    return z, v, family, np.log(signals)


def fit(x, y, group, held, quad, *, test_rows=None):
    train = group != held
    loss = np.zeros(len(PENALTIES))
    for other in np.unique(group[train]):
        test = group == other
        keep = train & ~test
        pred = ridge(x[keep], y[keep], x[test], PENALTIES, quad)
        loss += np.sum((pred - y[test, None]) ** 2, 0)
    target = x[~train] if test_rows is None else test_rows
    return ridge(x[train], y[train], target, PENALTIES, quad)[:, loss.argmin()]


def joint_matrix(z, x, y, g, held):
    """Rows hold age and gender fixed. Columns vary the source reading."""
    h = g == held
    perm = np.c_[np.repeat(z[h], h.sum(), axis=0), np.tile(x[h], h.sum())]
    return fit(np.c_[z, x], y, g, held, False, test_rows=perm).reshape(h.sum(), h.sum())


def fold(z, x, y, g, held, rho):
    train = g != held
    n = int(train.sum())
    pred = ridge(z[train], y[train], z, [0.1])[:, 0]
    err = (y - pred)[train]
    scale = np.sqrt(np.mean(err**2))
    weights = ridge(np.broadcast_to(z[train], (n, n, z.shape[1])), np.eye(n), z, [0.1])[
        :, :, 0
    ].T
    residual = x - weights @ x[train]
    r = residual / np.sqrt(np.mean(residual[train] ** 2))
    factors = np.array(
        [precision_factor(weights, train, j) for j in np.flatnonzero(~train)]
    )
    adjusted = scale * r[~train]
    base = pred[~train]
    slope = r[train] @ err / (r[train] @ r[train])
    forecasts = {
        "base": base,
        "raw": base + rho * adjusted,
        "corrected": base + rho * adjusted * factors,
        "unit": base + adjusted,
        "fitted": base + slope * r[~train],
    }
    for k, a in (("local", z), ("joint", np.c_[z, x])):
        for q in (False, True):
            forecasts[k + ("2" if q else "")] = fit(a, y, g, held, q)
    return forecasts


def compare(y, forecast, g, mask=None, extra=()):
    groups = np.unique(g)
    weights = np.random.default_rng(3241).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=10000
    )
    totals = {}
    errors = {}
    for k, v in forecast.items():
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite estimates")
        e = y - v
        if mask is not None:
            a, b = mask
            e = e[a] - e[b]
            which = g[a]
        else:
            which = g
        totals[k] = np.array([e[which == s] @ e[which == s] for s in groups])
        errors[k] = np.mean(e**2)

    def delta(first, second):
        a, b = totals[first], totals[second]
        numer, denom = weights @ a, weights @ b
        take = denom > 0
        omit = 100 * (1 - (a.sum() - a) / (b.sum() - b))
        return {
            "gain": 100 * (1 - a.sum() / b.sum()),
            "paired": np.percentile(
                100 * (1 - numer[take] / denom[take]), [2.5, 97.5]
            ).tolist(),
            "worst_drop": omit.min(),
            "draws": int(take.sum()),
        }

    vs = {k: delta("corrected", k) for k in forecast if k != "corrected"}
    refits = {k: delta("joint" + k, "local" + k) for k in ("", "2")}
    result = {
        "n": len(e),
        "mse": errors,
        **(
            {"additional": {a + "_vs_" + b: delta(a, b) for a, b in extra}}
            if extra
            else {}
        ),
        "vs": vs,
        "linear": refits[""],
        "quadratic": refits["2"],
    }
    if not extra:
        result["link"] = all(
            passes(r, 5)
            for r in [vs["base"], vs["local"], vs["local2"], *refits.values()]
        )
        result["advantage"] = all(
            passes(vs[k]) for k in ("raw", "unit", "fitted", "joint", "joint2")
        )
    return result


def panel(z, x, y, g, family, rho):
    if any(len(np.unique(g[family == k])) != 1 for k in np.unique(family)):
        raise ValueError("Family crosses groups")
    predictions = {}
    rng = np.random.default_rng(3100)
    for s in np.unique(g):
        h = g == s
        f = fold(z, x, y, g, s, rho)
        for k, v in f.items():
            predictions.setdefault(k, np.empty(len(y)))[h] = v
    adjustment = predictions["corrected"] - predictions["base"]
    draws = np.tile(adjustment, (9999, 1))
    for s in np.unique(g):
        h = g == s
        draws[:, h] = rng.permuted(draws[:, h], axis=1)
    ref = ((predictions["corrected"] - y) ** 2).mean()
    shuffled = np.mean((predictions["base"] + draws - y) ** 2, 1)
    tail = (1 + int((shuffled <= ref + 1e-14).sum())) / 10000
    pairs = np.where(np.triu((g[:, None] == g) & (family[:, None] != family), 1))
    direct = compare(y, predictions, g)
    within = compare(y, predictions, g, pairs)
    return {
        "person": direct,
        "difference": within,
        "shuffle": tail,
        "groups_with_contrasts": len(np.unique(g[pairs[0]])),
        "connection": direct["link"] and within["link"] and tail < 0.05,
        "superiority": direct["advantage"] and within["advantage"],
    }


def study(folder, download):
    if hashlib.sha256((HERE / "BATCH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    train, _, _ = load_gtex(folder, download)
    rho = pooled_correlation(Calibration.fit(train, True), train)
    z, g, family, signals = load(verify(folder, download, FILES) / FILE)
    out = {}
    for key, values in zip(METHODS, signals, strict=True):
        out[key] = {}
        for name, i in (("blood", 0), ("cheek", 1)):
            out[key][name] = panel(z, values[1 - i], values[i], g, family, rho)
    _, first = np.unique(family, return_index=True)
    out["families"] = {
        name: panel(
            z[first],
            signals[0, 1 - i, first],
            signals[0, i, first],
            g[first],
            family[first],
            rho,
        )
        for name, i in (("blood", 0), ("cheek", 1))
    }
    return {"plan": PLAN, "rho": rho, **out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = (
        json.dumps(clean(study(o.directory, o.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "batch.json"
    if o.check:
        if path.read_text() != body:
            raise SystemExit("Assay group results changed")
        print("Assay group results match.")
    else:
        path.write_text(body)
