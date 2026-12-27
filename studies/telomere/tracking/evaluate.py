"""Evaluate independently sourced time and tissue connections with whole-person splits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_infancy import slope
from biotwinbench.simulators.telomere_tracking import (
    fixed_forecast,
    refit,
    ridge,
    tissue_fit,
)
from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.longitudinal import wash
from studies.telomere.tissues.sources import load as load_gtex

from .sources import load

HERE = Path(__file__).resolve().parent
PLAN = "fd08ab9ff73b10e0cac7a346324b601893b5c17cac39edcdd8cb270ebb623501"


def low(v):
    n = len(v) // 4
    q = np.sort(v)[n - 1]
    return (v < q) + (v == q) * ((n - np.sum(v < q)) / np.sum(v == q))


def randomization(y, matrix, groups):
    """Each row contains alternative predictions for one fixed, held-out target."""
    if matrix.shape != (len(y), len(y)):
        raise ValueError("Assignment dimensions")
    rng = np.random.default_rng(8749)
    idx = np.broadcast_to(np.arange(len(y)), (9999, len(y))).copy()
    _, labels = np.unique(groups, axis=0, return_inverse=True)
    for k in np.unique(labels):
        mask = labels == k
        idx[:, mask] = rng.permuted(idx[:, mask], axis=1)
    err = (matrix[np.arange(len(y)), idx] - y) ** 2
    observed = np.mean((np.diag(matrix) - y) ** 2)
    return {
        "p": (1 + int(np.sum(err.mean(1) <= observed + 1e-14))) / 10000,
        "vs_shuffle": 100 * (1 - observed / err.mean()),
        "movable": int((np.bincount(labels)[labels] > 1).sum()),
    }


def report(y, preds, model, other=()):
    n = len(y)
    counts = np.random.default_rng(24011).multinomial(n, [1 / n] * n, size=10000)
    errors = {}
    metrics = {}
    for k, v in preds.items():
        if v.shape != y.shape or not np.isfinite(v).all():
            raise ValueError("Nonfinite predictions")
        e = v - y
        errors[k] = e * e
        metrics[k] = {
            "mse": np.mean(e**2),
            "bias": e.mean(),
            "mae": abs(e).mean(),
            "variance": e.var(),
            "low": low(v) @ low(y) / (n // 4),
        }

    def comparison(a, b):
        ea, eb = errors[a], errors[b]
        cuts = 100 * (1 - (ea.sum() - ea) / (eb.sum() - eb))
        boot = 100 * (1 - (counts @ ea) / (counts @ eb))
        return {
            "gain": 100 * (1 - ea.mean() / eb.mean()),
            "paired": np.percentile(boot, [2.5, 97.5]).tolist(),
            "drop": [cuts.min(), cuts.max()],
            "wins": int((ea < eb).sum()),
        }

    vs = {k: comparison(model, k) for k in preds if k != model}
    return {
        "n": n,
        "scores": metrics,
        "vs": vs,
        "refits": {k + "_vs_" + b: comparison(k, b) for k, b in other},
    }


def passes(pair, cutoff=0):
    return pair["gain"] >= cutoff and pair["paired"][0] > 0


def infants(data, dev, sex_dev, curves):
    x, y, sex = data
    seen = np.isfinite(x)
    valid = seen & np.isfinite(y)
    base = x[seen]
    mask = valid[seen]
    x, y, sex = x[valid], y[valid], sex[valid]
    d, g = curves
    direct = np.c_[dev[:, 0], sex_dev]
    delta = base.mean() - dev[:, 0].mean()
    inputs = np.c_[x, sex]
    preds = {
        "fixed": fixed_forecast(base, dev, d)[mask],
        "persist": x,
        "full": x + d,
        "none": np.full_like(y, base.mean() + d),
        "granulocyte": fixed_forecast(base, dev, g)[mask],
        "flat_time": fixed_forecast(base, dev, 0)[mask],
        "first_year": fixed_forecast(base, dev, 1.75 * np.log(10 / 11.2))[mask],
        "change": x + (dev[:, 1] - dev[:, 0]).mean(),
        "foreign_fit": ridge(direct, dev[:, 1], np.c_[x - delta, sex], [0.0])[:, 0]
        + delta,
    }
    rows = []
    for hold in range(len(y)):
        keep = np.arange(len(y)) != hold
        row = {
            "mean": y[keep].mean(),
            "sex": y[keep & (sex == sex[hold])].mean(),
            "ols": ridge(x[keep, None], y[keep], x[[hold], None], [0.0])[0, 0],
            "intercept": preds["fixed"][hold] + (y[keep] - preds["fixed"][keep]).mean(),
        }
        for quad in (False, True):
            row["local2" if quad else "local"] = refit(inputs, y, hold, quad)
        rows.append(row)
    preds.update({k: np.array([r[k] for r in rows]) for k in rows[0]})
    res = report(y, preds, "fixed")
    res["assignment"] = randomization(
        y, np.broadcast_to(preds["fixed"], (len(x), len(x))), sex
    )
    res["observed_shift"] = (y - x).mean()
    res["moves"] = [float(d), float(g)]
    v = res["vs"]
    res["passed"] = {
        "tracking": all(passes(v[k], 5) for k in ("full", "none"))
        and res["assignment"]["p"] <= 0.05
        and res["scores"]["fixed"]["variance"] < y.var(),
        "timing": all(passes(v[k]) for k in ("flat_time", "first_year", "granulocyte")),
        "superiority": all(
            passes(v[k]) for k in ("persist", "ols", "local", "local2", "intercept")
        ),
    }
    return res


def tissue(z, x, y, rho, label):
    rows, alternatives = zip(
        *(tissue_fit(z, x, y, i, rho) for i in range(len(y))), strict=True
    )
    preds = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    if label == "blood":
        preds["persist"] = z[:, 2]
    m = np.stack(alternatives)
    np.testing.assert_allclose(np.diag(m), preds["factor"])
    result = report(y, preds, "factor", [("joint", "local"), ("joint2", "local2")])
    result["assignment"] = randomization(y, m, np.isfinite(x))
    result["usable"] = int(np.isfinite(x).any(1).sum())
    result["passed"] = {
        "link": all(
            passes(v, 5) for v in [result["vs"]["base"], *result["refits"].values()]
        )
        and result["assignment"]["p"] <= 0.05,
        "superiority": all(
            passes(result["vs"][k]) for k in ("average_fit", "joint", "joint2")
        ),
    }
    return result


def study(folder, download=False):
    if hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    shifts, dutch, panels = load(folder, download)
    train, _, _ = load_gtex(folder, download)
    rho = pooled_correlation(Calibration.fit(train, True), train)
    panel = wash.load(folder, download)
    x = panel.baseline[:, 7]
    dev = np.c_[x, x + panel.change[:, 0]]
    if len(x) != 535 or round(slope(dev), 6) != 0.677865 or round(rho, 6) != 0.168531:
        raise ValueError("Training sources changed")
    return {
        "plan": PLAN,
        "rho": rho,
        "memory": slope(dev),
        "dutch": infants(dutch, dev, panel.baseline[:, 3], shifts),
        **{name: tissue(*values, rho, name) for name, values in panels.items()},
    }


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
    path = HERE / "results.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Tracking comparison changed")
        print("Tracking comparison matches.")
    else:
        path.write_text(body)
