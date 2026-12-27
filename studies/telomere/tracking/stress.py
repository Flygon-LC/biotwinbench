"""Refit all assignments and omit all pairs in the small blood panel."""

import argparse
import hashlib
import json
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_tracking import (
    fixed_forecast,
    refit,
    ridge,
    shared,
    tissue_fit,
)
from biotwinbench.simulators.tissue_telomeres import Calibration, pooled_correlation
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.longitudinal import wash
from studies.telomere.tissues.sources import load as load_gtex

from .evaluate import HERE, low
from .sources import load

PLAN = "fd3559834335bf93c8e8b839c6e89b3453f21ca98204e7773f509016481fc32b"


def assignments(x):
    patterns, group = np.unique(np.isfinite(x), axis=0, return_inverse=True)
    sets = [np.flatnonzero(group == i) for i, pat in enumerate(patterns) if pat.any()]
    # Keep the no-source participants stationary. Only used for this small panel.
    if max(map(len, sets)) > 5 or len(sets) > 3:
        raise ValueError("Too many assignments")
    indices = np.array(list(product(*[permutations(g) for g in sets])), dtype=object)
    order = np.tile(np.arange(len(x)), (len(indices), 1))
    for j, g in enumerate(sets):
        order[:, g] = np.array(list(indices[:, j]), int)
    return order, sets


def all_fits(z, x, y, rho, order, base_penalty=0.1, source_penalty=0.1, guard=None):
    """Independently solve each fold, using linearity in source responses to batch permutations."""
    present = np.isfinite(x)
    base = np.c_[z, present]
    expected = np.empty(len(y))
    out = np.empty(order.shape)
    for j in range(len(y)):
        tr = np.arange(len(y)) != j
        fit = ridge(base[tr], y[tr], base, [base_penalty])[:, 0]
        expected[j] = fit[j]
        scale = np.sqrt(np.mean((y[tr] - fit[tr]) ** 2))
        signals = np.full((len(order), x.shape[1]), np.nan)
        for k in np.flatnonzero(present[j]):
            use = tr & present[:, k]
            a = z[use]
            center = a.mean(0)
            sd = a.std(0)
            b = (z - center) / np.where(sd > 1e-10, sd, np.inf)
            m = b[use]
            # Predict each response column using training-only covariates and an intercept.
            mat = b @ np.linalg.solve(
                m.T @ m + source_penalty * len(m) * np.eye(m.shape[1]), m.T
            ) + 1 / len(m)
            src = x[order, k]
            pred = src[:, use] @ mat.T
            denom = np.sqrt(np.mean((src[:, use] - pred[:, use]) ** 2, axis=1))
            if np.any(denom < 1e-10):
                raise ValueError("Constant source")
            signals[:, k] = (src[:, j] - pred[:, j]) / denom
            if guard is not None:
                from biotwinbench.simulators.telomere_tracking import precision_factor

                signals[:, k] *= precision_factor(mat, use, j)
                if guard == "bounded":
                    signals[:, k] = np.clip(signals[:, k], -2, 2)
        out[:, j] = expected[j] + scale * shared(signals, rho)
    return expected, out


def delta(y, p, b):
    return 100 * (1 - np.mean((p - y) ** 2) / np.mean((b - y) ** 2))


def paired_deletions(z, x, y, rho):
    gains = []
    for i, j in combinations(range(len(y)), 2):
        keep = np.ones(len(y), bool)
        keep[[i, j]] = False
        a, b, c = z[keep], x[keep], y[keep]
        prior, model = all_fits(a, b, c, rho, np.arange(len(c))[None, :])
        base = np.c_[a, np.isfinite(b)]
        pred = [
            np.array([refit(des, c, h, False) for h in range(len(c))])
            for des in (base, np.c_[base, b])
        ]
        gains.append([delta(c, model[0], prior), delta(c, pred[1], pred[0])])
    return [
        {
            "min": v.min(),
            "max": v.max(),
            "nonpositive": int(sum(v <= 0)),
            "total": len(v),
        }
        for v in np.array(gains).T
    ]


def blood(z, x, y, rho):
    order, groups = assignments(x)
    baseline, models = all_fits(z, x, y, rho, order)
    if len(order) != 28800:
        raise ValueError("Changed assignments")
    for i in [0, 317, 28800 - 1]:
        ref = [tissue_fit(z, x[order[i]], y, h, rho)[0] for h in range(len(y))]
        for k, v in (("base", baseline), ("factor", models[i])):
            np.testing.assert_allclose([d[k] for d in ref], v, rtol=1e-9, atol=1e-10)
    losses = abs(models - y)
    p = models[0]
    useful = np.isfinite(x).any(1)
    out = {
        "n": len(p),
        "with_oral": int(useful.sum()),
        "assignments": len(order),
        "gain": delta(y, p, baseline),
        "mae_gain": 100 * (1 - losses[0].mean() / np.mean(abs(y - baseline))),
        "with_oral_gain": delta(y[useful], p[useful], baseline[useful]),
        "wins": int(np.sum(losses[0] < abs(y - baseline))),
        "vs_mean_inputs": delta(y, p, np.nanmean(np.c_[z[:, -1], x], axis=1)),
    }
    for exp in [1, 2]:
        v = (losses**exp).mean(1)
        out["as_good_" + str(exp)] = int(sum(v <= v[0] + 1e-14))
    out["drop_group"] = sorted(
        [delta(*[np.delete(a, g) for a in (y, p, baseline)]) for g in groups]
    )
    for key, s, bpen, spen in [
        ("strong", z, 1.0, 1.0),
        ("target", z, 1.0, 0.1),
        ("sources", z, 0.1, 1.0),
        ("no_demo", z[:, -1:], 0.1, 0.1),
    ]:
        b, m = all_fits(s, x, y, rho, order[:1], bpen, spen)
        out[key] = delta(y, m[0], b)
    out["deletions"] = paired_deletions(z, x, y, rho)
    return out


def dutch(data, panel, step):
    x, y, sex = data
    seen = np.isfinite(x)
    base = x[seen]
    use = np.isfinite(x + y)
    x, y, sex = x[use], y[use], sex[use]
    a = panel.baseline[:, 7]
    b = a + panel.change[:, 0]
    dev = np.c_[a, b]
    fixed = fixed_forecast(base, dev, step)[np.isfinite(data[1][seen])]
    equal = np.full_like(y, base.mean() + step)
    adjusted = (
        ridge(
            np.c_[a, panel.baseline[:, 3]],
            b,
            np.c_[x - base.mean() + a.mean(), sex],
            [0.0],
        )[:, 0]
        - b.mean()
        + base.mean()
        + step
    )
    shifts = [fixed, fixed - step, fixed - step + 1.75 * np.log(10 / 11.2)]
    np.testing.assert_allclose(
        [np.var(p - y) for p in shifts], np.var(fixed - y), rtol=1e-12
    )
    return {
        "variance_gain": 100 * (1 - np.var(fixed - y) / y.var()),
        "vs_adjusted": delta(y, fixed, adjusted),
        "mae_gain": 100 * (1 - np.mean(abs(fixed - y)) / np.mean(abs(equal - y))),
        "hits": round(low(fixed) @ low(y)),
        "count": len(y) // 4,
        "sex_gains": [delta(y[s], fixed[s], equal[s]) for s in (sex == 0, sex == 1)],
    }


def study(folder):
    if hashlib.sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    curves, netherlands, panels = load(folder)
    train, _, _ = load_gtex(folder)
    rho = pooled_correlation(Calibration.fit(train, True), train)
    return {
        "plan": PLAN,
        "dutch": dutch(netherlands, wash.load(folder), curves[0]),
        "blood": blood(*panels["blood"], rho),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = json.dumps(clean(study(o.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "stress.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Stress comparison changed")
        print("Stress comparison matches.")
    else:
        path.write_text(body)
