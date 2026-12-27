"""After-the-fact transport, stronger comparators and refit uncertainty."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_clone as model

from . import joins, sources
from . import signature as s

PLAN = "b025779300182a3e10c47256c17c009818bef77152717eb6a6e0e19aee66a5d7"


def common(d):
    return (
        np.column_stack([d["x"][:, :2], d["normal"]]),
        d["y"],
        d["z"],
        d["g"],
        d["status"],
    )


def frozen(source, target):
    x, y, z, _g, _ = common(source)
    a, b, c, _, _ = common(target)
    n, m = len(y), len(b)
    mask = np.arange(n + m) < n
    errors = []
    for feature in (None, np.r_[z, c]):
        pred, _ = s.fit(
            np.vstack([x, a]),
            np.r_[y, np.zeros(m)],
            feature,
            np.arange(n + m),
            False,
            mask,
            55430,
        )
        errors.append(pred - b)
    rng = np.random.default_rng(55671)
    w = rng.multinomial(m, np.ones(m) / m, 10000) / m
    w = np.vstack([np.ones(m) / m, w])
    mse = w @ np.square(errors).T
    var = mse - (w @ np.array(errors).T) ** 2
    out = {
        "n": m,
        "bias": np.mean(errors, axis=1).tolist(),
        "rmse": np.sqrt(mse[0]).tolist(),
    }
    for k, q in [("raw", mse), ("centered", var)]:
        gain = 100 * (1 - q[:, 1] / q[:, 0])
        out[k] = [gain[0], *np.percentile(gain[1:], [2.5, 97.5])]
    return out


def ridge(x, y, w, train, valid):
    # Fit any number of output columns at the same penalties and weights.
    wt = w[train] / w[train].sum()
    mx = wt @ x[train]
    my = wt @ y[train]
    sd = np.sqrt(wt @ ((x[train] - mx) ** 2))
    sd[sd < 1e-9] = 1
    xt = (x[train] - mx) / sd
    cov = (xt.T * wt) @ xt
    rhs = (xt.T * wt) @ (y[train] - my)
    coef = np.linalg.solve(
        cov + np.logspace(-3, 1, 5)[:, None, None] * np.eye(len(mx)), rhs
    )
    coef = np.concatenate([coef, np.zeros_like(coef[:1])]) / sd[None, :, None]
    return (x[valid] - mx) @ coef + my, coef


def tune(x, y, w, mask, seed, groups):
    costs = []
    for held in s.folds(groups[mask], seed):
        valid = np.zeros_like(mask)
        valid[mask] = held
        if not w[valid].sum():
            continue
        pred, _ = ridge(x, y, w, mask & ~valid, valid)
        costs.append((pred[:, :, 0] - y[valid, 0]) ** 2 @ w[valid] / w[valid].sum())
    best = 5 - np.argmin(np.mean(costs, axis=0)[::-1])
    p, c = ridge(x, y, w, mask, ~mask)
    return p[best], c[best]


def estimate(data, weights):
    x, y, z, g, _ = data
    return tune(
        np.column_stack([x, z]), y[:, None], weights, np.ones(len(y), bool), 55430, g
    )[1][-1, 0]


def validate(data, weights, beta):
    x, y, z, g, _ = data
    errors = np.zeros((len(y), 4))
    pair = np.column_stack([y, z])
    for i, test in enumerate(s.folds(g, 55401)):

        def apply(a, b, test=test, i=i):
            return tune(a, b, weights, ~test, 55402 + i, g)[0] - b[test]

        errors[test, :2] = apply(x, pair)
        errors[test, 2:3] = apply(x, (y - beta * z)[:, None])
        errors[test, 3:] = apply(np.column_stack([x, z]), y[:, None])
    gram = (errors.T * weights) @ errors
    score = 100 * (1 - np.diag(gram)[2:] / gram[0, 0])
    return [*score, 100 * (1 - gram[2, 2] / gram[3, 3])], [
        200 * gram[0, 1] / gram[0, 0],
        100 * gram[1, 1] / gram[0, 0],
    ]


def resample(a, reps=500):
    data = [s.design(a[k], "main") for k in ("uk", "spain")]
    rng = np.random.default_rng(55672)
    sizes = [len(d[1]) for d in data]
    weights = [
        np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, reps)]) for n in sizes
    ]
    values = [[], []]
    curves = []
    for j in range(reps + 1):
        slopes = [estimate(d, w[j]) for d, w in zip(data, weights, strict=True)]
        for i in [0, 1]:
            beta = slopes[1 - i]
            v, curve = validate(data[i], weights[i][j], beta)
            if not j:
                curves.append(curve)
            values[i].append([beta, *v])
    out = {}
    for k, scores, curve in zip(["uk", "spain"], values, curves, strict=True):
        out[k] = {"curve": curve, "draws": reps}
        for h, name in enumerate(["external", "fixed", "local", "vs_local"]):
            v = np.array(scores)[:, h]
            out[k][name] = [v[0], *np.percentile(v[1:], [2.5, 97.5])]
    return out


def run(folder, download=False):
    if sha256((sources.HERE / "AUDIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed audit")
    raw = sources.load(folder, download)
    a = s.prepare(folder, download)
    files = s.old.fetch(folder / "paired")
    ig = joins.uk(files, a["uk"])
    a["germany"], excluded = joins.pcawg(files, a["spain"])
    out = {
        "plan": PLAN,
        "excluded": excluded,
        "full_transfer": {},
        "germany": {},
        "positive": {},
    }
    for k, t in [("uk", "spain"), ("spain", "uk")]:
        for h in [t, "germany"]:
            out["full_transfer"][k + "_to_" + h] = frozen(a[k], a[h])
        b = s.calibrate(s.design(a[k], "main"))
        out["germany"][k] = s.summarize(common(a["germany"]), b)
        x, y, z, g, f = s.design(a[t], "main")
        out["positive"][t] = s.summarize(tuple(v[z > 0] for v in (x, y, z, g, f)), b)
        if t == "uk":
            keep = np.isfinite(ig)
            val = ig[keep] - 98
            x = np.column_stack([np.delete(x[keep], -2, axis=1), val, val**2, val < 0])
            out["quantitative"] = s.summarize(
                (x, y[keep], z[keep], g[keep], val < 0), b
            )
    panels = []
    for ix, groups in raw["immune"]:
        subset = [q for q in groups if q[0] != "Memory B"]
        if len(subset) >= 2:
            panels.append((ix, subset))
    rate, omitted = model.source(model.contrasts(raw["transplant"]))
    out["no_memory"] = model.score(model.contrasts(panels), rate, omitted)
    out["refit"] = resample(a)
    return out
