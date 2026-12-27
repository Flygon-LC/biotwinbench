"""Compare different windows at the same landmark, with fully refitted controls."""

from hashlib import sha256

import numpy as np

from .evaluate import HERE, NAMES, band, model, read, weights
from .predict import fit, fold, score

PLAN = "a37d305218916f1e556471468c235e8e1786c20bd64f0f573bdcc4b0b78cce6c"


def rows(data, j):
    rows = []
    ids = []
    for i, a in enumerate(data):
        v = a[np.isfinite(a[:, 4 + j])][:4]
        if len(v) == 4:
            rows.append(v)
            ids.append(i)
    z = np.stack(rows)
    return (
        np.array(ids),
        z[:, 0, 0],
        z[:, :, 1],
        z[:, :, 2],
        z[:, 0, 3],
        z[:, :, j + 4] if j else np.log(z[:, :, 4]),
    )


def build(t, waves, sex, y):
    x = model.block(t, sex, waves, 4)
    p = y[:, :3]
    dt = np.diff(t, axis=1)
    d = np.diff(p, axis=1) / dt[:, :2]
    signals = {
        "first": d[:, 0],
        "middle": d[:, 1],
        "long": (p[:, 2] - p[:, 0]) / (t[:, 2] - t[:, 0]),
    }
    options = {
        "base": x,
        "latest": np.column_stack((x, p[:, 2])),
        "history": np.column_stack((x, p)),
    }
    return signals, options


def forecast(t, waves, sex, y, w, outer, inners):
    sig, opts = build(t, waves, sex, y)
    target = (y[:, 3] - y[:, 2]) / (t[:, 3] - t[:, 2])
    preds = {k: np.zeros_like(w) for k in [*sig, *opts]}
    for k in range(5):
        test = outer == k
        train = ~test
        wt = w[:, train]

        def train_predict(x, value, train=train, wt=wt, k=k):
            b = fit(x[train], value[train], wt, inners[k][train])
            return b[:, :1] + b[:, 1:] @ x.T

        for name, x in opts.items():
            pred = train_predict(x, target)
            preds[name][:, test] = pred[:, test]
            if name == "base":
                scale = (wt * (target[train] - pred[:, train]) ** 2).sum(1)
        for name, value in sig.items():
            r = value - train_predict(opts["base"], value)
            s = np.sqrt(scale / (wt * r[:, train] ** 2).sum(1))
            preds[name][:, test] = model.apply_update(
                preds["base"][:, test], r[:, test], s[:, None], model.PUBLISHED
            )
    mse = {k: score(target, v, w) for k, v in preds.items()}
    return {a + "_" + b: 100 * (1 - mse[a] / mse[b]) for a in sig for b in opts}


def compute(p, families, w, seed):
    _, g, t, waves, sex, y = p
    idx = np.searchsorted(families, g)
    outer = fold(families, seed)[idx]
    inner = [fold(families, seed * 10 + j)[idx] for j in range(5)]
    chunks = [
        forecast(t, waves, sex, y, a[:, idx], outer, inner)
        for a in np.array_split(w, max(1, len(w) // 40))
    ]
    return {k: np.concatenate([z[k] for z in chunks]) for k in chunks[0]}


def correlation(t, y, annual=True):
    d = np.diff(y, axis=-1)
    if annual:
        d = d / np.diff(t, axis=1)
    age = t[:, 0] - t[:, 0].mean()
    d = d - d.mean(axis=1, keepdims=True)
    d -= (
        age[None, :, None]
        * (d * age[None, :, None]).sum(1, keepdims=True)
        / (age @ age)
    )
    d /= np.sqrt((d * d).sum(1, keepdims=True))
    return (d[:, :, :2] * d[:, :, 2:3]).sum(1)


def placebo(p, order):
    ids, _, t, _, _, y = p
    observed = correlation(t, y[None, :, :])[0]
    raw = correlation(t, y[None, :, :], False)[0]
    dt = np.diff(t, axis=1)
    keep = np.abs(np.log(dt[:, 0] / dt[:, 1])) <= np.log(2)
    balanced = correlation(t[keep], y[None, keep, :])[0]
    shuffled = np.take_along_axis(y[None, :, :], order[:, ids, :], axis=2)
    return {
        "n": len(y),
        "observed": observed.tolist(),
        "difference": raw.tolist(),
        "balanced": balanced.tolist(),
        "balanced_n": int(keep.sum()),
    }, correlation(t, shuffled)


def run(folder, download=False):
    if sha256((HERE / "TARGET.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    data = read(folder, download)
    panels = [rows(data, j) for j in range(9)]
    fam = np.unique(np.concatenate([r[1] for r in panels]))
    w = weights(fam, 500, 5883)
    order = np.random.default_rng(5884).random((999, len(data), 4)).argsort(axis=2)
    points = {}
    boot = []
    scramble = []
    splits = []
    for k, p in zip(NAMES, panels, strict=True):
        points[k], fake = placebo(p, order)
        scramble.append(fake)
        z = compute(p, fam, w, 5890)
        points[k]["gain"] = {a: band(b) for a, b in z.items()}
        boot.append(z)
        splits.append([compute(p, fam, w[:1], 5890 + j) for j in range(1, 11)])
    fake = np.mean(scramble, axis=0)
    avg = {a: band(np.mean([r[a] for r in boot], axis=0)) for a in boot[0]}
    avg["contrast"] = band(
        np.mean([r["middle_base"] - r["first_base"] for r in boot], axis=0)
    )
    return {
        "plan": PLAN,
        "metrics": points,
        "gain": avg,
        "splits": {
            a: np.mean([[p[a][0] for p in row] for row in splits], axis=0).tolist()
            for a in boot[0]
        },
        "means": {
            a: np.mean([p[a] for p in points.values()], axis=0).tolist()
            for a in ("observed", "difference", "balanced")
        },
        "scrambled": [band(np.r_[x.mean(), x]) for x in fake.T],
    }
