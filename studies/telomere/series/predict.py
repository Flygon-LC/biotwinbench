"""Batched family bootstrap. Refits all penalties and scales inside the training folds."""

import numpy as np

from biotwinbench.simulators import telomere_series as model

from .evaluate import PLAN, band, check, panel, read, weights


def fold(g, seed):
    fam, inv = np.unique(g, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(fam)) % 5)[inv]


def fit_path(x, y, w):
    # Many resamples of one regression. Batch dimension precedes features.
    s = w.sum(1, keepdims=True)
    if (s <= 0).any():
        raise ValueError("Empty sample")
    a = w / s
    mx = a @ x
    my = a @ y
    dx = x[None, :, :] - mx[:, None, :]
    weighted = (dx * a[:, :, None]).transpose(0, 2, 1)
    c = weighted @ dx
    sd = np.sqrt(np.maximum(0, np.diagonal(c, axis1=1, axis2=2)))
    sd[sd < 1e-9] = 1
    cov = c / (sd[:, :, None] * sd[:, None, :])
    rhs = (weighted @ (y[None, :] - my[:, None])[:, :, None])[:, :, 0] / sd
    eig, basis = np.linalg.eigh(cov)
    projected = (basis.transpose(0, 2, 1) @ rhs[:, :, None]) / (
        eig[:, :, None] + np.logspace(-3, 2, 6)
    )
    b = (basis @ projected) / sd[:, :, None]
    b = np.concatenate((b, np.zeros_like(b[:, :, :1])), axis=2)
    intercept = my[:, None] - (mx[:, None, :] @ b)[:, 0, :]
    return np.concatenate((intercept[:, None, :], b), axis=1)


def fit(x, y, w, inner):
    cost = np.zeros((len(w), 7))
    a = np.column_stack((np.ones(len(y)), x))
    for i in range(5):
        v = inner == i
        coef = fit_path(x[~v], y[~v], w[:, ~v])
        e = a[v] @ coef - y[v, None]
        cost += np.sum(e**2 * w[:, v, None], axis=1)
    b = fit_path(x, y, w)
    return b[np.arange(len(w)), :, cost.argmin(1)]


def score(y, p, w):
    return (((p - y) ** 2) * w).sum(1) / w.sum(1)


def run_fold(p, stop, function, seed, w, shuffle=False, *, log_target=True):
    g, t, waves, sex, value, markers = p
    log = np.log(value) if log_target else value
    dt = np.diff(t, axis=1)
    rate = np.diff(log, axis=1) / dt
    prev, y = rate[:, 0], rate[:, stop - 2]
    base = model.block(t, sex, waves, stop)
    both = np.column_stack((base, prev, log[:, 0]))
    quad = np.column_stack((both, prev**2, log[:, 0] ** 2, prev * log[:, 0]))
    data = {
        "base": base,
        "early": np.column_stack((base, prev)),
        "history": both,
        "quadratic": quad,
    }
    if function:
        extra = np.column_stack(
            (markers[:, 1, :], (markers[:, 1, :] - markers[:, 0, :]) / dt[:, :1])
        )
        data.update(
            levels=np.column_stack((both, extra[:, :4])),
            linked=np.column_stack((both, extra)),
        )
        for j, k in enumerate(
            ("physiology", "cognition", "function", "frailty")
            if markers.shape[2] == 4
            else ()
        ):
            data[k] = np.column_stack((both, extra[:, [j, j + 4]]))
    names = [*data, "borrowed", "noise"]
    output = {k: np.zeros_like(w) for k in names}
    outer = fold(g, seed)
    rng = np.random.default_rng(seed)
    if shuffle:
        shuffled = np.zeros((999, len(g)))
    for k in range(5):
        test = outer == k
        train = ~test
        inner = fold(g[train], seed * 10 + k)
        wt = w[:, train]
        for name, x in data.items():
            b = fit(x[train], y[train], wt, inner)
            output[name][:, test] = b[:, :1] + b[:, 1:] @ x[test].T
            if name == "base":
                pred_y = b[:, :1] + b[:, 1:] @ base.T
            if shuffle and name == "linked":
                shifts = extra[test] @ b[0, -8:]
                shuffled[:, test] = (
                    output[name][0, test]
                    - shifts
                    + rng.permuted(np.tile(shifts, (999, 1)), axis=1)
                )
        b = fit(base[train], prev[train], wt, inner)
        first = prev - b[:, :1] - b[:, 1:] @ base.T
        scale = np.sqrt(
            (wt * (y[train] - pred_y[:, train]) ** 2).sum(1)
            / (wt * first[:, train] ** 2).sum(1)
        )
        weight = model.timing(dt[train, :2], wt) if stop == 3 else np.zeros(len(w))
        for name, c in (
            ("noise", weight),
            ("borrowed", np.full(len(w), model.PUBLISHED)),
        ):
            output[name][:, test] = model.apply_update(
                pred_y[:, test], first[:, test], scale[:, None], c[:, None]
            )
    losses = {k: score(y, v, w) for k, v in output.items()}
    count = None
    if shuffle:
        count = int(
            (np.mean((shuffled - y) ** 2, axis=1) <= losses["linked"][0] + 1e-15).sum()
        )
    return losses, count


def compare(p, stop, function, *, log_target=True):
    seed = 5851
    w = weights(p[0], 500, 5888)
    chunks = []
    for i in range(0, len(w), 50):
        part, count = run_fold(
            p,
            stop,
            function,
            seed,
            w[i : i + 50],
            function and i == 0,
            log_target=log_target,
        )
        chunks.append(part)
        if i == 0:
            shuffled = count
    merged = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    other = [
        run_fold(p, stop, function, seed + j, w[:1], log_target=log_target)[0]
        for j in range(1, 11)
    ]
    rows = {}

    def change(loss, a, b):
        return 100 * (1 - loss[a] / loss[b])

    for a in [k for k in merged if k not in ("base", "history", "quadratic")]:
        for b in ["base", "history", "quadratic"]:
            gains = change(merged, a, b)
            rows[a + "_" + b] = {
                "gain": band(gains),
                "splits": [float(change(o, a, b)[0]) for o in other],
            }
    out = {
        "n": len(p[0]),
        "families": len(np.unique(p[0])),
        "rmse": {k: float(np.sqrt(v[0])) for k, v in merged.items()},
        "comparisons": rows,
    }
    if function:
        out["as_good"] = shuffled
        out["meets"] = (
            all(
                rows["linked_" + k]["gain"][0] >= 5
                and rows["linked_" + k]["gain"][1] > 0
                for k in ("history", "quadratic")
            )
            and min(rows["linked_history"]["splits"]) > 0
            and (1 + shuffled) / 1000 < 0.05
        )
    return out


def run(folder, download=False):
    check()
    data = read(folder, download)
    out = {"plan": PLAN}
    for fn, name in [(False, "all"), (True, "linked")]:
        p = panel(data, function=fn)
        if len(p[0]) != (108 if fn else 163):
            raise ValueError("Missing required records")
        for end, h in ((3, "shared"), (4, "separate")):
            out[name + "_" + h] = compare(p, end, fn)
    return out
