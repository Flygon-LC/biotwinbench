"""Person-held-out checks of a stable blood measurement and later function.

The latent-level update treats two noisy measurements symmetrically. It makes no
assumption about replication, neural tissue, causal pathways or clinical use.
"""

import numpy as np


def pooled_state(earlier, latest):
    """Posterior mean of a stable level with equal precision and flat prior."""
    return (np.asarray(earlier, float) + np.asarray(latest, float)) / 2


def design(x):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid design")
    return np.column_stack([np.ones(len(x)), x])


def leave_out(x, y, weights):
    """Weighted OLS. Remove all weight of person i before predicting i.

    Group-deletion identity. Typically used for paired bootstrap samples.
    """
    z = design(x)
    y = np.asarray(y, float)
    weights = np.asarray(weights, float)
    if (
        weights.ndim != 2
        or weights.shape[1] != len(z)
        or y.shape != (len(z),)
        or not np.isfinite(y).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Invalid outcomes or weights")
    xw = z.T[None, :, :] * weights[:, None, :]
    inv = np.linalg.inv(xw @ z)
    hat = (z @ inv * z).sum(-1) * weights
    if np.any(1 - hat < 1.0e-8):
        raise ValueError("Degenerate fold")
    fitted = ((inv @ (xw @ y)[:, :, None])[:, :, 0]) @ z.T
    return y + (fitted - y) / (1 - hat)


def samples(n, draws, seed):
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)])


def loss(y, pred, w):
    return ((pred - y) ** 2 * w).sum(1) / w.sum(1)


def relative(base, candidate):
    """Percentage reduction in paired squared error. First row is unresampled."""
    if (base <= 0).any():
        raise ValueError("No reference variation")
    r = 100 * (1 - candidate / base)
    return {"gain": r[0], "interval": np.quantile(r[1:], [0.025, 0.975]).tolist()}


def continuous(t, draws=2000, seed=912, age=None, steps=1):
    """Compare the same sufficient statistic in separate locally calibrated fits."""
    t = np.asarray(t, float)
    if t.ndim != 2 or t.shape[1] != 3 or not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("Use positive complete triples")
    a, b, y = t.T
    state = pooled_state(a, b)
    w = samples(len(y), draws, seed)
    aa = a if age is None else np.column_stack([a, age])
    latest = b if age is None else np.column_stack([b, age])
    avg = state if age is None else np.column_stack([state, age])
    fits = {
        "first": aa,
        "latest": latest,
        "pooled": avg,
        "both": np.column_stack([a, latest]),
        "quadratic": np.column_stack([latest, b * b]),
    }
    preds = {key: leave_out(val, y, w) for key, val in fits.items()}
    preds.update(copy=b, average=state, linear_trend=b + steps * (b - a))
    err = {k: loss(y, v, w) for k, v in preds.items()}
    comps = {k: relative(v, err["pooled"]) for k, v in err.items() if k != "pooled"}
    comps["raw_average_vs_copy"] = relative(err["copy"], err["average"])
    d = (preds["latest"][0] - y) ** 2 - (preds["pooled"][0] - y) ** 2
    return {
        "n": len(y),
        "rmse": {k: np.sqrt(v[0]) for k, v in err.items()},
        "vs": comps,
        "wins": int(np.sum(d > 0)),
        "mean_difference": d.mean(),
        "largest_share": np.max(d) / np.sum(abs(d)),
    }


def mismatch(t, draws=1999, seed=912):
    """Local permutation check. Approximate conditioning on latest, not a formal null."""
    a, b, y = np.asarray(t, float).T
    order = np.argsort(b, kind="stable")
    rng = np.random.default_rng(seed)
    ix = np.tile(np.arange(len(a)), (draws + 1, 1))
    for block in np.array_split(order, max(1, len(a) // 5)):
        ix[1:, block] = block[rng.random((draws, len(block))).argsort(1)]
    x = pooled_state(a[ix], b)
    x -= x.mean(1, keepdims=True)
    norm = (x * x).sum(1)
    fitted = y.mean() + x * ((x @ y) / norm)[:, None]
    err = (((fitted - y) / (1 - 1 / len(a) - x * x / norm[:, None])) ** 2).mean(1)
    return {
        "draws": draws,
        "paired_rmse": np.sqrt(err[0]),
        "mismatched_median_rmse": np.sqrt(np.median(err[1:])),
        "as_good": int(np.sum(err[1:] <= err[0])),
    }


def expit(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def logistic_fit(x, y, train, test, w, penalty=2.0):
    """Batched Newton solver. Each resample has its own training-only scales."""
    if penalty <= 0 or np.any(train & test):
        raise ValueError("Invalid split or penalty")
    weight = w[:, train]
    z, ytrain = x[train], y[train]
    n = weight.sum(1, keepdims=True)
    mu = (weight @ z) / n
    sd = np.sqrt(np.maximum(0, weight @ (z * z) / n - mu * mu))
    sd[sd < 1.0e-7] = 1.0

    def normalize(part):
        f = (part[None, :, :] - mu[:, None, :]) / sd[:, None, :]
        return np.concatenate([np.ones((*f.shape[:2], 1)), f], axis=2)

    X = normalize(z)
    events = weight @ ytrain
    if (events == 0).any() or (events >= n[:, 0]).any():
        raise ValueError("Single-class training fold")
    beta = np.zeros((len(w), X.shape[-1]))
    beta[:, 0] = np.log(events / (n[:, 0] - events))
    reg = np.eye(X.shape[-1]) * penalty
    reg[0, 0] = 0.0
    for _ in range(60):
        prob = expit((X @ beta[:, :, None])[:, :, 0])
        g = ((weight * (prob - ytrain))[:, None, :] @ X)[:, 0, :] + beta @ reg
        if np.max(abs(g)) < 1.0e-8:
            break
        H = np.swapaxes(X, 1, 2) @ (X * (weight * prob * (1 - prob))[:, :, None]) + reg
        step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        delta = abs((X @ step[:, :, None])[:, :, 0]) * (weight > 0)
        beta -= step / np.maximum(1, np.max(delta, axis=1, keepdims=True) / 1.5)
    else:
        raise ArithmeticError("Logistic fit did not converge")
    return expit((normalize(x[test]) @ beta[:, :, None])[:, :, 0])


def folds(n, seed=72103):
    return np.random.default_rng(seed).permutation(n) % 5


def brier(x, y, w, fold, penalty=2.0):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (
        not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or len(x) != len(y)
        or set(fold) != set(range(5))
    ):
        raise ValueError("Need finite features, five folds and a binary label")
    p = np.empty_like(w, dtype=float)
    for i in range(5):
        test = fold == i
        for start in range(0, len(w), 128):
            sl = slice(start, start + 128)
            p[sl, test] = logistic_fit(x, y, ~test, test, w[sl], penalty)
    return loss(y, p, w)


def binary(history, marker, y, draws=2000, seed=72103, penalty=2.0, splits=50):
    """Paired scores. Whole participants stay in the same fold on every bootstrap."""
    y = np.asarray(y, float)
    w = samples(len(y), draws, seed + 5)
    x = np.asarray(history, float)
    full = np.column_stack([x, marker])

    def compare(weights, k, alpha):
        f = folds(len(y), k)
        return (brier(x, y, weights, f, alpha), brier(full, y, weights, f, alpha))

    base, linked = compare(w, seed, penalty)
    sensitivity = []
    for k in range(splits):
        a, b = compare(w[:1], seed + k, penalty)
        sensitivity.append(float(100 * (1 - b[0] / a[0])))
    penalties = {}
    for lmbda in (0.5, 8.0):
        a, b = compare(w[:1], seed, lmbda)
        penalties[str(lmbda)] = 100 * (1 - b[0] / a[0])
    return dict(
        n=len(y),
        events=int(y.sum()),
        base=base[0],
        linked=linked[0],
        **relative(base, linked),
        folds={
            "splits": splits,
            "wins": sum(z > 0 for z in sensitivity),
            "median": np.median(sensitivity),
            "span": [min(sensitivity), max(sensitivity)],
        },
        penalties=penalties,
    )


def family_out(x, y, w, groups):
    """OLS residual correction for deleting a singleton or a whole pair.

    Every member of a given family carries the same multiplicity. For a
    two-member group solve (I - H_gg) e_deleted = e_full as a 2 by 2 system.
    """
    z = design(x)
    ids, inv, count = np.unique(groups, return_counts=True, return_inverse=True)
    if count.max() > 2 or w.shape[1] != len(ids) or len(inv) != len(z) or np.any(w < 0):
        raise ValueError("Expected weights by family and groups of size one or two")
    weights = w[:, inv]
    xw = z.T[None, :, :] * weights[:, None, :]
    inverse = np.linalg.inv(xw @ z)
    transformed = z @ inverse
    diag = 1 - (transformed * z).sum(-1) * weights
    fitted = ((inverse @ (xw @ y)[:, :, None])[:, :, 0]) @ z.T
    residual = y - fitted
    if (diag <= 1.0e-8).any():
        raise ValueError("Singular individual deletion")
    err = residual / diag
    if np.any(count == 2):
        idx = np.argsort(inv, kind="stable")
        idx = idx[count[inv[idx]] == 2].reshape(-1, 2)
        i, j = idx.T
        off = (transformed[:, i] * z[j]).sum(-1) * weights[:, i]
        det = diag[:, i] * diag[:, j] - off**2
        if (det <= 1.0e-8).any():
            raise ValueError("Singular family deletion")
        err[:, i] = (diag[:, j] * residual[:, i] + off * residual[:, j]) / det
        err[:, j] = (diag[:, i] * residual[:, j] + off * residual[:, i]) / det
    return y - err


def chronology(t, groups, draws=999, seed=547):
    a, b, y = t.T
    weights = np.ones((1, len(np.unique(groups))))

    def score(x):
        return float(np.mean((family_out(x, y, weights, groups)[0] - y) ** 2))

    true = score(t[:, :2])
    mean = score(pooled_state(a, b))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(draws):
        swap = rng.integers(0, 2, len(t)).astype(bool)
        null.append(
            score(np.column_stack([np.where(swap, a, b), np.where(swap, b, a)]))
        )
    return {
        "draws": draws,
        "free_rmse": np.sqrt(true),
        "mean_rmse": np.sqrt(mean),
        "swapped_median_rmse": np.sqrt(np.median(null)),
        "as_good": int(np.sum(np.asarray(null) <= true)),
    }


def family_errors(t, groups, draws=2000, seed=912):
    a, b, y = t.T
    ids, inv = np.unique(groups, return_inverse=True)
    w = samples(len(ids), draws, seed)
    weights = w[:, inv]
    state = pooled_state(a, b)
    err = {}
    for name, x in {
        "first": a,
        "latest": b,
        "quadratic": np.column_stack([b, b * b]),
        "both": t[:, :2],
        "pooled": state,
    }.items():
        pred = np.vstack(
            [family_out(x, y, w[i : i + 128], groups) for i in range(0, len(w), 128)]
        )
        err[name] = loss(y, pred, weights)
    err["copy"] = loss(y, b, weights)
    err["average"] = loss(y, state, weights)
    return err


def family_panel(t, groups, draws=2000):
    ids = np.unique(groups)
    err = family_errors(t, groups, draws)
    raw = relative(err.pop("copy"), err.pop("average"))
    return {
        "n": len(t),
        "families": len(ids),
        "rmse": {name: np.sqrt(v[0]) for name, v in err.items()},
        "vs": {k: relative(v, err["pooled"]) for k, v in err.items() if k != "pooled"},
        "raw": raw,
    }


def applied_losses(
    history, marker, y, train, test, draws=2000, seed=1321, controls=None
):
    """Source-only refitting and independent resampling of source and target people."""
    y = np.array(y, float)
    if (train & test).any() or not np.all(train | test):
        raise ValueError("Expected partition of people")
    w = np.empty((draws + 1, len(y)))
    w[:, train] = samples(int(train.sum()), draws, seed)
    w[:, test] = samples(int(test.sum()), draws, seed + 1)

    def evaluate(x):
        pred = np.vstack(
            [
                logistic_fit(x, y, train, test, w[i : i + 128])
                for i in range(0, len(w), 128)
            ]
        )
        return loss(y[test], pred, w[:, test])

    return {
        "clinical": evaluate(history),
        "linked": evaluate(np.column_stack([history, marker])),
        **{k: evaluate(z) for k, z in (controls or {}).items()},
    }


def apply_elsewhere(history, marker, y, train, test, draws=2000, seed=1321):
    errors = applied_losses(history, marker, y, train, test, draws, seed)
    baseline, linked = errors["clinical"], errors["linked"]
    return {
        "train": int(train.sum()),
        "n": int(test.sum()),
        "base": baseline[0],
        "linked": linked[0],
        **relative(baseline, linked),
    }


def tipping(history, marker, y, missing):
    """Every binary completion of missing labels and all one-person omissions."""
    from itertools import product

    size = len(y)
    if missing.dtype != bool or missing.sum() > 10:
        raise ValueError("Require at most ten missing labels")
    fold = folds(size)
    full = np.column_stack([history, marker])

    def gains(outcome, w):
        a = brier(history, outcome, w, fold)
        b = brier(full, outcome, w, fold)
        return 100 * (1 - b / a)

    def summarize(v):
        return {
            "cases": len(v),
            "wins": int(np.sum(v > 0)),
            "min": min(v),
            "max": max(v),
        }

    filled = []
    for choice in product([0.0, 1.0], repeat=int(missing.sum())):
        yy = y.copy()
        yy[missing] = choice
        filled.append(gains(yy, np.ones((1, size)))[0])
    return {
        "assignments": summarize(np.array(filled)),
        "omissions": summarize(gains(y, 1 - np.eye(size))),
    }


def from_history(history, w):
    """Forecast a third assay without using outcomes or their availability."""
    if history.ndim != 2 or history.shape[1] != 2 or not np.isfinite(history).all():
        raise ValueError("Only complete pairs are valid")
    if not np.isfinite(w).all() or np.any(w < 0) or (w.sum(1) <= 0).any():
        raise ValueError("Invalid batch weights")
    a, b = history.T
    weights = w / w.sum(1, keepdims=True)
    u, v = (weights @ history).T
    x = a - u[:, None]
    z = b - v[:, None]
    denom = (weights * (x * x + z * z)).sum(1)
    if np.any(denom <= 0):
        raise ValueError("No variation in history")
    r = np.clip(2 * (weights * x * z).sum(1) / denom, 0, 1)[:, None]
    mean = v[:, None]
    return r, {
        "average": pooled_state(a, b),
        "copy": b,
        "one": mean + r * z,
        "two": mean + 2 * r / (1 + r) * (pooled_state(a, b) - mean),
        "centered": mean + r / (1 + r) * (x + z),
    }
