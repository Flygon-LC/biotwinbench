"""An age-trend forecast with a persistent family covariance and nested control models."""

import numpy as np

K = 0.3758127
GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def family_update(x, z, r, k=K):
    """State update given individual level, family reading and trained persistence."""
    if not 0 <= k < 1:
        raise ValueError("expected a correlation below one")
    return r * x + k * (1 - r) * (z - k * x) / (1 - k * k)


def folds(groups, count=5, seed=7341):
    ids = np.unique(groups)
    if len(ids) < count:
        raise ValueError("too few families")
    out = np.full(len(groups), -1, int)
    for j, s in enumerate(
        np.array_split(np.random.default_rng(seed).permutation(ids), count)
    ):
        out[np.isin(groups, s)] = j
    return out


def linear(b, m, y, train, test, counts):
    """Vectorized weighted refits. Each row in counts defines one family bootstrap."""
    h = b[train]
    v = np.column_stack([m, y])[train]
    wt = h.T * counts[:, None, train]
    coef = np.linalg.solve(wt @ h, wt @ v)
    residual = v - h @ coef
    cov = (residual.swapaxes(-2, -1) * counts[:, None, train]) @ residual
    slope = (cov[:, 0, 2] / cov[:, 0, 0])[:, None]
    zonly = (cov[:, 1, 2] / cov[:, 1, 1])[:, None]
    joint = np.linalg.solve(cov[:, :2, :2], cov[:, :2, 2:3])
    fit = b[test] @ coef
    x, z = np.moveaxis(m[test] - fit[:, :, :2], -1, 0)
    trend = fit[:, :, 2]
    return {
        "trend": trend,
        "persist": np.broadcast_to(m[test, 0], trend.shape),
        "own": trend + slope * x,
        "imported": trend + family_update(x, z, slope),
        "paired": trend + joint[:, 0] * x + joint[:, 1] * z,
        "masked": trend + K * z,
        "learned_mask": trend + zonly * z,
    }, K * (1 - slope) / (1 - K * K)


def forecasts(b, m, y, fold, counts):
    pred = {}
    factor = np.empty((len(counts), len(b)))
    for f in np.unique(fold):
        held = fold == f
        fitted, scale = linear(b, m, y, ~held, held, counts)
        factor[:, held] = scale
        for name, z in fitted.items():
            if name not in pred:
                pred[name] = np.empty_like(factor)
            pred[name][:, held] = z
    return pred, factor


def expand(x, quadratic):
    if not quadratic:
        return x
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack([x, x[:, i] * x[:, j]])


def ridge(x, y, train, test):
    center = x[train].mean(0)
    scale = x[train].std(0)
    z = (x - center) / np.where(scale > 1e-10, scale, 1)
    h = z[train]
    v = y[train]
    a = h.T @ h
    g = h.T @ (v - v.mean())
    return np.column_stack(
        [
            v.mean() + z[test] @ np.linalg.solve(a + len(h) * p * np.eye(len(g)), g)
            for p in GRID
        ]
    )


def tune(x, y, groups, outer):
    pred = np.empty_like(y)
    for k in np.unique(outer):
        train = outer != k
        inner = folds(groups[train], 4, 912 + k)
        err = np.zeros(len(GRID))
        for j in range(4):
            hat = ridge(x[train], y[train], inner != j, inner == j)
            err += np.sum((hat - y[train][inner == j, None]) ** 2, axis=0)
        pred[~train] = ridge(x, y, train, ~train)[:, np.argmin(err)]
    return pred


def controls(b, m, y, family, outer):
    return {
        f"{name}_{basis}": tune(
            expand(np.column_stack([b[:, 1:], m[:, :p]]), quad), y, family, outer
        )
        for name, p in [("own", 1), ("paired", 2)]
        for basis, quad in [("linear", False), ("quadratic", True)]
    }


def weighted(x, y, w, expand_grid=True):
    """Frequency-weighted ridge with training-only scaling and free intercept."""
    w = w / w.sum(1, keepdims=True)
    mx = w @ x
    my = w @ y
    xc = x - mx[:, None, :]
    scale = np.sqrt((w[:, :, None] * xc**2).sum(1))
    xstd = xc / np.where(scale[:, None, :] > 1e-10, scale[:, None, :], 1.0)
    lhs = xstd.swapaxes(1, 2) * w[:, None, :]
    gram = lhs @ xstd
    rhs = (lhs @ (y - my[:, None])[:, :, None])[:, None]
    penalties = (
        np.array(GRID) if expand_grid is True else np.asarray(expand_grid)[:, None]
    )
    fit = np.linalg.solve(
        gram[:, None] + np.eye(gram.shape[1]) * penalties[..., None, None], rhs
    )[..., 0]
    beta = fit / np.where(scale[:, None, :] > 1e-10, scale[:, None, :], 1.0)
    return beta, my[:, None] - (beta * mx[:, None, :]).sum(2)


def bootstrap_ridge(x, y, group, fold, count):
    """Inner selection and final fit in each resampled population."""
    updated = np.empty((len(count), len(y)))
    for j in range(5):
        train = fold != j
        h = x[train]
        target = y[train]
        weight = count[:, train]
        inner = folds(group[train], 4, 912 + j)
        error = np.zeros((len(count), len(GRID)))
        for i in range(4):
            keep = inner != i
            beta, alpha = weighted(h[keep], target[keep], weight[:, keep])
            residual = (beta @ h[~keep].T + alpha[:, :, None]) - target[~keep]
            error += (weight[:, None, ~keep] * residual**2).sum(2)
        beta, alpha = weighted(
            h, target, weight, np.asarray(GRID)[np.argmin(error, axis=1)]
        )
        updated[:, ~train] = beta[:, 0, :] @ x[~train].T + alpha
    return updated


def state_design(trend, markers, kind, quadratic=False):
    state = {
        "empty": markers[:, :0],
        "own": markers[:, :1],
        "mean": markers.mean(1, keepdims=True),
        "paired": markers,
    }[kind]
    return expand(np.column_stack([trend[:, 1:], state]), quadratic)


def paired_ridge(b, m, y, group, fold, kind, quadratic=False, clip=False):
    """Hold families out, returning the actual and identity-swapped predictions."""
    out = np.zeros((len(y), 2))

    def features(train):
        v = m
        if clip:
            low, high = np.percentile(m[train], [5, 95], axis=0)
            v = np.clip(m, low, high)
            swapped = np.clip(m[:, ::-1], low, high)
        else:
            swapped = m[:, ::-1]
        return state_design(b, v, kind, quadratic), state_design(
            b, swapped, kind, quadratic
        )

    for j in range(5):
        train = fold != j
        inner = folds(group[train], 4, 912 + j)
        err = np.zeros(len(GRID))
        for i in range(4):
            sub = train.copy()
            sub[train] = inner != i
            val = train & ~sub
            x, _ = features(sub)
            err += np.square(ridge(x, y, sub, val) - y[val, None]).sum(0)
        idx = np.argmin(err)
        for k, x in enumerate(features(train)):
            # Scaling and coefficients for both queries come from unswapped training data.
            if k == 0:
                actual = x
            else:
                x = np.where(train[:, None], actual, x)
            out[~train, k] = ridge(x, y, train, ~train)[:, idx]
    return out


def shared_gap(x, y, context, fold, count):
    """Exchangeable family and individual forecasts, with frequency-weighted refits.

    Each row holds one family, each column one twin. Swapping the two columns
    of any family permutes its predictions and leaves the other families alone.
    """
    n = len(x)
    if x.shape != (n, 2) or x.shape != y.shape or count.shape[1] != n:
        raise ValueError("Expected two people per family")
    mean = y.mean(1)
    dx = x[:, 0] - x[:, 1]
    dy = y[:, 0] - y[:, 1]
    full = np.column_stack([np.ones(n), context, x.mean(1)])
    output = {
        k: np.empty((len(count), n, 2))
        for k in ("both", "no_mean", "no_gap", "context")
    }
    for j in np.unique(fold):
        t = fold != j
        w = count[:, t]
        scale = (w @ (dx[t] * dy[t])) / (w @ (dx[t] ** 2))
        half_gap = scale[:, None, None] * dx[~t, None] * np.array([0.5, -0.5])
        for design, with_gap, tie in (
            (full, "both", "no_gap"),
            (full[:, :-1], "no_mean", "context"),
        ):
            h = design[t]
            weight = h.T * w[:, None, :]
            coef = np.linalg.solve(weight @ h, (weight @ mean[t])[:, :, None])
            level = design[~t] @ coef
            output[with_gap][:, ~t] = level + half_gap
            output[tie][:, ~t] = level
    return output
