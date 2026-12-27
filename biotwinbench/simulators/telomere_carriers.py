"""Conditional event-rate transfer across diagnosis groups, for aggregate tests only."""

import numpy as np
from scipy.special import expit, xlogy

PENALTIES = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
FIELDS = {
    "constant": (),
    "mix": (0, 1, 2, 3, 4),
    "source": (0, 1, 2, 3, 4, 5),
    "population": (0, 1, 2, 3, 4, 6, 7),
    "full": tuple(range(8)),
    "pgs": (0, 1, 2, 3, 4, 5, 6),
    "residual": (0, 1, 2, 3, 4, 5, 7),
    "flex_source": (0, 1, 2, 3, 4, 5, 8, 9, 10, 11),
    "flex_full": tuple(range(12)),
}


def odds(k, n):
    if not np.isfinite(k).all() or np.any(k < 0) or np.any(k > n):
        raise ValueError("Invalid event count")
    return np.log((k + 0.5) / (n - k + 0.5))


def deviance(y, n, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return 2 * (xlogy(y, y / (n * p)) + xlogy(n - y, (n - y) / (n * (1 - p))))


def design(dst, src, source_events, source_n, ids, pgs, residual):
    """No destination carrier outcomes enter this matrix."""
    cancer = ((ids >= 7) & (ids <= 27)).astype(float)
    effect = odds(source_events, source_n) - src
    return np.column_stack(
        [
            dst,
            src,
            cancer,
            np.isin(ids, [2, 3, 5]),
            np.isin(ids, [7, 28]),
            effect,
            -pgs,
            -residual,
            dst**2,
            src**2,
            effect**2,
            effect * cancer,
        ]
    )


def fit_predict(features, offset, y, n, train, penalty):
    """Batch Newton fits, including an intercept and frozen control offsets."""
    if not train.any() or train.all():
        raise ValueError("Empty training or testing set")
    if not 0 < y[train].sum() < n * train.sum():
        raise ValueError("Intercept is unidentifiable")
    b = len(penalty)
    x = np.broadcast_to(features, (b, *features.shape[-2:]))
    if x.shape[2]:
        scale = x[:, train].std(axis=1, keepdims=True)
        x = (x - x[:, train].mean(axis=1, keepdims=True)) / np.where(
            scale < 1e-10, 1.0, scale
        )
    x = np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)
    a = x[:, train]
    d = x.shape[-1]
    w = np.zeros((b, d))
    reg = penalty[:, None] * np.r_[0.0, np.ones(d - 1)]
    for _ in range(75):
        p = expit((a @ w[:, :, None])[:, :, 0] + offset[train])
        grad = (a.transpose(0, 2, 1) @ (n * p - y[train])[:, :, None])[
            :, :, 0
        ] + reg * w
        if np.max(np.abs(grad)) < 1e-7:
            break
        h = a.transpose(0, 2, 1) @ (a * (n * p * (1 - p))[:, :, None]) + reg[
            :, :, None
        ] * np.eye(d)
        step = np.linalg.solve(h, grad[:, :, None])[:, :, 0]
        # Bound each update on the log odds scale when many outcomes are rare.
        size = np.max(np.abs(a @ step[:, :, None]), axis=(1, 2))
        w -= step / np.maximum(1.0, size / 2.0)[:, None]
    else:
        raise ArithmeticError("Logistic fit did not converge")
    return expit((x[:, ~train] @ w[:, :, None])[:, :, 0] + offset[~train])


def nested(x, offset, y, n, family):
    if len(np.unique(family)) < 4:
        raise ValueError("Need at least four organ groups")
    p = {"control": expit(offset), "direct": expit(offset + x[:, 5])}
    chosen = {}
    for name, cols in FIELDS.items():
        a = x[:, cols]
        p[name] = np.empty(len(y))
        chosen[name] = {}
        for group in np.unique(family):
            train = family != group
            losses = np.zeros(len(PENALTIES))
            if cols:
                for inner in np.unique(family[train]):
                    tr = family[train] != inner
                    guesses = fit_predict(
                        a[train], offset[train], y[train], n, tr, PENALTIES
                    )
                    losses += deviance(y[train][~tr], n, guesses).sum(axis=1)
            penalty = PENALTIES[np.argmin(losses)]
            chosen[name][str(group)] = float(penalty)
            p[name][~train] = fit_predict(a, offset, y, n, train, np.array([penalty]))[
                0
            ]
    return p, chosen


def scramble(x, offset, y, n, family, penalties, method, rng, draws):
    """Reassign endpoint links together inside each of the two fixed strata."""
    batch = np.broadcast_to(x, (draws, len(y), x.shape[1])).copy()
    cols = [5] if method == "source" else [6, 7]
    for c in (0, 1):
        idx = np.flatnonzero(x[:, 2] == c)
        ids = rng.permuted(np.broadcast_to(idx, (draws, len(idx))), axis=1)
        for j in cols:
            batch[:, idx, j] = x[ids, j]
    pred = np.empty((draws, len(y)))
    a = batch[:, :, FIELDS[method]]
    for group in np.unique(family):
        tr = family != group
        pred[:, ~tr] = fit_predict(
            a, offset, y, n, tr, np.full(draws, penalties[method][str(group)])
        )
    return deviance(y, n, pred).sum(axis=1)


def borrow(o_src, y, n, o_dst, active=0.1, sd=1.5):
    """Transport uncertainty in shared aggregate log odds shifts to a new baseline."""
    from scipy.special import logsumexp

    if not 0 <= active <= 1 or sd <= 0 or not np.isfinite(sd):
        raise ValueError("Invalid prior")
    odds_shift = np.linspace(-12, 12, 2401)
    w = np.exp(-0.5 * (odds_shift / sd) ** 2)
    w *= active / w.sum()
    w[len(w) // 2] += 1 - active
    logprior = np.full_like(w, -np.inf)
    np.log(w, where=w > 0, out=logprior)
    eta = o_src[:, None] + odds_shift
    logpost = logprior + y[:, None] * eta - n * np.logaddexp(0, eta)
    post = np.exp(logpost - logsumexp(logpost, axis=1, keepdims=True))
    return (expit(o_dst[:, None] + odds_shift) * post).sum(axis=1)


def gene_holdout(x, y, penalty=1.0):
    """Predict each gene from all others. Leading axis can index permutations."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (
        x.ndim < 2
        or y.ndim != 1
        or len(y) < 3
        or x.shape[-2] != len(y)
        or not penalty > 0
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected aligned, finite data and a positive penalty")
    preds = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        train = x[..., keep, :]
        center = train.mean(axis=-2)
        scale = train.std(axis=-2)
        scale = np.where(scale > 1e-12, scale, 1.0)
        z = (train - center[..., None, :]) / scale[..., None, :]
        target = y[keep]
        zt = z.swapaxes(-1, -2)
        w = np.linalg.solve(
            zt @ z + penalty * np.eye(x.shape[-1]),
            (zt @ (target - target.mean()))[..., None],
        )[..., 0]
        preds.append(
            target.mean() + (((x[..., i, :] - center) / scale) * w).sum(axis=-1)
        )
    return np.stack(preds, axis=-1)
