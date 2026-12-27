"""Day-seven CT volume change. Research measurements only, no clinical use."""

import itertools

import numpy as np

from .telomere_followup import PENALTIES, ChangeModel


def deficit(remaining, standard_ratio, original_scale=False):
    """Recovery basis relative to projected remnant, or to total starting volume."""
    r = np.asarray(remaining, dtype=float)
    s = np.asarray(standard_ratio, dtype=float)
    if (
        r.ndim != 1
        or s.shape != r.shape
        or not (np.isfinite(r) & np.isfinite(s) & (r > 0) & (r < 1) & (s > 0)).all()
    ):
        raise ValueError("Invalid volume ratios")
    values = 1 / np.column_stack((r, s)) - 1
    return values * r[:, None] if original_scale else values


def path(x, y, train, validation, quadratic):
    """Return all seven penalties using only within-fold preprocessing."""
    a = x[train]
    b = x[validation]
    if np.isnan(x).any():
        medians = np.nanmedian(a, axis=0)
        a = np.where(np.isnan(a), medians, a)
        b = np.where(np.isnan(b), medians, b)
    return ChangeModel.path(a, y[train], quadratic).predict(b)[:, 1:]


def inner_loss(x, y, indices, quadratic):
    """Compute inner leave-one-out losses for a single training group."""
    errors = np.zeros(len(PENALTIES) - 1)
    for j in indices:
        pred = path(x, y, indices[indices != j], [j], quadratic)[0]
        errors += (pred - y[j]) ** 2
    return errors


def crossfit(x, y, quadratic, right, opposite=False, inner_scale=False):
    """Cross-fit by person. Reuse each inner fit for its two test orders."""
    n = len(y)
    ids = np.arange(n)
    preds = np.empty(n)
    scale = np.empty(n)
    selections = []
    if opposite:
        folds = []
        for side in (True, False):
            train = ids[right != side]
            scores = inner_loss(x, y, train, quadratic)
            folds.append((train, ids[right == side], scores))
    else:
        errors = np.zeros((n, len(PENALTIES) - 1))
        for i, j in itertools.combinations(ids, 2):
            vals = path(x, y, (ids != i) & (ids != j), [i, j], quadratic)
            errors[i] += (vals[1] - y[j]) ** 2
            errors[j] += (vals[0] - y[i]) ** 2
        folds = [(ids[ids != i], [i], errors[i]) for i in ids]
    for train, test, scores in folds:
        k = scores.argmin()
        preds[test] = path(x, y, train, test, quadratic)[:, k]
        scale[test] = (
            np.sqrt(scores[k] / len(train))
            if inner_scale
            else np.std(y[train] - path(x, y, train, train, quadratic)[:, k])
        )
        selections.append((train, test, k))
    return preds, scale, selections


def predict(x, y, quadratic, right, opposite=False, exchange=False):
    preds, _, folds = crossfit(x, y, quadratic, right, opposite)
    n = len(y)
    substitute = np.empty(n) if exchange else None
    if exchange:
        for train, test, k in folds:
            if opposite:
                raise ValueError("No within-side training peers")
            i = test[0]
            peers = train[right[train] == right[i]]
            if not len(peers):
                raise ValueError("No within-side training peers")
            variants = np.tile(x[i], (len(peers), 1))
            variants[:, -2:] = x[peers, -2:]
            trial = np.vstack([x, variants])
            q = path(trial, y, train, np.arange(n, len(trial)), quadratic)[:, k]
            substitute[i] = np.mean((q - y[i]) ** 2)
    return preds, substitute


def residual_bounds(coef, means, sds, n):
    """Tight marginal moment bounds. Correlations between scans are unknown."""
    w, m, s = (np.asarray(a, float) for a in (coef, means, sds))
    if (
        w.ndim != 1
        or w.size == 0
        or w.shape != m.shape
        or m.shape != s.shape
        or n < 2
        or not (np.isfinite(w) & np.isfinite(m) & np.isfinite(s) & (s >= 0)).all()
    ):
        raise ValueError("Invalid moments")
    bias = w @ m
    lengths = abs(w) * s
    sd_hi = lengths.sum()
    sd_lo = max(0, 2 * lengths.max() - sd_hi)
    return {
        "bias": bias,
        "sd": [sd_lo, sd_hi],
        "rmse": np.hypot(
            bias, np.sqrt((n - 1) / n) * np.array([sd_lo, sd_hi])
        ).tolist(),
    }


def forecast_rules(r, relative_growth, right):
    """Return coefficients on total and remnant volumes for expansion in cc."""
    r = np.asarray(r, float)
    q = deficit(r, r)[:, 0]
    growth = np.asarray(relative_growth, float)
    result = {"unchanged": [0.0, 0.0], "procedure": [0.0, growth[right].mean()]}
    for name, sel in [("common", np.ones(len(q), bool)), ("right", right)]:
        a = (q[sel] @ growth[sel]) / (q[sel] @ q[sel])
        result[name] = [a, -a]
    result["line"] = np.linalg.lstsq(
        np.column_stack([np.ones(len(q)), r]), r * growth, rcond=None
    )[0].tolist()
    return result


def conditional_link(x, y, total, right, weight, quadratic, opposite=False):
    """Use an external partial association on locally calibrated residuals."""
    base, sy, _ = crossfit(x, y, quadratic, right, opposite)
    center, sx, _ = crossfit(x, total, quadratic, right, opposite)
    if (sx <= 0).any() or not abs(weight) <= 1:
        raise ValueError("Invalid residual link")
    slope = weight * sy / sx
    linked = base + slope * (total - center)
    exchange = None
    if not opposite:
        errors = (
            base[:, None]
            + slope[:, None] * (total[None, :] - center[:, None])
            - y[:, None]
        ) ** 2
        mask = (right[:, None] == right[None, :]) & ~np.eye(len(y), dtype=bool)
        if not mask.any(axis=1).all():
            raise ValueError("No same-procedure substitute")
        exchange = np.sum(errors * mask, axis=1) / mask.sum(axis=1)
    return base, linked, exchange
