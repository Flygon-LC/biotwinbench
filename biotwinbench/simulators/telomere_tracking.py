"""Transfer of relative telomere signal, with independent local comparators."""

import numpy as np

from .telomere_infancy import Infant, slope
from .tissue_telomeres import conditional_weight

PENALTIES = 10.0 ** np.arange(-3, 3)


def curve(start, one, rate):
    """External piecewise age profile. Rate is the signed post-one slope in bp/year."""
    return np.log((one + rate / 1000) / (start + 0.25 * (one - start)))


def fixed_forecast(history, training, shift):
    """Center using the baseline panel only, including people missing the next visit."""
    return Infant(0.0, shift, slope(training)).predict(history)


def ridge(x, y, test, penalties, quadratic=False):
    """Vectorized over independent folds. Missing inputs get the training mean."""
    x, y, test = (np.asarray(a, float) for a in (x, y, test))
    if (
        x.shape[:-1] != y.shape
        or test.shape[-1] != x.shape[-1]
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid regression data")
    present = np.isfinite(x)
    mu = np.where(present, x, 0.0).sum(-2, keepdims=True) / np.maximum(
        present.sum(-2, keepdims=True), 1
    )
    a = np.where(present, x - mu, 0.0)
    b = np.where(np.isfinite(test), test - mu, 0.0)
    sd = np.sqrt(np.mean(a * a, axis=-2, keepdims=True))

    def features(u):
        z = u / np.where(sd > 1e-10, sd, np.inf)
        if not quadratic:
            return z
        j, k = np.triu_indices(z.shape[-1])
        return np.concatenate((z, z[..., j] * z[..., k]), axis=-1)

    a, b = features(a), features(b)
    b -= a.mean(-2, keepdims=True)
    a -= a.mean(-2, keepdims=True)
    center = y.mean(-1, keepdims=True)
    u, s, v = np.linalg.svd(a, full_matrices=False)
    w = (np.swapaxes(u, -1, -2) @ (y - center)[..., None]) * s[..., None]
    divisor = s[..., None] ** 2 + np.asarray(penalties) * a.shape[-2]
    beta = np.divide(w, divisor, out=np.zeros_like(divisor), where=divisor > 1e-18)
    return center[..., None] + (b @ np.swapaxes(v, -1, -2)) @ beta


def tune(x, y, hold, quadratic):
    """All inner imputations, scaling and tuning exclude the outer person."""
    n = len(y)
    if n < 5:
        raise ValueError("Too few people")
    train = np.delete(np.arange(n), hold)
    rows = np.tile(train, (n - 1, 1))[~np.eye(n - 1, dtype=bool)].reshape(n - 1, n - 2)
    pred = ridge(x[rows], y[rows], x[train, None, :], PENALTIES, quadratic)
    loss = ((pred[:, 0, :] - y[train, None]) ** 2).mean(0)
    return PENALTIES[np.argmin(loss)]


def refit(x, y, hold, quadratic):
    penalty = tune(x, y, hold, quadratic)
    train = np.arange(len(y)) != hold
    return ridge(x[train], y[train], x[[hold]], [penalty], quadratic)[0, 0]


def shared(residuals, rho):
    """Map a vector of standardized source measurements to a target deviation."""
    count = np.isfinite(residuals).sum(-1)
    w = np.array(
        [0.0, *[conditional_weight(rho, i) for i in range(1, residuals.shape[-1] + 1)]]
    )
    return np.nansum(residuals, -1) * w[count]


def tissue_fit(z, x, y, hold, rho):
    """The measured target of the held person is never used. Keep missing sites absent."""
    avail = np.isfinite(x)
    base = np.column_stack((z, avail.astype(float)))
    full = np.column_stack((base, x))
    train = np.arange(len(y)) != hold
    mu = ridge(base[train], y[train], base, [0.1])[:, 0]
    err = y[train] - mu[train]
    scale = np.sqrt(np.mean(err**2))
    r = np.full_like(x, np.nan, dtype=float)
    for i, col in enumerate(x.T):
        use = train & avail[:, i]
        if use.sum() < 3:
            raise ValueError("Too few source measurements")
        expected = ridge(z[use], col[use], z, [0.1])[:, 0]
        sd = np.sqrt(np.mean((col[use] - expected[use]) ** 2))
        if sd < 1e-10:
            raise ValueError("Constant tissue readings")
        r[:, i] = (col - expected) / sd
    signal = shared(r, rho)
    avg = np.nansum(r, 1) / np.maximum(avail.sum(1), 1)
    beta = np.linalg.lstsq(np.c_[np.ones(train.sum()), avg[train]], err, rcond=None)[0]
    out = {
        "mean": y[train].mean(),
        "base": mu[hold],
        "factor": mu[hold] + scale * signal[hold],
        "average_fit": mu[hold] + beta[0] + avg[hold] * beta[1],
    }
    for i in range(x.shape[1]):
        out["omit_" + str(i)] = mu[hold] + scale * shared(np.delete(r[hold], i), rho)
    for kind, values in [("local", base), ("joint", full)]:
        for quad in (False, True):
            out[kind + ("2" if quad else "")] = refit(values, y, hold, quad)
    # Alternative assignments use this same training-only calibration.
    return out, mu[hold] + scale * signal


def precision_factor(weights, train, hold):
    """Convert a residual in training RMS units to prediction error units.

    The smoother includes the intercept. For homoscedastic independent noise,
    training residual sum of squares has noise component sigma² ||I-H||²_F.
    Held-out prediction error has noise variance sigma² (1 + h'h).
    """
    if train[hold] or weights.shape != (len(train), int(train.sum())):
        raise ValueError("Smoother must exclude the held person")
    m = weights.shape[1]
    if m < 2 or not np.isfinite(weights).all():
        raise ValueError("Invalid smoother")
    df = np.sum((np.eye(m) - weights[train]) ** 2)
    return np.sqrt(df / (m * (1 + weights[hold] @ weights[hold])))


def predict_guarded(z, x, y, hold, rho, *, tuned=False):
    """Return base, shared, uncertainty-adjusted and bounded held predictions."""
    observed = np.isfinite(x)
    base = np.c_[z, observed]
    tr = np.arange(len(y)) != hold
    penalty = tune(base, y, hold, False) if tuned else 0.1
    mean = ridge(base[tr], y[tr], base, [penalty])[:, 0]
    scale = np.sqrt(np.mean((mean[tr] - y[tr]) ** 2))
    source = np.full((3, x.shape[1]), np.nan)
    for k in np.flatnonzero(observed[hold]):
        use = tr & observed[:, k]
        count = int(use.sum())
        if count < 3:
            raise ValueError("Need three training observations")
        # Fit one basis response per row to recover the ridge smoother.
        weights = ridge(
            np.broadcast_to(z[use], (count, count, z.shape[1])), np.eye(count), z, [0.1]
        )[:, :, 0].T
        e = x[:, k] - weights @ x[use, k]
        denom = np.sqrt(np.mean(e[use] ** 2))
        if denom < 1e-10:
            raise ValueError("Constant source")
        raw = e[hold] / denom
        corrected = raw * precision_factor(weights, use, hold)
        source[:, k] = [raw, corrected, np.clip(corrected, -2, 2)]
    return np.r_[mean[hold], mean[hold] + scale * shared(source, rho)]
