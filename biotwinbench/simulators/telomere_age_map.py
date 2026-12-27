"""Transfer an external chromosome-end length profile to population age slopes."""

import numpy as np

PENALTIES = 10.0 ** np.arange(-4, 3)


def fractional(length, outcome, chrom):
    """One global scale, excluding all ends of the chromosome being predicted."""
    chrom, outcome = np.asarray(chrom), np.asarray(outcome, float)
    length = np.asarray(length, float)
    if (
        chrom.ndim != 1
        or length.shape[-1:] != chrom.shape
        or not np.isfinite(length).all()
        or not np.isfinite(outcome).all()
        or outcome.shape != chrom.shape
        or not np.all(length > 0)
        or len(set(chrom)) < 2
    ):
        raise ValueError("Invalid end profile")
    train = (chrom[:, None] != chrom[None, :]).astype(float)
    return length * (train @ outcome) / (length @ train.T)


def fit(x, y, mask, quad):
    """Predict all rows, with calibration restricted to the mask."""
    z = x - x[mask].mean(0)
    if quad:
        i, j = np.triu_indices(x.shape[1])
        z = np.c_[z, z[:, i] * z[:, j]]
    z -= z[mask].mean(0)
    sd = z[mask].std(0)
    z /= np.where(sd > 1e-10, sd, np.inf)
    u, s, v = np.linalg.svd(z[mask], full_matrices=False)
    mu = y[mask].mean()
    slope = (s * (u.T @ (y[mask] - mu)))[:, None] / (
        s[:, None] ** 2 + mask.sum() * PENALTIES
    )
    return mu + z @ v.T @ slope


def nested(x, y, chrom, quad):
    """Leave out one chromosome, tune on all remaining chromosomes by inner holdouts."""
    labels = np.unique(chrom)
    if len(labels) < 3:
        raise ValueError("At least three groups required")
    loss = np.zeros((len(labels), len(PENALTIES)))
    masks = [chrom == k for k in labels]
    for i, a in enumerate(masks):
        for j in range(i):
            b = masks[j]
            err = (fit(x, y, ~(a | b), quad) - y[:, None]) ** 2
            loss[i] += err[b].sum(0)
            loss[j] += err[a].sum(0)
    pred = np.zeros(len(y))
    for m, l in zip(masks, loss, strict=True):
        pred[m] = fit(x, y, ~m, quad)[m, l.argmin()]
    return pred


def predict(chrom, length, anatomy, coverage, y):
    result = {
        "fractional": fractional(length, y, chrom),
        "mean": fractional(np.ones(len(length)), y, chrom),
    }
    line = np.zeros_like(y, dtype=float)
    x = np.c_[np.ones(len(length)), length]
    for k in np.unique(chrom):
        test = chrom == k
        line[test] = x[test] @ np.linalg.lstsq(x[~test], y[~test], rcond=None)[0]
    result["line"] = line
    for group, variables in [
        ("anatomy", anatomy),
        ("coverage", np.c_[anatomy, coverage]),
    ]:
        for plus, cols in [("", variables), ("_length", np.c_[variables, length])]:
            for suffix, quad in [("", False), ("2", True)]:
                result[group + suffix + plus] = nested(cols, y, chrom, quad)
    return result


def shuffles(length, anatomy, n=9999):
    rng = np.random.default_rng(6252)
    out = np.tile(length, (n, 1))
    for side in (0, 1):
        same = anatomy[:, 0] == side
        big = anatomy[:, 1] > np.median(anatomy[same, 1])
        for size in (big, ~big):
            idx = np.flatnonzero(same & size)
            out[:, idx] = rng.permuted(out[:, idx], axis=1)
    return out


def time_forecasts(history, times, future, profiles):
    """Forecast decreases from the final observed level, only from earlier summaries."""
    h = np.asarray(history, float)
    t = np.asarray(times, float)
    future = np.asarray(future, float)
    if (
        h.ndim != 2
        or t.shape != (len(h),)
        or len(t) < 2
        or not np.all(np.diff(t) > 0)
        or future.ndim != 1
        or not future.size
        or not np.all(future > t[-1])
        or not np.isfinite(h).all()
        or not np.isfinite(future).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid time series")
    dt = t - t.mean()
    rates = -(dt @ h) / (dt @ dt)
    own = (future - t[-1])[:, None] * rates[None, :]
    shared = np.broadcast_to(own.mean(axis=1, keepdims=True), own.shape)
    outputs = {"unchanged": np.zeros_like(own), "uniform": shared, "own": own}
    for name, values in profiles.items():
        x = np.asarray(values, float)
        if (
            name in outputs
            or x.shape != rates.shape
            or not np.isfinite(x).all()
            or not np.all(x > 0)
        ):
            raise ValueError("Invalid rate profile")
        outputs[name] = shared * (x / x.mean())
    return outputs
