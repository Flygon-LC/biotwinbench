"""Transport empirical length distributions forward using a shared cutoff velocity."""

from itertools import combinations

import numpy as np

SPEEDS = np.arange(0.0, 121.0, 2.0)
PENALTIES = np.array([0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0])


def mass(x, threshold):
    """Fraction strictly below the specified length, for sorted observations."""
    return np.searchsorted(x, np.round(threshold, 8), side="left") / len(x)


def fractions(data, c):
    return np.array([[mass(x, c) for x in group] for group in data])


def cut(data, c, h, speed):
    return np.array([mass(x, c + h * speed) for x in data])


def inputs(group, c, h):
    def features(x):
        p = mass(x, c + np.array([0, 250, 500, 1000, 2000]))
        return [h, p[0], np.log(len(x)), x.mean(), x.std(), *np.diff(p)]

    return np.array([features(x) for x in group])


def design(x, training, kind):
    if kind == "basic":
        x = x[:, :5]
    center = x[training].mean(axis=0)
    scale = x[training].std(axis=0)
    z = (x - center) / np.where(scale > 1e-9, scale, 1.0)
    if kind == "quadratic":
        i, j = np.triu_indices(z.shape[1])
        z = np.c_[z, z[:, i] * z[:, j]]
    return np.c_[np.ones(len(z)), z] * (x[:, 0:1] / 10.0)


def path(x, start, y, train, test, kind):
    a = design(x, train, kind)
    b = a[train]
    reg = np.eye(b.shape[1])
    reg[0, 0] = 0
    gram = b.T @ b / len(b)
    rhs = b.T @ y[train] / len(b)
    # Tiny diagonal stabilization also covers the exactly collinear polynomial terms.
    coefs = np.linalg.solve(
        gram + (PENALTIES[:, None, None] + 1e-10) * reg, rhs[None, :, None]
    )
    return np.clip(start[test, None] + a[test] @ coefs[:, :, 0].T, 0, 1)


def ridge(x, start, y, groups, nfit, kind):
    """All regressions train only on forward pairs. Inner and outer folds group both ends."""
    ix = np.arange(len(x))
    out = np.empty(len(x) - nfit)
    chosen = []
    for k in np.unique(groups):
        keep = (ix < nfit) & (groups != k)
        target = (ix >= nfit) & (groups == k)
        errors = np.zeros(len(PENALTIES))
        for j in np.unique(groups[keep]):
            val = keep & (groups == j)
            p = path(x, start, y, keep & ~val, val, kind)
            errors += np.square(p - start[val, None] - y[val, None]).sum(0)
        choice = np.argmin(errors)
        chosen.append(float(PENALTIES[choice]))
        out[target[nfit:]] = path(x, start, y, keep, target, kind)[:, choice]
    return out, chosen


def forecast(data, times, future, groups, c=1000.0):
    """Pass only earlier stages and the requested future times."""
    if (
        len(times) != len(data)
        or len(times) < 3
        or len(future) == 0
        or np.any(np.diff(np.r_[times, future]) <= 0)
        or not np.isfinite(np.r_[times, future, c]).all()
        or c <= 0
        or len(np.unique(groups)) < 3
    ):
        raise ValueError("Need ordered stages and chromosome groups")
    for group in data:
        if len(group) != len(groups):
            raise ValueError("Misaligned ends")
        for x in group:
            if (
                len(x) == 0
                or not np.isfinite(x).all()
                or x[0] <= 0
                or np.any(x[1:] < x[:-1])
            ):
                raise ValueError("Need sorted positive lengths")
    pairs = list(combinations(range(len(data)), 2))
    h = np.asarray(future) - times[-1]
    p = fractions(data, c)
    mean = np.array([[x.mean() for x in g] for g in data])
    n = len(groups)
    slopes = (times - times.mean()) / np.sum((times - times.mean()) ** 2)
    weights = np.array([groups != k for k in groups], float)
    weights /= weights.sum(1, keepdims=True)
    mean_loss = -weights @ (slopes @ mean)
    trend = slopes @ p
    agg = weights @ trend
    distance = np.mean(
        [
            (cut(data[i], c, times[j] - times[i], SPEEDS) - p[j, :, None]) ** 2
            for i, j in pairs
        ],
        axis=0,
    )
    speeds = SPEEDS[np.argmin(weights @ distance, axis=1)]
    start = np.broadcast_to(p[-1], (len(h), n)).copy()
    out = {
        "repeat": start,
        "own": np.clip(start + h[:, None] * trend, 0, 1),
        "pooled": np.clip(start + h[:, None] * agg, 0, 1),
    }
    for key, velocity in [("transport", speeds), ("mean_shift", mean_loss)]:
        out[key] = np.array(
            [mass(x, c + h * v) for x, v in zip(data[-1], velocity, strict=True)]
        ).T
    x = np.vstack(
        [inputs(data[i], c, times[j] - times[i]) for i, j in pairs]
        + [inputs(data[-1], c, gap) for gap in h]
    )
    anchor = np.vstack([p[i] for i, j in pairs] + [start]).ravel()
    y = np.concatenate([p[j] - p[i] for i, j in pairs] + [np.zeros(start.size)])
    block = np.tile(groups, len(x) // n)
    tuning = {}
    for kind in ("basic", "bands", "quadratic"):
        pred, tuning[kind] = ridge(x, anchor, y, block, n * len(pairs), kind)
        out[kind] = pred.reshape(start.shape)
    return out, {
        "speed": speeds.tolist(),
        "mean_loss": mean_loss.tolist(),
        "penalties": tuning,
    }


def mean_speed(data, times, groups):
    x = times - times.mean()
    center = np.array([[r.mean() for r in row] for row in data])
    keep = groups[:, None] != groups
    return -(keep @ (x @ center / (x @ x))) / keep.sum(1)


def memory(data, times, when, groups, c=1000.0):
    """Roll the previous forecast error forward and compare with matched refits."""
    out, _ = forecast(data, times, [when], groups, c)
    pred = {k: v[0] for k, v in out.items()}
    p = fractions(data, c)
    n = len(groups)
    total = len(times)
    x = []
    y = []
    start = []
    for i, j, k in [*combinations(range(total), 3), (total - 2, total - 1, total)]:
        gap = times[j] - times[i]
        h = (when if k == total else times[k]) - times[j]
        if i == 0:
            speed = mean_speed([data[0], data[j]], times[[0, j]], groups)
        else:
            speed = mean_speed(data[: i + 1], times[: i + 1], groups)
        old = np.array(
            [mass(r, c + gap * v) for r, v in zip(data[i], speed, strict=True)]
        )
        # First interval lacks an earlier trend. The fit excludes the predicted chromosome.
        error = p[j] - old
        x.append(np.c_[inputs(data[j], c, h), np.full(n, gap), error * 10 / gap])
        start.append(p[j])
        y.append(p[k] - p[j] if k < total else np.zeros(n))
        if k == total:
            pred["memory"] = np.clip(pred["mean_shift"] + 0.5 * h / gap * error, 0, 1)
            pred["recent"] = np.clip(p[j] + h / gap * (p[j] - p[i]), 0, 1)
    for name, end in [("matched", -1), ("learned", None)]:
        pred[name], _ = ridge(
            np.vstack(x)[:, :end],
            np.concatenate(start),
            np.concatenate(y),
            np.tile(groups, len(x)),
            (len(x) - 1) * n,
            "bands",
        )
    return pred


def donor_path(x, y, unit, train, test):
    """Fit the entire path with each training donor counting equally."""
    _, idx, count = np.unique(unit[train], return_inverse=True, return_counts=True)
    weights = 1 / (len(count) * count[idx])
    center = weights @ x[train]
    mu = weights @ y[train]
    z = x[train] - center
    gram = z.T @ (weights[:, None] * z)
    rhs = z.T @ (weights * (y[train] - mu))
    w = np.linalg.solve(
        gram + (PENALTIES[1:, None, None]) * np.eye(len(center)), rhs[None, :, None]
    )
    return np.clip(mu + (x[test] - center) @ w[:, :, 0].T, 0.0, 1.0)


def predict_donors(z, identity, unit, y):
    out = {}
    for key, x in [
        ("length", z),
        ("end", identity),
        ("joint", np.c_[z, identity]),
        ("intercept", np.zeros((len(z), 1))),
    ]:
        p = np.zeros(len(y))
        for k in np.unique(unit):
            keep = unit != k
            loss = np.zeros(len(PENALTIES) - 1)
            for j in np.unique(unit[keep]):
                pred = donor_path(x, y, unit, keep & (unit != j), unit == j)
                loss += ((y[unit == j, None] - pred) ** 2).mean(0)
            p[~keep] = donor_path(x, y, unit, keep, ~keep)[:, np.argmin(loss)]
        out[key] = p
    return out
