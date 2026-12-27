"""Test a fixed cross-marker slope with independently refit nuisance terms."""

from typing import NamedTuple

import numpy as np

PENALTIES = np.array([0.001, 0.01, 0.1, 1.0, 10.0])
MARKERS = ("length", "pheno", "grim")
BLOCKS = {"length": [0], "clocks": [1, 2]}


class Panel(NamedTuple):
    group: np.ndarray
    base: np.ndarray
    start: np.ndarray
    future: np.ndarray
    extra: np.ndarray

    def design(self, block):
        own = BLOCKS[block]
        remote = BLOCKS["clocks" if block == "length" else "length"]
        return (
            np.column_stack((self.base, self.start[:, own])),
            self.start[:, remote],
            self.future[:, own],
        )


def split(group, count, seed):
    unique, inverse = np.unique(group, return_inverse=True)
    if len(unique) < count:
        raise ValueError("too few independent groups")
    return np.random.default_rng(seed).permutation(len(unique))[inverse] % count


def scaled(x, train):
    """Impute and standardize from train only. Degenerate features stay zero."""
    if not np.isfinite(x).all():
        current = x[train]
        medians = [np.nanmedian(v) if np.isfinite(v).any() else 0.0 for v in current.T]
        x = np.where(np.isfinite(x), x, medians)
    center = x[train].mean(0)
    sd = x[train].std(0)
    return np.divide(
        x - center, sd, out=np.zeros_like(x, dtype=float), where=sd > 1e-10
    )


def features(x, train, square):
    z = scaled(x, train)
    if not square:
        return z
    i, j = np.triu_indices(z.shape[1])
    return np.column_stack((z, scaled(z[:, i] * z[:, j], train)))


def solve(z, y, train, penalties):
    """Parallel ridge solutions, one penalty per outcome and candidate."""
    x = z[train]
    a = x.T @ x / len(x)
    b = x.T @ y[train] / len(x)
    return np.linalg.solve(
        a + np.asarray(penalties)[:, None, None] * np.eye(len(a)),
        np.broadcast_to(b, (len(penalties), *b.shape)),
    )


def percentiles(x, train):
    out = np.empty_like(x, dtype=float)
    for j, col in enumerate(x.T):
        ref = np.sort(col[train])
        out[:, j] = (
            np.searchsorted(ref, col, side="left")
            + np.searchsorted(ref, col, side="right")
        ) / (2 * len(ref))
    return out


def transform(x, y, train, rank):
    if rank is None:
        return x, y
    u = x.copy()
    u[:, rank] = percentiles(x[:, rank], train)
    return u, percentiles(y, train)


def tune(x, y, group, seed, square=False, rank=None):
    folds = split(group, 4, seed)
    sse = np.zeros((len(PENALTIES), y.shape[1]))
    for f in range(4):
        train = folds != f
        m, t = transform(x, y, train, rank)
        z = features(m, train, square)
        y0 = t - t[train].mean(0)
        sse += ((z[~train] @ solve(z, y0, train, PENALTIES) - y0[~train]) ** 2).sum(
            axis=1
        )
    return PENALTIES[sse.argmin(0)]


def fit(z, y, train, penalties):
    coefficients = solve(z, y, train, penalties)
    return np.stack([c[:, j] for j, c in enumerate(coefficients)], axis=1)


def import_link(source, block, ranked=False):
    base, other, y = source.design(block)
    x = np.column_stack((base, other))
    all_rows = np.ones(len(y), bool)
    rank = slice(source.base.shape[1], None) if ranked else None
    lam = tune(x, y, source.group, 7101, rank=rank)
    x, y = transform(x, y, all_rows, rank)
    z = scaled(x, all_rows)
    return fit(z, scaled(y, all_rows), all_rows, lam)[-other.shape[1] :]


def nearest(z, group):
    distance = ((z[:, None] - z[None, :]) ** 2).sum(2)
    distance[group[:, None] == group[None, :]] = np.inf
    if not np.isfinite(distance.min(1)).all():
        raise ValueError("matching requires two families")
    return distance.argmin(1)


def fold_predictions(data, block, link, train, seed, ranked=False):
    x, other, raw = data.design(block)
    y = percentiles(raw, train) if ranked else raw
    if ranked:
        remote = percentiles(other, train)
    else:
        remote = other
    held = ~train
    if np.intersect1d(data.group[train], data.group[held]).size:
        raise ValueError("family overlap")
    center = y[train].mean(0)
    delta = y - center
    pred = {}
    for name, matrix in (
        ("reduced", x),
        ("quadratic", x),
        ("expanded", np.column_stack((x, data.extra))),
        ("local", np.column_stack((x, other))),
    ):
        quad = name == "quadratic"
        rank = (
            slice(
                data.base.shape[1], matrix.shape[1] if name == "local" else x.shape[1]
            )
            if ranked
            else None
        )
        lam = tune(matrix[train], raw[train], data.group[train], seed, quad, rank)
        transformed, _ = transform(matrix, raw, train, rank)
        u = features(transformed, train, quad)
        pred[name] = center + u[held] @ fit(u, delta, train, lam)
        if name == "reduced":
            z = u
            fixed = (scaled(remote, train) @ link) * y[train].std(0)
            refit = center + z[held] @ fit(z, delta - fixed, train, lam)
            pred["linked"] = refit + fixed[held]
            pred["matched"] = refit + fixed[held][nearest(z[held], data.group[held])]
    return pred


def predict(source, data, block, ranked=False):
    link = import_link(source, block, ranked)
    y = data.future[:, BLOCKS[block]]
    predictions = {}
    for rep in range(5):
        fold = split(data.group, 5, 9200 + rep)
        for i in range(5):
            train = fold != i
            target = percentiles(y, train) if ranked else y
            start = data.start[:, BLOCKS[block]]
            if ranked:
                start = percentiles(start, train)
            predictions.setdefault("last", np.zeros_like(y))[~train] += (
                start[~train] - target[~train]
            ) / 5
            for key, p in fold_predictions(
                data, block, link, train, 4400 + 10 * rep + i, ranked
            ).items():
                predictions.setdefault(key, np.zeros_like(y))[~train] += (
                    p - target[~train]
                ) / 5
    return link, predictions


def curve(errors):
    """Percentage MSE reduction equals a * weight - b * weight**2."""
    r = errors["reduced"]
    d = errors["linked"] - r
    baseline = (r * r).mean(0)
    return (
        np.array(
            [
                (-2 * (d * r).mean(0) / baseline).mean(),
                ((d * d).mean(0) / baseline).mean(),
            ]
        )
        * 100
    )


def ceiling(left, right):
    """Exact upper bound across the two empirical curves on [0,1]."""
    a, b = left
    c, d = right
    points = [0.0, 1.0]
    if b > 0:
        points.append(a / (2 * b))
    if d > 0:
        points.append(c / (2 * d))
    if b != d:
        points.append((a - c) / (b - d))
    values = [
        (min(a * w - b * w * w, c * w - d * w * w), -w) for w in points if 0 <= w <= 1
    ]
    gain, neg = max(values)
    return {"weight": -neg, "gain": gain}
