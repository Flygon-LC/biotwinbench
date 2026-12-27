"""Test a length and activity link with whole histories withheld together."""

import numpy as np


def design(inputs):
    """Two early length readings followed by two early activity readings."""
    z = np.asarray(inputs, float)
    if z.ndim != 2 or z.shape[1] != 4 or not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError("Need two positive readings of each assay")
    a, b, c, d = np.log(z).T
    return np.column_stack([(a + b) / 2, b - a, (c + d) / 2, d - c])


def predict(x, y, weights=None, penalty=0.25):
    """For each row and resample, exclude that row's entire bootstrap weight."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(y)
    w = np.ones((1, n)) if weights is None else np.asarray(weights, float)
    if (
        x.ndim != 2
        or len(x) != n
        or y.ndim != 1
        or w.ndim != 2
        or w.shape[1] != n
        or not all(np.isfinite(a).all() for a in (x, y, w))
        or (w < 0).any()
        or np.any(np.count_nonzero(w, axis=1) < 4)
        or not np.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("Invalid training panel")
    # b = resample, i = held out, j = training subject
    a = w[:, None, :] * (1 - np.eye(n))
    a /= a.sum(axis=-1, keepdims=True)
    my = a @ y
    if not x.shape[1]:
        return my
    center = a @ x
    xc = x - center[:, :, None, :]
    sd = np.sqrt(np.sum(a[..., None] * xc**2, axis=2))
    sd = np.where(sd < 1e-12, 1, sd)
    z = xc / sd[:, :, None, :]
    t = (a[..., None] * z).swapaxes(-1, -2)
    gram = t @ z + penalty * np.eye(x.shape[1])
    rhs = t @ (y - my[:, :, None])[..., None]
    beta = np.linalg.solve(gram, rhs) if penalty else np.linalg.pinv(gram) @ rhs
    return my + np.sum((x - center) / sd * beta[..., 0], axis=-1)


def compare(x, y, weights=None, penalty=0.25):
    base = predict(x[:, :2], y, weights, penalty)
    linked = predict(x[:, :3], y, weights, penalty)
    w = np.ones_like(y) if weights is None else weights
    loss = lambda p: np.sum(w * (p - y) ** 2, axis=1)
    if np.any(loss(base) <= 0):
        raise ValueError("Zero reference error")
    return 100 * (1 - loss(linked) / loss(base))


def ranks(x):
    a = np.asarray(x, float)
    delta = a[None, :, :] - a[:, None, :]
    return np.mean((delta < 0) + 0.5 * (delta == 0), axis=0)


def standard(x):
    s = x.std(axis=0)
    if (s < 1e-12).any():
        raise ValueError("Constant input")
    return (x - x.mean(axis=0)) / s


def transfer(source, destination):
    """Use two starting ranks. Destination outcomes are never supplied here."""
    s, d = np.asarray(source, float), np.asarray(destination, float)
    if (
        s.ndim != 2
        or s.shape[1] != 3
        or d.ndim != 2
        or d.shape[1] != 2
        or not np.isfinite(s).all()
        or not np.isfinite(d).all()
    ):
        raise ValueError("Expected three source fields and two destination fields")
    a, b = standard(ranks(s[:, :2])), standard(ranks(d))
    y = (s[:, 2] - s[:, 0].mean()) / s[:, 0].std()

    def solve(p):
        x = a[:, :p]
        beta = np.linalg.solve(
            x.T @ x + len(x) * 0.25 * np.eye(p), x.T @ (y - y.mean())
        )
        return d[:, 0].mean() + d[:, 0].std() * (y.mean() + b[:, :p] @ beta)

    return np.column_stack([d[:, 0], solve(1), solve(2)])
