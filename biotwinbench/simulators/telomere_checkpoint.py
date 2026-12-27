"""Predict the next observed telomere measurement in paired public data.

The starting value is always included. A statistical interaction is not assumed
to be a cellular mechanism. No treatment or intervention is modeled.
"""

import numpy as np

GRID = np.array([100.0, 10.0, 1.0, 0.1, 0.01])


def standardize(x, validation):
    mean = x.mean(axis=-2, keepdims=True)
    scale = x.std(axis=-2, keepdims=True)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (x - mean) / scale, (validation - mean) / scale


def inputs(x, validation, product=False, squares=False):
    a, b = standardize(x, validation)

    def expand(z):
        stack = [z]
        if squares:
            stack.append(z[..., -2:] ** 2)
        if product:
            stack.append(np.prod(z[..., -2:], axis=-1, keepdims=True))
        return np.concatenate(stack, axis=-1)

    return standardize(expand(a), expand(b))


def grid_predictions(x, y, train, test, product=False, squares=False):
    """Batch of independent ridge problems, last indices are validation targets."""
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("missing values")
    z, v = inputs(x[train], x[test], product, squares)
    m, p = z.shape[-2:]
    mean = y[train].mean(-1)
    t = z.transpose(0, 2, 1)
    gram = (t @ z)[:, None] + m * GRID[None, :, None, None] * np.eye(p)
    cross = t @ (y[train] - mean[:, None])[:, :, None]
    beta = np.linalg.solve(gram, cross[:, None])
    return (v[:, None] @ beta)[..., 0] + mean[:, None, None]


def nested(x, y, **options):
    """Every ordered pair of distinct people defines an inner validation fold."""
    n = len(y)
    if n < 5:
        raise ValueError("at least five cases required")
    i = np.arange(n)
    train = np.broadcast_to(i, (n, n))[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    both = np.stack([np.repeat(i, n - 1), train.ravel()], axis=1)
    sel = (i != both[:, 0, None]) & (i != both[:, 1, None])
    sub = np.broadcast_to(i, sel.shape)[sel].reshape(len(both), n - 2)
    pred = grid_predictions(x, y, sub, both[:, 1:], **options)[..., 0]
    loss = ((pred - y[both[:, 1], None]) ** 2).reshape(n, n - 1, len(GRID)).mean(1)
    chosen = np.argmin(loss, axis=1)
    out = grid_predictions(x, y, train, i[:, None], **options)
    return out[i, chosen, 0]


def midrank(x):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise ValueError("missing ranks")
    return (x[:, None] > x).sum(1) + 0.5 * (x[:, None] == x).sum(1)


def transfer(x, y, test):
    """Frozen rank regression. Only baseline data define the scale in either cohort."""
    if x.shape[1] != test.shape[1] or np.std(x[:, 0]) == 0 or np.std(test[:, 0]) == 0:
        raise ValueError("baseline scale")

    def z(a):
        r = np.column_stack([midrank(col) for col in a.T])
        return standardize(r, r)[0]

    f = z(x)
    target = (y - x[:, 0].mean()) / x[:, 0].std()
    i = np.arange(len(x))
    train = np.stack([np.delete(i, j) for j in i])
    preds = grid_predictions(f, target, train, i[:, None])[..., 0]
    best = np.argmin(((preds - target[:, None]) ** 2).mean(0))
    other = z(test)
    beta = np.linalg.solve(
        f.T @ f + GRID[best] * len(x) * np.eye(x.shape[1]),
        f.T @ (target - target.mean()),
    )
    return test[:, 0].mean() + test[:, 0].std() * (other @ beta + target.mean())
