"""Local calibration by nested leave-one-chromosome-out ridge."""

import numpy as np

PENALTIES = np.array([0.01, 0.1, 1.0, 10.0, 100.0])


def predictions(x, y, test, quadratic):
    """All penalties, possibly multiple responses. No held-out labels."""

    def scale(t):
        z = t - t[~test].mean(0)
        sd = t[~test].std(0)
        return z / np.where(sd < 1e-10, 1.0, sd)

    z = scale(x)
    if quadratic:
        i, j = np.triu_indices(z.shape[1])
        z = scale(np.column_stack([z, z[:, i] * z[:, j]]))
    center = y[~test].mean(0)
    train = z[~test]
    gram = train.T @ train / len(train)
    target = train.T @ (y[~test] - center) / len(train)
    coefs = np.linalg.solve(
        gram + PENALTIES[:, None, None] * np.eye(len(gram)),
        np.broadcast_to(target, (len(PENALTIES), *target.shape)),
    )
    return center + z[test] @ coefs


def outer(x, y, groups, test, quadratic):
    """Choose the penalty separately for each response inside this outer fold."""
    xx, yy, gg = x[~test], y[~test], groups[~test]
    losses = np.zeros((len(PENALTIES), yy.shape[1]))
    for k in np.unique(gg):
        mask = gg == k
        losses += ((predictions(xx, yy, mask, quadratic) - yy[mask]) ** 2).sum(axis=1)
    all_fits = predictions(x, y, test, quadratic)
    return all_fits[np.argmin(losses, axis=0), :, np.arange(yy.shape[1])].T


def refits(features, y, groups, deviation, adjustment, quadratic):
    ypair = np.column_stack([y, y - adjustment])
    full = np.column_stack([features, deviation])
    out = np.empty((len(y), 3))
    for k in np.unique(groups):
        test = groups == k
        out[test, :2] = outer(features, ypair, groups, test, quadratic)
        out[test, 2:] = outer(full, y[:, None], groups, test, quadratic)
    out[:, 1] += adjustment
    return out.T
