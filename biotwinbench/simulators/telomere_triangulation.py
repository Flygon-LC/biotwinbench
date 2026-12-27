"""Cross-assay observation model. Columns are age, qPCR T/S, flow kb, TRF kb."""

from itertools import product

import numpy as np
from scipy.optimize import nnls

# Khincha et al. Age with qPCR, flow, Southern, then pair R² QF, QS, FS.
REPORT = np.array(
    [[-0.29, -0.31, -0.23, 0.49, 0.54, 0.68], [-0.12, -0.37, -0.50, 0.42, 0.43, 0.73]]
)
INPUTS = {"age": [0], "aq": [0, 1], "af": [0, 2], "flow": [2], "all": [0, 1, 2]}


def us_weights(corners=False):
    vals = REPORT[None, :, :].copy()
    if corners:
        vals = vals + 0.005 * np.array(list(product((-1, 1), repeat=12))).reshape(
            -1, 2, 6
        )
    vals[:, :, 3:] = np.sqrt(vals[:, :, 3:])
    m = np.tile(np.eye(4), (len(vals), 1, 1))
    i, j = np.triu_indices(4, 1)
    m[:, i, j] = m[:, j, i] = vals.mean(axis=1)
    if np.min(np.linalg.eigvalsh(m)) <= 0:
        raise ValueError("inconsistent source moments")
    models = []
    for cols in INPUTS.values():
        b = np.zeros((len(vals), 3))
        b[:, cols] = np.linalg.solve(m[:, cols][:, :, cols], m[:, cols, 3:])[:, :, 0]
        models.append(b)
    w = np.stack(models, axis=1)
    return w if corners else w[0]


def standard(x):
    x = np.asarray(x, float)
    d = x.std(axis=-2, keepdims=True)
    if not np.isfinite(x).all() or (d <= 0).any():
        raise ValueError("nonfinite or constant column")
    return (x - x.mean(axis=-2, keepdims=True)) / d


def ridge_fit(train, cols):
    """Leave out each row including when scaling. Return standardized and native fits."""
    x = np.asarray(train, float)[:, [*cols, 3]]
    grid = (0.0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

    def fit(v, p):
        z = standard(v)
        a = z[..., :-1]
        g = np.swapaxes(a, -1, -2) / v.shape[-2]
        w = np.linalg.solve(g @ a + p * np.eye(len(cols)), g @ z[..., -1:])[..., 0]
        scale = v.std(axis=-2)
        raw = w * scale[..., [-1]] / scale[..., :-1]
        avg = v.mean(axis=-2)
        return w, raw, avg[..., -1] - (raw * avg[..., :-1]).sum(axis=-1)

    loo = x[np.where(~np.eye(len(x), dtype=bool))[1].reshape(len(x), -1)]

    def loss(p):
        _, raw, b = fit(loo, p)
        return ((b + (x[:, :-1] * raw).sum(axis=-1) - x[:, -1]) ** 2).mean()

    p = min(grid, key=loss)
    w, raw, b = fit(x, p)
    return np.eye(3)[cols].T @ w, np.r_[np.eye(3)[cols].T @ raw, b], p


def order_bound(features, target, *, separation=0):
    """Tighten an achievable squared error from below with a dual certificate.

    Larger feature coordinates can only increase the fit. Each row A says
    f_high - f_low >= 0. For any nonnegative lambda the squared loss has
    lower bound ||y||² - ||y + A.T @ lambda||² by completing the square.
    """
    x = np.asarray(features, float)
    y = np.asarray(target, float)
    if (
        x.ndim != 2
        or x.shape[1] == 0
        or y.shape != (len(x),)
        or not len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("bad order data")
    if separation < 0 or not np.isfinite(separation):
        raise ValueError("invalid separation")
    i, j = np.where(
        (x[:, None, :] - x[None, :, :] >= separation).all(axis=2)
        & ~np.eye(len(x), dtype=bool)
    )
    a = np.eye(len(y))[i] - np.eye(len(y))[j]
    lam = nnls(a.T, -y, maxiter=20000)[0] if len(i) else np.empty(0)
    f = y + a.T @ lam
    lo = y @ y - f @ f
    # Take the largest fitted predecessor including self for exact primal feasibility.
    v = f.copy()
    np.maximum.at(v, i, f[j])
    hi = (v - y) @ (v - y)
    if (v[i] < v[j]).any() or (lam < 0).any() or abs(hi - lo) > 1e-7:
        raise ArithmeticError("primal/dual disagreement")
    return {"relations": len(i), "lower": max(0.0, lo / len(y)), "upper": hi / len(y)}
