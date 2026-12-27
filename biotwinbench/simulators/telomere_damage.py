"""Transfer a chromosome-end measurement to a later DNA damage readout.

The fitting unit is a pair of chromosome arms. No target responses are needed
for prediction. Input profiles must contain paired adjacent p and q ends.
"""

import numpy as np


def z(x):
    s = x.std(axis=-1, keepdims=True)
    if np.any(s < 1e-10) or not np.isfinite(x).all():
        raise ValueError("incomplete or constant profile")
    return (x - x.mean(axis=-1, keepdims=True)) / s


def fit(x, y, target, penalty=0.3):
    """One prediction per arm, excluding that chromosome's p and q from fitting.

    Returns the forecast and the unscaled slope of the last input for label tests.
    """
    n, p = x.shape
    if n % 2 or n < 6 or x.shape != target.shape or y.shape != (n,) or penalty <= 0:
        raise ValueError("incompatible panels")
    if not all(np.isfinite(a).all() for a in [x, target, y]):
        raise ValueError("invalid input")
    i = np.arange(n)
    keep = i // 2 != np.arange(n // 2)[:, None]
    rows = np.broadcast_to(i, keep.shape)[keep].reshape(n // 2, n - 2)
    u = x[rows]
    off = u.mean(1, keepdims=True)
    scale = u.std(1, keepdims=True)
    scale[scale < 1e-10] = 1
    a = (u - off) / scale
    b = (target.reshape(n // 2, 2, p) - off) / scale
    avg = y[rows].mean(1, keepdims=True)
    t = a.transpose(0, 2, 1)
    beta = np.linalg.solve(
        t @ a + np.eye(p) * penalty * (n - 2), t @ (y[rows] - avg)[..., None]
    )
    return (avg + (b @ beta)[..., 0]).ravel(), np.repeat(
        beta[:, -1, 0] / scale[:, 0, -1], 2
    )


def project(x, source_signal, source_length, dest_length):
    s, v = z(source_length), z(dest_length)
    stack = lambda a, b: np.column_stack([a, b])
    augmented = stack(x, s)
    test = stack(x, v)
    curved = stack(x, x[:, 1:] ** 2)

    def predict(a, b=None):
        return fit(a, source_signal, a if b is None else b)[0]

    p, slopes = fit(augmented, source_signal, test)
    ones = np.ones((len(x), 1))
    return {
        "mean": predict(ones),
        "control": predict(x),
        "linked": p,
        "other": p + slopes * (s - v),
        "length": predict(s[:, None], v[:, None]),
        "curve": predict(curved),
        "curve_link": predict(
            stack(curved, np.c_[s, s * s]), stack(curved, np.c_[v, v * v])
        ),
        "no_timing": predict(stack(x[:, :-1], s), stack(x[:, :-1], v)),
    }, slopes


def susceptibility(profile):
    """Hypothetical relative lower tail under a common normal spread."""
    from math import erfc, sqrt

    return np.array([0.5 * erfc((1 + v) / sqrt(2)) for v in z(profile)])


def resampled_fit(x, y, counts):
    """Fold refits under chromosome weights. Hold out every copy of both arms."""
    n, p = x.shape
    if n % 2 != 0 or counts.shape[-1] != n // 2 or (counts < 0).any():
        raise ValueError("invalid chromosome weights")
    mask = np.repeat(1 - np.eye(n // 2), 2, axis=1)
    w = mask[None, :, :] * np.repeat(counts, 2, axis=1)[:, None, :]
    total = w.sum(-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("empty training set")
    w /= total
    mean = w @ x
    sy = w @ y
    centered = x - mean[..., None, :]
    spread = np.sqrt((centered**2 * w[..., None]).sum(-2))
    spread[spread < 1e-10] = 1
    a = centered / spread[..., None, :]
    test = (x.reshape(n // 2, 2, p)[None] - mean[..., None, :]) / spread[..., None, :]
    t = (a * w[..., None]).swapaxes(-1, -2)
    beta = np.linalg.solve(t @ a + 0.3 * np.eye(p), t @ (y - sy[..., None])[..., None])
    return ((test @ beta)[..., 0] + sy[..., None]).reshape(len(w), n)
