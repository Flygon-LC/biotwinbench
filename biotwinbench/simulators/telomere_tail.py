"""Estimate within-profile Q25 ranks. All rows of each held donor stay outside the fit."""

from dataclasses import dataclass

import numpy as np

PENALTIES = 10.0 ** np.arange(-4, 3)
MODELS = {
    "base": (0, 1, 2),
    "map": (0, 1, 2, 5),
    "spread": (0, 1, 2, 3, 4),
    "full": (0, 1, 2, 3, 4, 5),
    "base2": (0, 1, 2),
    "full2": (0, 1, 2, 3, 4, 5),
    "arms": (0, 1, 2, 3, 4),
    "arms_map": (0, 1, 2, 3, 4, 5),
}


def ranks(x):
    x = np.asarray(x, float)
    if not np.isfinite(x).all() or not x.size:
        raise ValueError("Invalid arm measurement")
    d = x[..., :, None] - x[..., None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean(-1)


def features(summary, profile):
    """Mean, median, Q25, SD and IQR by arm. Last field is the external map."""
    summary = np.asarray(summary, float)
    if (
        summary.shape[-2:] != (len(profile), 5)
        or not np.isfinite(profile).all()
        or np.any(summary[..., 3:] < 0)
    ):
        raise ValueError("Invalid summary")
    values = [ranks(x) for x in np.moveaxis(summary, -1, 0)]
    return np.stack([*values, np.broadcast_to(profile, values[0].shape)], axis=-1)


def measurements(v):
    lo, med, hi = np.percentile(v, [25, 50, 75], axis=-1)
    return np.stack((v.mean(-1), med, lo, v.std(-1, ddof=1), hi - lo), -1)


def design(x, key):
    parts = x[..., MODELS[key]]
    if key.startswith("arms"):
        eyes = np.broadcast_to(np.eye(x.shape[-2]), (*x.shape[:-1], x.shape[-2]))
        parts = np.concatenate((parts, eyes), axis=-1)
    return parts.reshape(-1, parts.shape[-1])


def expand(x, mu, sd, key):
    z = (design(x, key) - mu) / sd
    if key.endswith("2"):
        j, k = np.triu_indices(z.shape[1])
        z = np.c_[z, z[:, j] * z[:, k]]
    return z


@dataclass(frozen=True)
class Fit:
    key: str
    mu: np.ndarray
    sd: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray

    def predict(self, x):
        z = expand(x, self.mu, self.sd, self.key) - self.offsets
        return np.clip((0.5 + z @ self.weights).reshape(*x.shape[:-1], -1), 0, 1)


def path(x, y, key):
    u = design(x, key)
    mu = u.mean(0)
    sd = u.std(0)
    z = expand(x, mu, np.where(sd > 1e-10, sd, 1), key)
    offsets = z.mean(0)
    z -= offsets
    vals, vecs = np.linalg.eigh(z.T @ z / len(z))
    xy = z.T @ (y.ravel() - 0.5) / len(z)
    weights = vecs @ (
        (vecs.T @ xy)[:, None] / (np.maximum(0, vals[:, None]) + PENALTIES)
    )
    return Fit(key, mu, np.where(sd > 1e-10, sd, 1), offsets, weights)


def refit(x, y, key):
    """Input shape is donor by resample by arm by feature. Hold out entire donors."""
    if (
        x.ndim != 4
        or x.shape[:-1] != y.shape
        or len(y) < 3
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid training dimensions or data")
    loss = np.zeros(len(PENALTIES))
    for i in range(len(x)):
        tr = np.arange(len(x)) != i
        pred = path(x[tr], y[tr], key).predict(x[i])
        loss += np.mean((pred - y[i, ..., None]) ** 2, axis=(0, 1))
    best = np.argmin(loss)
    fit = path(x, y, key)
    return Fit(key, fit.mu, fit.sd, fit.offsets, fit.weights[:, [best]])


def forecast(fits, x, summary, ids):
    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids) or len(ids) != x.shape[-2]:
        raise ValueError("Check chromosome ends")
    out = {
        "q25": x[..., 2],
        "mean": x[..., 0],
        "fixed": x[..., 5],
        "normal": ranks(summary[..., 0] - 0.674 * summary[..., 3]),
    }
    out.update({k: f.predict(x)[..., 0] for k, f in fits.items()})
    swapped = x.copy()
    index = {int(j): i for i, j in enumerate(ids)}
    swapped[..., 5] = x[..., [index.get(int(j) ^ 1, i) for i, j in enumerate(ids)], 5]
    out["swap"] = fits["full"].predict(swapped)[..., 0]
    return out
