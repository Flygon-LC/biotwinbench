"""Conditional predictions along published blood cell lineage trees."""

import numpy as np

NOISE = (0.0, 0.01, 0.1, 1.0)
SIGNAL = (0.05, 0.25, 1.0, 4.0)
MODELS = ("mean", "nuisance", "similarity", "topology", "nearest", "tree", "linked")


def choices(mode):
    """Each family has its own source-study selection."""
    if mode not in MODELS:
        raise ValueError("Unknown model")
    scales = (0.5, 1.0, 2.0) if mode == "similarity" else (1.0,)
    noise = (
        NOISE if mode in ("nuisance", "similarity", "topology", "linked") else (0.0,)
    )
    signal = SIGNAL if mode in ("similarity", "topology", "linked", "tree") else (0.0,)
    return [(mode, n, h, scale) for n in noise for h in signal for scale in scales]


def standardized(x):
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 1e-12, sd, 1)


def nuisance(x):
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid predictor matrix")
    z = standardized(x)
    return standardized(np.column_stack([z, z * z, z[:, 0] * z[:, 1]])) / np.sqrt(5)


def centered_precision(k):
    """Marginalize an unknown group mean with a flat prior."""
    a = np.linalg.inv(k)
    u = a.sum(1)
    return a - np.outer(u, u) / u.sum()


def root_covariance(block, setting):
    mode, _, h, width = setting
    if mode == "topology":
        g = block.topology
    elif mode == "similarity":
        z = standardized(block.x)
        g = np.exp(-((z[:, None, :] - z) ** 2).sum(2) / (2 * width**2))
    else:
        g = block.mutation
    return h * g + np.eye(len(g))


def operator(block, setting):
    """Weights on visible tip readings. The diagonal is exactly zero for masked tips."""
    mode, n, _, _ = setting
    train = block.earlier
    if mode == "nearest":
        d = block.distance.copy()
        if train:
            d = d[train:, :train]
        else:
            np.fill_diagonal(d, np.inf)
        mask = np.isclose(d, d.min(1, keepdims=True), atol=1e-9, rtol=1e-12)
        return mask / mask.sum(1, keepdims=True)
    x = nuisance(block.x)
    k = root_covariance(block, setting) + n * (x @ x.T)
    if train:
        a = np.linalg.inv(k[:train, :train])
        raw = k[train:, :train] @ a
        return raw + (1 - raw.sum(1, keepdims=True)) * a.sum(0) / a.sum()
    p = centered_precision(k)
    w = -p / p.diagonal()[:, None]
    np.fill_diagonal(w, 0.0)
    return w


def loss(block, setting, mask=None, clip=False):
    y = block.y
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite readings")
    if clip:
        y = np.clip(y, np.log(1000), np.log(15000))
    n = block.earlier
    pred = operator(block, setting) @ (y[:n] if n else y)
    err = (y[n:] - pred) ** 2
    return err.mean() if mask is None else err[mask].mean()


def permutation_losses(block, setting, orders):
    """Permute tip assignments for the tree alone. Refit the nuisance model on each draw.

    In the coordinates of the fixed tree, reorder the assays and covariates
    together. Use Woodbury to avoid inverting the large matrix for every draw.
    """
    if block.earlier or setting[0] != "linked":
        raise ValueError("Expected masked-tip lineage test")
    if not np.all(np.sort(orders, axis=1) == np.arange(len(block.y))):
        raise ValueError("Invalid permutation")
    p = centered_precision(root_covariance(block, setting))
    x = nuisance(block.x) * np.sqrt(setting[1])
    z = x[orders]
    y = block.y[orders]
    u = p @ z
    h = z.transpose(0, 2, 1) @ u + np.eye(x.shape[1])
    projected = u @ np.linalg.inv(h)
    v = p @ y[..., None] - projected @ (u.transpose(0, 2, 1) @ y[..., None])
    diag = np.diag(p) - (projected * u).sum(2)
    return ((v[:, :, 0] / diag) ** 2).mean(1)


def ideal_errors(kernel, fraction):
    """Gaussian thought experiment with an unknown intercept and known covariance."""
    k = np.asarray(kernel, float)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or len(k) < 2 or not 0 <= fraction < 1:
        raise ValueError("Invalid tree or fraction")
    n = len(k)
    c = fraction * k + (1 - fraction) * np.eye(n)
    # Residual for the mean of all other observations is n/(n-1) times the centered value.
    baseline = (np.trace(c) / n - c.mean()) * (n / (n - 1)) ** 2
    best = np.mean(1 / np.diag(centered_precision(c)))
    return np.array([baseline, best])
