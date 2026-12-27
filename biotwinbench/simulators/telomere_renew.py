"""Transfer a log abundance model between batches without destination outcomes."""

import numpy as np

PENALTIES = np.logspace(-3, 1, 5)


def ranks(v):
    """Midpoint of each empirical mass, including the mass at zero."""
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Finite vector required")
    _, idx, n = np.unique(v, return_inverse=True, return_counts=True)
    return ((n.cumsum() - n / 2) / len(v))[idx]


def expand(x):
    a, b = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:, a] * x[:, b]))


def features(x, z):
    """Counts, comparison content and exposure. No tumor measurement here."""
    if x.shape != (len(z), 3) or np.any((z < 0) | (z > 1)):
        raise ValueError("Check inputs")
    r = np.column_stack([ranks(v) for v in x.T])
    q = expand(r)
    p = ranks(z)
    return {
        "linear": r,
        "quadratic": q,
        "flag": np.column_stack((r, z > 0)),
        "signal": np.column_stack((r, p)),
        "rich": np.column_stack((q, p)),
        "raw": x,
        "rawSignal": np.column_stack((x, z)),
    }


def partition(n, seed):
    return np.random.default_rng(seed).permutation(n) % 5


def ridge_path(x, y, target):
    """Return five ridge predictions and the unpenalized intercept alone."""
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-10] = 1
    a = (x - center) / scale
    cov = a.T @ a / len(a)
    rhs = a.T @ (y - y.mean()) / len(a)
    beta = np.linalg.solve(cov + PENALTIES[:, None, None] * np.eye(x.shape[1]), rhs)
    out = (target - center) @ (beta / scale).T
    return np.column_stack((out, np.zeros(len(target)))) + y.mean()


def predict(x, y, target, folds):
    if len(np.unique(folds)) < 2:
        raise ValueError("Need distinct training and validation data")
    cost = np.zeros(6)
    for k in np.unique(folds):
        v = folds == k
        if not v.any() or v.all():
            raise ValueError("Empty fold")
        err = ridge_path(x[~v], y[~v], x[v]) - y[v, None]
        cost += (err * err).sum(0)
    return ridge_path(x, y, target)[:, cost.argmin()]


def transfer(src, y, folds, dest):
    """src and dest are predictor matrices built by features on separate batches."""
    offset = dest["raw"][:, 2].mean() - src["raw"][:, 2].mean()
    out = {k: predict(x, y, dest[k], folds) for k, x in src.items()}
    out["mean"] = np.full(len(dest["raw"]), y.mean() + offset)
    out["noOffset"] = out["signal"].copy()
    for k in ("linear", "quadratic", "flag", "signal", "rich"):
        out[k] = out[k] + offset
    for k in ("raw", "rawSignal"):
        out[k + "Offset"] = out[k] + offset
    return out


def local(x, z, y, folds):
    out = {}
    for name, a in [
        ("local", x),
        ("localQuadratic", expand(x)),
        ("localSignal", np.column_stack((x, z))),
    ]:
        pred = np.zeros(len(x))
        for k in np.unique(folds):
            v = folds == k
            pred[v] = predict(a[~v], y[~v], a[v], partition(sum(~v), 5700 + k))
        out[name] = pred
    return out


def recalibrate(prediction, calibration_error):
    """Move the entire prediction by the observed average excess on a separate panel."""
    if (
        calibration_error.ndim != 1
        or not len(calibration_error)
        or not np.isfinite(calibration_error).all()
    ):
        raise ValueError("Need calibration errors")
    return prediction - calibration_error.mean()


def expected_error(error, budget):
    """Average test MSE over every possible disjoint calibration panel."""
    if (
        error.ndim != 1
        or not np.isfinite(error).all()
        or not isinstance(budget, int)
        or not 0 <= budget < len(error)
    ):
        raise ValueError("Need at least one evaluation case and a valid budget")
    if budget == 0:
        return float(np.mean(error**2))
    return float(error.var(ddof=1) * (1 + 1 / budget))
