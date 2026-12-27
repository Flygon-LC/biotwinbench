"""Transfer population associations to new cancer types, never participant risk."""

import numpy as np

SEX_SPECIFIC = frozenset(
    {"Prostate", "Cervical", "Breast", "Ovarian", "Testicular", "Uterus"}
)
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)


def project(x, y, z, penalty):
    """Training-only standardization. All destination sites evaluated as one batch."""
    if not np.isfinite(penalty) or penalty <= 0 or len(x) != len(y) or len(x) < 2:
        raise ValueError("Invalid fit")
    center = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    a = (x - center) / scale
    b = (z - center) / scale
    beta = np.linalg.solve(
        a.T @ a + penalty * len(y) * np.eye(a.shape[1]), a.T @ (y - y.mean())
    )
    return y.mean() + b @ beta, beta


def predict(data, source, target, train, test, second=None):
    """Use target effect estimates only in training. Adjusted fits also see case counts."""
    if (
        set(train) & set(test)
        or len(set(train)) != len(train)
        or len(set(test)) != len(test)
    ):
        raise ValueError("Duplicate site")
    if source == target or second in (target, source):
        raise ValueError("Endpoint used more than once")
    sites = [*train, *test]
    x = np.array([data[source][k][0] for k in sites])[:, None]
    y = np.array([data[target][k][0] for k in train])
    control = np.array(
        [[np.log(data[target][k][2]), int(k in SEX_SPECIFIC)] for k in sites]
    )
    mats = {"source": x, "adjusted": control, "both": np.c_[control, x]}
    if second:
        other = np.array([data[second][k][0] for k in sites])
        mats.update(
            alternative=np.c_[control, other], increment=np.c_[control, other, x]
        )
    n = len(train)
    paths = []
    slopes = {}
    for penalty in PENALTIES:
        pred = {"zero": np.zeros(len(test)), "mean": np.full(len(test), y.mean())}
        for name, m in mats.items():
            pred[name], coef = project(m[:n], y, m[n:], penalty)
            if penalty == 0.1:
                slopes[name] = coef[-1]
        paths.append(pred)
    return {
        "low": paths[1],
        "main": paths[2],
        "high": paths[3],
        "ensemble": {k: np.mean([p[k] for p in paths], 0) for k in paths[0]},
    }, slopes


def block_fit(x, y, groups, penalty=0.1, hold=None):
    """Fit each replicate independently, with means and scales learned outside the block."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    if (
        x.ndim != 3
        or x.shape[:2] != y.shape
        or groups.shape != y.shape[1:]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Invalid block data")
    if len(np.unique(groups)) < 2 or (hold is not None and hold not in groups):
        raise ValueError("Need training and test groups")
    pred = np.zeros_like(y)
    slopes = []
    for label in np.unique(groups) if hold is None else [hold]:
        test = groups == label
        a = x[:, ~test]
        target = y[:, ~test]
        center = a.mean(1, keepdims=True)
        scale = a.std(1, keepdims=True)
        z = (x - center) / np.where(scale > 1e-12, scale, 1)
        train = z[:, ~test]
        t = train.swapaxes(1, 2)
        base = target.mean(1, keepdims=True)
        b = np.linalg.solve(
            t @ train + penalty * train.shape[1] * np.eye(train.shape[-1]),
            t @ (target - base)[..., None],
        )
        pred[:, test] = (z[:, test] @ b)[..., 0] + base
        slopes.append(b[:, -1, 0])
    return (pred if hold is None else pred[:, groups == hold]), np.stack(slopes, axis=1)


def permuted_predictions(controls, y, groups, draws, penalty=0.1):
    """Same as block_fit with a shuffled final column. Use the Schur complement.

    A within-category permutation preserves training means and variances.
    Recompute control covariances with the shuffled column and refit every weight.
    """
    pred = np.empty_like(draws, dtype=float)
    for label in np.unique(groups):
        test = groups == label
        a = controls[~test]
        std = a.std(0)
        z = (controls - a.mean(0)) / np.where(std > 1e-12, std, 1.0)
        training = z[~test]
        base = y[~test].mean()
        output = y[~test] - base
        x = draws[:, ~test]
        scale = x[0].std()
        center = x[0].mean()
        scale = scale if scale > 1e-12 else 1.0
        x = (x - center) / scale
        v = x @ training
        reg = penalty * len(output)
        mat = training.T @ training + reg * np.eye(v.shape[1])
        b = np.linalg.solve(mat, training.T @ output)
        h = np.linalg.solve(mat, v.T).T
        extra = (x @ output - v @ b) / (
            reg + (x[0] @ x[0]) - np.einsum("ij,ij->i", h, v)
        )
        pred[:, test] = (
            base
            + (b - h * extra[:, None]) @ z[test].T
            + extra[:, None] * (draws[:, test] - center) / scale
        )
    return pred
