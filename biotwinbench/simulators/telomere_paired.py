"""Cross-sectional paired sample estimates in natural log units."""

import numpy as np

PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1e5)
METHODS = ("mean", "copy", "gap", "linked", "free", "quadratic", "robust")


def fit(panel, method):
    x, y = np.asarray(panel, float).T
    if len(x) < 4 or np.ptp(x) < 1e-10 or not np.isfinite(panel).all():
        raise ValueError("Invalid source")
    if method == "mean":
        return np.array([y.mean(), 0.0, 0.0])
    if method == "copy":
        return np.array([0.0, 1.0, 0.0])
    if method == "gap":
        return np.array([(y - x).mean(), 1.0, 0.0])
    if method not in METHODS:
        raise ValueError("Unknown estimator")
    design = np.vander(x, 3 if method == "quadratic" else 2, increasing=True)
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    if method == "linked" and coef[1] < 0:
        return fit(panel, "mean")
    if method == "robust":
        for _ in range(50):
            e = y - design @ coef
            scale = max(1e-10, np.median(abs(e - np.median(e))) * 1.4826)
            w = np.sqrt(np.minimum(1.0, 1.345 * scale / np.maximum(1e-14, abs(e))))
            nxt = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)[0]
            if np.max(abs(coef - nxt)) < 1e-10:
                coef = nxt
                break
            coef = nxt
    return np.pad(coef, (0, 3 - len(coef)))


def predict(coef, x):
    return coef[0] + coef[1] * x + coef[2] * x * x


def design(x, train, quadratic):
    def standard(a):
        return (a - a[train].mean(0)) / np.maximum(a[train].std(0), 1e-9)

    x = standard(x)
    if quadratic:
        i, j = np.triu_indices(x.shape[1])
        x = standard(np.column_stack((x, x[:, i] * x[:, j])))
    return x


def ridge_predictions(x, y, train, test, quadratic, penalties):
    a = design(x, train, quadratic)
    z = a[train]
    m = y[train].mean()
    gram = z.T @ z
    cross = z.T @ (y[train] - m)
    return np.array(
        [
            m + a[test] @ np.linalg.solve(gram + p * len(z) * np.eye(len(gram)), cross)
            for p in penalties
        ]
    )


def crossfit(x, y, folds, quadratic):
    """Ten outer folds. Each remaining fold is validation once for each penalty."""
    pred = np.empty(len(y))
    for outer in np.unique(folds):
        held = folds == outer
        loss = np.zeros(len(PENALTIES))
        for inner in np.unique(folds[~held]):
            val = folds == inner
            fit = ridge_predictions(x, y, ~(held | val), val, quadratic, PENALTIES)
            loss += np.sum((fit - y[val]) ** 2, 1)
        p = PENALTIES[np.argmin(loss)]
        pred[held] = ridge_predictions(x, y, ~held, held, quadratic, [p])[0]
    return pred
