"""Population-level covariance model of log differences in measured colonies."""

import numpy as np

PENALTIES = (1e-6, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1e6)
MODELS = {
    "zero": (),
    "depth": (0,),
    "total": (0, 1),
    "linked": (0, 1, 2),
    "free": (0, 1, 2),
    "flex": (0, 1, 3, 4, 6),
    "flex_all": tuple(range(9)),
}


def expand(logs):
    a = np.asarray(logs, float)
    if a.ndim != 2 or a.shape[1] != 4 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid panel")
    x, y, z, t = a.T
    return np.column_stack([x, y, z, x * x, x * y, x * z, y * y, y * z, z * z, t])


def pair_moment(logs):
    x = expand(logs)
    delta = x - x.mean(0)
    return 2 * delta.T @ delta / (len(x) - 1)


def donors(groups):
    return np.stack([np.mean([pair_moment(x) for x in group], 0) for group in groups])


def estimate(moment, name, penalty, target=9):
    """Fit ridge in pair RMS units. Only the linked slope must be nonpositive."""
    idx = MODELS[name]
    if target in idx or penalty <= 0:
        raise ValueError("Invalid target or penalty")
    weights = np.zeros(10)
    if idx:
        gram = moment[np.ix_(idx, idx)]
        ridge = gram + penalty * np.diag(np.maximum(1e-14, gram.diagonal()))
        weights[list(idx)] = np.linalg.solve(ridge, moment[list(idx), target])
        if name == "linked" and weights[2] > 0:
            return estimate(moment, "total", penalty, target)
    weights[target] = -1
    return weights


def fit(train, name, target=9):
    if len(train) < 2:
        raise ValueError("Cannot tune on a single person")
    total = train.sum(0)

    def error(p):
        loss = []
        for held in train:
            w = estimate((total - held) / (len(train) - 1), name, p, target)
            loss.append(w @ held @ w)
        return sum(loss)

    p = min(PENALTIES, key=error)
    return estimate(total / len(train), name, p, target), p


def score(train, test, name):
    w, _ = fit(train, name)
    return w @ test @ w


def within(train, name):
    return np.array(
        [score(np.delete(train, j, axis=0), item, name) for j, item in enumerate(train)]
    )
