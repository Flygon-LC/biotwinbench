"""Training-only histogram boosting and paired ten-year Brier comparisons."""

import numpy as np
from scipy.special import expit, logit

BINS = 32
MIN_LEAF = 35
STAGES = (30, 60, 120)
MODES = {
    "routine": slice(17),
    "cystatin": slice(18),
    "cardiac": np.r_[:17, 18:20],
    "joint": slice(20),
    "joint_ts": slice(21),
}
CONTRASTS = (
    ("cystatin", "routine"),
    ("cardiac", "routine"),
    ("joint", "routine"),
    ("joint", "cystatin"),
    ("joint", "cardiac"),
    ("joint_ts", "joint"),
)


def _folds(unit):
    ids, index = np.unique(unit, axis=0, return_inverse=True)
    if len(ids) < 5:
        raise ValueError("Need at least five training units")
    group = np.random.default_rng(905).permutation(len(ids)) % 5
    return group[index.reshape(-1)]


def _bins(train, query):
    """Encode column and training quantile in one number per feature."""
    n, p = train.shape
    pos = np.arange(1, BINS) * n // BINS
    bins = np.empty((n + len(query), p), dtype=np.intp)
    for j in range(p):
        ordered = np.sort(train[:, j])
        cut = np.unique(ordered[pos])
        cut = cut[cut > ordered[0]]
        for block, x in ((bins[:n], train), (bins[n:], query)):
            block[:, j] = j * BINS + np.searchsorted(cut, x[:, j], side="right")
    return bins


def _step(bins, y, logits):
    """Grow one tree using training rows only. Apply it to both sets."""
    prob = expit(logits[: len(y)])
    g = y - prob
    h = prob * (1 - prob)
    p = bins.shape[1]

    def grow(rows, depth):
        # Parent splits preserve row order. Training rows precede queries.
        train = rows[: np.searchsorted(rows, len(y))]
        gradient, hessian = g[train], h[train]
        G, H = gradient.sum(), hessian.sum()
        if depth < 3 and len(train) >= 2 * MIN_LEAF:
            cells = bins[train].ravel()

            def prefix(values=None):
                w = None if values is None else np.repeat(values, p)
                hist = np.bincount(cells, weights=w, minlength=p * BINS)
                return hist.reshape(p, BINS).cumsum(axis=1)

            count = prefix()
            left_g, left_h = prefix(gradient), prefix(hessian)
            gain = (
                left_g**2 / (left_h + 3)
                + (G - left_g) ** 2 / (H - left_h + 3)
                - G**2 / (H + 3)
            )
            gain[(count < MIN_LEAF) | (len(train) - count < MIN_LEAF)] = -np.inf
            best = gain.argmax()
            if gain.flat[best] > 1e-10:
                left = bins[rows, best // BINS] <= best
                grow(rows[left], depth + 1)
                grow(rows[~left], depth + 1)
                return
        logits[rows] += 0.05 * G / (H + 3)

    grow(np.arange(len(logits)), 0)


def _path(train, y, query, stages):
    bins = _bins(train, query)
    logits = np.full(len(bins), logit(np.clip(y.mean(), 1e-6, 1 - 1e-6)))
    out = []
    for t in range(1, stages[-1] + 1):
        _step(bins, y, logits)
        if t in stages:
            out.append(expit(logits[len(y) :]))
    return np.column_stack(out)


def _fit(x, y, folds, query):
    loss = np.zeros(len(STAGES))
    for i in range(5):
        val = folds == i
        pred = _path(x[~val], y[~val], x[val], STAGES)
        loss += ((pred - y[val, None]) ** 2).sum(axis=0)
    steps = STAGES[loss.argmin()]
    return steps, _path(x, y, query, (steps,))[:, 0]


def _replicates(unit, loss, rng, reps=2000):
    """Rescale PSU counts within stratum and share draws across model columns."""
    keys, index = np.unique(unit, axis=0, return_inverse=True)
    totals = np.zeros((len(keys), loss.shape[1] + 1))
    np.add.at(totals, index.reshape(-1), np.column_stack((np.ones(len(loss)), loss)))
    w = np.ones((reps, len(keys)))
    for s in np.unique(keys[:, 0]):
        pos = np.flatnonzero(keys[:, 0] == s)
        n = len(pos)
        if n > 1:
            counts = rng.multinomial(n - 1, np.full(n, 1 / n), size=reps)
            w[:, pos] = counts * (n / (n - 1))
    sums = w @ totals
    return sums[:, 1:] / sums[:, :1]


def _report(unit, errors, rng, weight):
    loss = np.column_stack(list(errors.values())) ** 2
    scores = dict(zip(errors, loss.mean(axis=0)))
    reps = dict(zip(errors, _replicates(unit, loss, rng).T))

    def interval(v):
        return np.quantile(v, [0.025, 0.975]).round(9).tolist()

    contrasts = {}
    for new, old in CONTRASTS:
        if new not in scores:
            continue
        gain = scores[old] - scores[new]
        delta = reps[old] - reps[new]
        if scores[old] <= 0 or np.any(reps[old] <= 0):
            raise ValueError("Undefined relative Brier gain")
        contrasts[f"{new}_vs_{old}"] = {
            "gain": round(float(gain), 9),
            "ci": interval(delta),
            "pct": round(float(100 * gain / scores[old]), 9),
            "pct_ci": interval(100 * delta / reps[old]),
        }
    return {
        "brier": {k: round(float(v), 9) for k, v in scores.items()},
        "contrasts": contrasts,
        "bias": {k: round(float(v.mean()), 9) for k, v in errors.items()},
        "weighted": {
            k: round(float(np.average(v**2, weights=weight)), 9)
            for k, v in errors.items()
        },
    }


def analyze(panels):
    """Receive panels in 1999, 2001, 2003 order and return aggregate scores only."""
    train, early, later = panels
    for panel, cols in ((train, 21), (early, 21), (later, 20)):
        n = len(panel.x)
        if (
            not n
            or panel.x.ndim != 2
            or panel.x.shape[1] < cols
            or not np.isfinite(panel.x[:, :cols]).all()
            or panel.unit.shape != (n, 2)
            or not np.isfinite(panel.unit).all()
            or panel.y.ndim != 2
            or len(panel.y) != n
            or panel.y.shape[1] < 2
            or not np.isin(panel.y[:, 1], [0, 1]).all()
        ):
            raise ValueError("Invalid tree comparison panel")
    folds = _folds(train.unit)
    rounds = {}
    errors = {"2001": {}, "2003": {}}
    for mode, cols in MODES.items():
        query = early.x[:, cols]
        if mode != "joint_ts":
            query = np.vstack((query, later.x[:, cols]))
        rounds[mode], pred = _fit(train.x[:, cols], train.y[:, 1], folds, query)
        n = len(early.x)
        errors["2001"][mode] = pred[:n] - early.y[:, 1]
        if mode != "joint_ts":
            errors["2003"][mode] = pred[n:] - later.y[:, 1]
    rng = np.random.default_rng(36681)
    return {
        "iterations": rounds,
        "test": {
            "2001": _report(early.unit, errors["2001"], rng, early.weight),
            "2003": _report(later.unit, errors["2003"], rng, later.weight),
        },
    }
