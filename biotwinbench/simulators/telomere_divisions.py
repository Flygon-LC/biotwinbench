"""Retrospective forecasts of event order. No clinical decisions or interventions."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .telomere_respiratory import loss

BASE = [
    "age",
    "male",
    "ighv",
    "TP53",
    "ATM",
    "NOTCH1",
    "SF3B1",
    "BIRC3",
    "POT1",
    "17p",
    "11q",
]
CLASS = BASE + ["n-CLL", "m-CLL", "i-CLL", "unclassified"]
BACKGROUND = CLASS + ["past", "cycling", "repair", "tcell", "myeloid"]
ALL = BACKGROUND + ["tert", "terc", "shelterin", "polymerase"]
CLUSTER = ALL + ["EC-u1", "EC-u2", "EC-i", "EC-m1", "EC-m2", "EC-m3", "EC-m4", "EC-o"]
LINK = ("shelterin", "polymerase")
MODELS = {
    "base": (BASE, None),
    "class": (CLASS, None),
    "past": (CLASS + ["past"], None),
    "cycling": (CLASS + ["cycling"], None),
    "both": (CLASS + ["past", "cycling"], None),
    "history_link": (CLASS + ["past", "cycling"], ("past", "cycling")),
    "background": (BACKGROUND, None),
    "add": (ALL, None),
    "link": (ALL, LINK),
    "tert_history": (ALL, ("tert", "past")),
    "cluster": (CLUSTER, None),
    "cluster_link": (CLUSTER, LINK),
}


@dataclass
class Cohort:
    x: dict
    time: np.ndarray
    status: np.ndarray

    def __post_init__(self):
        n = len(self.time)
        if (
            any(
                a.shape != (n,) or not np.isfinite(a).all()
                for a in [self.time, self.status, *self.x.values()]
            )
            or not np.isin(self.status, [0, 1]).all()
            or (self.time <= 0).any()
        ):
            raise ValueError("Invalid follow-up or measurement")
        self.i, self.j = np.where(
            (self.status[:, None] == 1) & (self.time[:, None] < self.time[None, :])
        )
        if not len(self.i):
            raise ValueError("No comparable pairs")

    def weights(self, counts=None):
        if counts is None:
            return np.full(len(self.i), 1 / len(self.i))
        if counts.shape != self.time.shape or (counts < 0).any():
            raise ValueError("Invalid resample")
        a = counts[self.i] * counts[self.j]
        if a.sum() <= 0:
            raise ValueError("Empty resample")
        return a / a.sum()

    def fit(self, x, w, p=0.3):
        """Newton steps using a person-level graph Laplacian instead of a dense pair design."""
        if p <= 0:
            raise ValueError("Positive penalty required")
        n, k = x.shape
        b = np.zeros(k)
        eye = np.eye(k) * p
        mat = np.zeros((n, n))
        for _ in range(40):
            z = x @ b
            prob = expit(z[self.j] - z[self.i])
            a = w * prob
            g = np.bincount(self.i, a, n) - np.bincount(self.j, a, n)
            h = a * (1 - prob)
            mat[self.i, self.j] = h
            hess = eye + x.T @ (
                (np.bincount(self.i, h, n) + np.bincount(self.j, h, n))[:, None] * x
                - (mat + mat.T) @ x
            )
            step = np.linalg.solve(hess, x.T @ g - p * b)
            b += step
            if abs(step).max() < 1e-9:
                return b
        raise ArithmeticError("Fit did not converge")

    def score(self, x, b, w):
        z = x @ b
        v = z[self.i] - z[self.j]
        return np.array([w @ loss(v), w @ ((v > 0) + 0.5 * (v == 0))])


def design(groups, model, link=None, rng=None):
    cols, pair = MODELS[model]
    xs = [np.column_stack([g.x[f] for f in cols]) for g in groups]
    pair = link or pair
    if pair is None:
        return xs
    a, b = pair
    product = [g.x[a] * g.x[b] for g in groups]
    mu, sd = product[0].mean(), product[0].std()
    if sd <= 1e-10:
        raise ValueError("Empty interaction")
    return [
        np.column_stack((x, ((rng.permutation(q) if rng is not None else q) - mu) / sd))
        for x, q in zip(xs, product, strict=True)
    ]


def predict(groups, xs, weights, p=0.3):
    b = groups[0].fit(xs[0], weights[0], p)
    return np.stack(
        [
            g.score(x, b, w)
            for g, x, w in zip(groups[1:], xs[1:], weights[1:], strict=True)
        ]
    )


def gain(test, control):
    return 100 * (1 - test[..., 0] / control[..., 0])


def split_product(x, y):
    """Separate within-site deviations and site-specific linear terms."""
    a, b = x.mean(), y.mean()
    return (x - a) * (y - b), a * (y - b) + b * (x - a), a * b


def ablate(groups):
    full = design(groups, "link")
    centered = [x.copy() for x in full]
    offset = [x.copy() for x in full]
    train = groups[0].x
    sd = (train[LINK[0]] * train[LINK[1]]).std()
    for i, g in enumerate(groups[1:], 1):
        inner, linear, _ = split_product(*(g.x[k] for k in LINK))
        centered[i][:, -1] -= linear / sd
        offset[i][:, -1] -= inner / sd
    return centered, offset


def ridge_assay(xs, ys, weights, p=0.3):
    """Evaluate changes in an assay contrast across individuals. No follow-up input."""
    x = xs[0]
    w = weights[0] / weights[0].sum()
    center = w @ x
    target = w @ ys[0]
    cov = (x - center).T * w
    b = np.linalg.solve(
        cov @ (x - center) + np.eye(len(center)) * p, cov @ (ys[0] - target)
    )
    out = []
    for s, y, v in zip(xs[1:], ys[1:], weights[1:], strict=True):
        err = y - target - (s - center) @ b
        v = v / v.sum()
        out.append([v @ ((err - v @ err) ** 2), v @ (err**2)])
    return np.array(out)
