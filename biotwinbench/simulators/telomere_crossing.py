"""Five-year survival projection from a single visit, for retrospective benchmarks."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

BLOCKS = {"F": [4, 5, 6], "B": [7, 8, 9], "T": [10]}
SUBSETS = ("", "F", "B", "T", "FB", "FT", "BT", "FBT")
PENALTIES = (0.001, 0.01, 0.1, 1.0)
TREES = (1, 2, 3)


def design(x, limits, blocks, mode):
    # age, male, former/current smoking, health, walk, stairs, CRP, creatinine, glucose, T/S
    x = np.asarray(x, float)
    if (
        x.ndim != 2
        or x.shape[1] != 11
        or not np.isfinite(x).all()
        or (x[:, 7:] <= 0).any()
    ):
        raise ValueError(
            "expected eleven complete measurements with positive blood assays"
        )
    if (
        mode not in ("plain", "rich", "links", "boost", "product")
        or blocks not in SUBSETS
    ):
        raise ValueError("unknown model")
    age = (np.minimum(x[:, 0], 85) - 73) / 10
    labs = np.log(np.clip(x[:, 7:], *limits))
    out = [age, age**2, x[:, 1], age * x[:, 1], x[:, 2], x[:, 3]]
    if "F" in blocks:
        out.extend(x[:, 4:7].T)
    vals = []
    if "B" in blocks:
        vals.extend(labs[:, :3].T)
    if "T" in blocks:
        vals.append(labs[:, 3])
    out.extend(vals)
    if mode in ("rich", "links", "product"):
        for z in vals:
            out.extend([z**2, age * z])
    if mode == "product":
        if blocks != "FB":
            raise ValueError("product requires blood and function")
        out.append(labs[:, 0] * labs[:, 1])
    if mode == "links":
        if "F" in blocks:
            out.extend(z * f for z in vals for f in x[:, 4:7].T)
        if "B" in blocks and "T" in blocks:
            out.extend(z * vals[-1] for z in vals[:-1])
    return np.column_stack(out)


def logistic(x, y, penalty):
    z = np.column_stack([np.ones(len(y)), x])
    reg = np.full(z.shape[1], float(penalty) * len(y))
    reg[0] = 0
    w = np.zeros(z.shape[1])
    for _ in range(60):
        p = expit(z @ w)
        h = z.T @ ((p * (1 - p))[:, None] * z) + np.diag(reg)
        g = z.T @ (p - y) + reg * w
        if np.max(abs(g)) < 1e-8:
            return w
        step = np.linalg.solve(h, g)
        w -= step / max(1, np.max(abs(z @ step)) / 4)
    raise ValueError("fit did not converge")


@dataclass
class Projection:
    blocks: str
    mode: str
    limits: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    estimator: object

    def risk(self, x):
        z = (design(x, self.limits, self.blocks, self.mode) - self.center) / self.scale
        if self.mode == "boost":
            return self.estimator.predict_proba(z)[:, 1]
        return expit(self.estimator[0] + z @ self.estimator[1:])


def fit(x, y, blocks, mode, tuning):
    limits = np.percentile(x[:, 7:], [1, 99], axis=0)
    z = design(x, limits, blocks, mode)
    center = z.mean(0)
    scale = z.std(0)
    scale[scale < 1e-10] = 1
    z = (z - center) / scale
    if mode == "boost":
        model = GradientBoostingClassifier(
            n_estimators=75,
            learning_rate=0.04,
            max_depth=tuning,
            min_samples_leaf=20,
            random_state=23,
        ).fit(z, y)
    else:
        model = logistic(z, y, tuning)
    return Projection(blocks, mode, limits, center, scale, model)


def train(x, y, blocks, mode):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=74).split(x, y))

    def cv(h):
        return sum(
            np.sum((fit(x[i], y[i], blocks, mode, h).risk(x[j]) - y[j]) ** 2)
            for i, j in folds
        )

    h = min(TREES if mode == "boost" else PENALTIES, key=cv)
    return fit(x, y, blocks, mode, h), h
