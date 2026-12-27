"""Relative telomeric RNA readout for groups of tumors with DNA measurements."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def split(g):
    return [np.flatnonzero(g == v) for v in np.unique(g)]


def center(x, g):
    _, i, c = np.unique(g, return_inverse=True, return_counts=True)
    totals = np.zeros((len(c), *x.shape[1:]))
    np.add.at(totals, i, x)
    denom = c[i] if x.ndim == 1 else c[i, None]
    return x - totals[i] / denom


def weights(g):
    _, i, c = np.unique(g, return_inverse=True, return_counts=True)
    return 1 / (len(c) * c[i])


def build(data, mean_age, name):
    core = data["core"].copy()
    core[np.isnan(core[:, 0]), 0] = mean_age
    dna = data["dna"]
    if name == "ratio":
        return dna[:, :1] - dna[:, 1:]
    if name == "two":
        return dna
    if name == "tumor":
        return dna[:, :1]
    if name not in (
        "context",
        "both",
        "plusTumor",
        "plusNormal",
        "lean",
        "leanDNA",
        "rich",
        "richDNA",
    ):
        raise ValueError("unrecognized feature set")
    parts = [core]
    if not name.startswith("lean"):
        parts.append(data["signatures"])
    if name in ("both", "leanDNA", "richDNA"):
        parts.append(dna)
    if name == "plusTumor":
        parts.append(dna[:, :1])
    if name == "plusNormal":
        parts.append(dna[:, 1:])
    if name.startswith("rich"):
        z = core[:, [0, 3, 4, 6, 7, 10]]
        parts.append(z**2)
        if name == "richDNA":
            parts.extend([dna**2, dna[:, :1] * core, dna[:, 1:] * core])
    return np.column_stack(parts)


@dataclass
class Readout:
    age: float
    name: str
    scale: np.ndarray
    estimator: object

    def predict(self, data):
        z = center(build(data, self.age, self.name), data["g"]) / self.scale
        if not np.isfinite(z).all():
            raise ValueError("non-finite input")
        if isinstance(self.estimator, np.ndarray):
            return z @ self.estimator
        return center(self.estimator.predict(z), data["g"])


def fit(data, y, name, penalty=0.1, *, tree=False):
    if penalty <= 0:
        raise ValueError("positive ridge penalty required")
    age = float(np.nanmean(data["core"][:, 0]))
    g = data["g"]
    w = weights(g)
    z = center(build(data, age, name), g)
    scale = np.sqrt(w @ (z**2))
    scale[scale < 1e-9] = 1
    z = z / scale
    y = center(y, g)
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError("non-finite training data")
    if tree:
        estimator = GradientBoostingRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.04,
            min_samples_leaf=12,
            random_state=13,
        ).fit(z, y, sample_weight=w)
    else:
        mat = z.T * w
        estimator = np.linalg.solve(mat @ z + penalty * np.eye(z.shape[1]), mat @ y)
    return Readout(age, name, scale, estimator)
