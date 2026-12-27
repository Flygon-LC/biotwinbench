"""Forecast the change of a measured blood fraction over a known interval."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

GRID = np.array([0.001, 0.01, 0.1, 1.0, 10.0])
MODELS = ("drift", "history", "proxy", "group", "linked")


def odds(f):
    return logit(np.clip(f, 0.001, 0.999))


@dataclass(frozen=True)
class Series:
    person: np.ndarray
    age: np.ndarray
    gap: np.ndarray
    group: np.ndarray
    start: np.ndarray
    end: np.ndarray

    def __post_init__(self):
        if (
            not len(self.age)
            or any(
                a.shape != self.age.shape or not np.isfinite(a).all()
                for a in vars(self).values()
            )
            or self.age.ndim != 1
        ):
            raise ValueError("Invalid observations")
        if (
            any(np.any((a < 0) | (a > 1)) for a in [self.start, self.end])
            or min(self.age) <= 0
            or min(self.gap) <= 0
        ):
            raise ValueError("Invalid fraction or time")
        if self.group.dtype.kind not in "iu" or min(self.group) < 0:
            raise ValueError("Invalid group")

    def subset(self, mask):
        return Series(*(x[mask] for x in vars(self).values()))

    def features(self, proxy, model):
        if (
            model not in MODELS + ("serial", "serial_linked")
            or not np.isfinite(proxy).all()
            or max(self.group) >= len(proxy)
        ):
            raise ValueError("Invalid model")
        years = self.gap / 10
        age = (self.age - 70) / 10
        cols = [years]
        if model != "drift":
            cols.extend(
                [
                    years * age,
                    years * (odds(self.start) - logit(0.05)),
                    years * (years - 1),
                ]
            )
        if model in ("linked", "group", "serial", "serial_linked"):
            onehot = np.eye(len(proxy))[self.group]
            cols.extend([onehot * years[:, None], onehot * (years * age)[:, None]])
        if model in ("linked", "proxy", "serial_linked"):
            trait = proxy[self.group]
            cols.extend([years * trait, years * age * trait])
        if model in ("serial", "serial_linked"):
            change = odds(self.start) - odds(self.past)
            cols.extend([change, change * self.gap / self.elapsed])
        return np.column_stack(cols)


@dataclass(frozen=True)
class History(Series):
    past: np.ndarray
    elapsed: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        if min(self.elapsed) <= 0 or min(self.past) < 0 or max(self.past) > 1:
            raise ValueError("Invalid earlier visit")

    def subset(self, mask):
        return History(*(x[mask] for x in vars(self).values()))


class Weights:
    """Total weight one per original person, before normalizing across people."""

    def __init__(self, a):
        self.people, self.index, n = np.unique(
            a.person, return_inverse=True, return_counts=True
        )
        self.n = len(n)
        self.unit = 1 / n[self.index]
        # For exact deletion use only the diagonal blocks of the hat matrix.
        offsets = np.r_[0, np.cumsum(n)[:-1]]
        groups = np.argsort(self.index, kind="stable")
        self.blocks = [
            groups[offsets[n == size, None] + np.arange(size)] for size in np.unique(n)
        ]

    def get(self, copies=None):
        if copies is None:
            return self.unit / self.n
        if (
            copies.shape != (self.n,)
            or (copies < 0).any()
            or not np.isfinite(copies).all()
            or copies.sum() <= 0
        ):
            raise ValueError("Invalid weights")
        return self.unit * copies[self.index] / copies.sum()

    def draw(self, rng):
        return rng.multinomial(self.n, np.full(self.n, 1 / self.n))


def fit(x, y, w, blocks, penalties=GRID):
    """Ridge on forecast errors. Hold regularization scale fixed across deletions."""
    if (penalties <= 0).any() or not len(penalties):
        raise ValueError("Invalid penalty")
    reg = np.eye(x.shape[1])
    reg[0, 0] = 0
    inv = np.linalg.inv((x.T * w) @ x + penalties[:, None, None] * reg)
    betas = inv @ ((x.T * w) @ y)
    if len(penalties) == 1:
        return betas[0], penalties[0]
    residual = y - betas @ x.T
    loss = np.zeros(len(penalties))
    for idx in blocks:
        width = idx.shape[1]
        z = x[idx]
        hat = (z[None, :, :, :] @ inv[:, None, :, :]) @ z.transpose(0, 2, 1)
        hat *= w[idx][None, :, None, :]
        left = np.eye(width) - hat
        if width == 1:
            err = residual[:, idx[:, 0]] / left[:, :, 0, 0]
        else:
            err = np.linalg.solve(left, residual[:, idx, None])[..., 0].reshape(
                len(penalties), -1
            )
        loss += (err**2) @ w[idx.ravel()]
    j = np.argmin(loss)
    return betas[j], penalties[j]


class Transfer:
    def __init__(self, a, b, proxy):
        self.src = a
        self.test = b
        self.proxy = proxy
        self.train = Weights(a)
        self.target = Weights(b)
        self.delta = odds(a.end) - odds(a.start)
        self.offset = odds(b.start)
        models = MODELS + (
            ("serial", "serial_linked")
            if isinstance(a, History) and isinstance(b, History)
            else ()
        )
        self.design = {k: (a.features(proxy, k), b.features(proxy, k)) for k in models}

    def predict(self, train=None, models=MODELS, fixed=None):
        w = self.train.get(train)
        if len(set(self.src.person[w > 0])) < 2:
            raise ValueError("Too few people")
        pred = {"repeat": self.offset}
        tune = {}
        for k in models:
            x, z = self.design[k]
            beta, p = fit(
                x,
                self.delta,
                w,
                self.train.blocks,
                GRID if fixed is None or k == "drift" else np.array([fixed]),
            )
            pred[k] = self.offset + z @ beta
            tune[k] = p
        return pred, tune

    def scores(self, pred, test=None, raw=False, balanced=False):
        w = self.target.get(test)
        if balanced:
            w = w / np.bincount(self.test.group, weights=w)[self.test.group]
            w = w / w.sum()
        if raw:
            return {k: w @ ((expit(z) - self.test.end) ** 2) for k, z in pred.items()}
        return {k: w @ ((z - odds(self.test.end)) ** 2) for k, z in pred.items()}
