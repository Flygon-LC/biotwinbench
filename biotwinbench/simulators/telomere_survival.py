"""Discrete survival projections with nested predictors for research on groups."""

from dataclasses import dataclass

import numpy as np

from .telomere_course import shortness

MODELS = (
    "background",
    "blood",
    "chemistry",
    "routine",
    "rank",
    "blood_rank",
    "chemistry_rank",
    "routine_rank",
    "routine_raw",
    "flex",
    "flex_raw",
    "linked",
    "linked_raw",
)
PENALTIES = (0.0003, 0.003, 0.03)


def events(y):
    """Cumulative event flags to at-risk intervals and conditional events."""
    if y.ndim != 2 or not np.isin(y, [0, 1]).all() or np.any(y[:, 1:] < y[:, :-1]):
        raise ValueError("Expected cumulative binary indicators")
    risk = np.column_stack([np.ones(len(y), bool), y[:, :-1] == 0])
    return risk, y[risk]


def logistic(z, y, penalty, steps):
    """Ridge logistic regression with an unpenalized baseline for each step."""
    if (
        z.shape[0] != len(y)
        or penalty <= 0
        or not np.isfinite(z).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Bad fit inputs")
    b = np.zeros(z.shape[1])
    ridge = np.full(b.shape, len(y) * float(penalty))
    ridge[:steps] = 0
    for _ in range(45):
        p = 1 / (1 + np.exp(-np.clip(z @ b, -45, 45)))
        grad = z.T @ (p - y) + ridge * b
        if np.max(abs(grad)) < 1e-9 * len(y):
            return b
        H = (z.T * (p * (1 - p))) @ z + np.diag(ridge)
        b -= np.linalg.solve(H, grad)
    raise ArithmeticError("No convergence")


def cumulative(h):
    if h.ndim != 2 or not np.isfinite(h).all() or np.any((h > 1) | (h < 0)):
        raise ValueError("Invalid conditional probabilities")
    return 1 - np.cumprod(1 - h, axis=1)


@dataclass
class Reference:
    limits: np.ndarray
    demographics: np.ndarray
    ratios: np.ndarray

    @classmethod
    def fit(cls, x):
        validate(x)
        limits = np.quantile(x, [0.01, 0.99], axis=0)
        limits[:, [1, 3, 4]] = [[0, 0, 0], [1, 1, 1]]
        a = x.clip(*limits)
        return cls(limits, a[:, :2], a[:, -1])

    def values(self, x):
        validate(x)
        a = x.clip(*self.limits)
        r = shortness(self.ratios, self.demographics, a[:, -1], a[:, :2])
        a[:, 5:] = np.log(a[:, 5:])
        return np.column_stack([a, r])


def validate(x):
    if (
        x.ndim != 2
        or x.shape[1] != 18
        or not len(x)
        or not np.isfinite(x).all()
        or np.any(x[:, 5:] <= 0)
    ):
        raise ValueError("Invalid survey predictors")


def features(a, mode, steps):
    if mode not in MODELS or steps not in (1, 3):
        raise ValueError("Unknown model or interval count")
    panels = []
    for j in range(steps):
        age = (a[:, 0] + 5 * j - 60) / 10
        sex, bmi, former, current = a[:, 1:5].T
        z = [age, age**2, sex, age * sex, bmi, bmi**2, former, current]
        tests = a[:, 5:17]
        if mode.startswith("blood"):
            z.extend(tests[:, :6].T)
        elif mode.startswith("chemistry"):
            z.extend(tests[:, 6:].T)
        elif mode.startswith(("routine", "flex", "linked")):
            z.extend(tests.T)
        if mode.startswith(("flex", "linked")):
            z.extend((tests**2).T)
            z.extend(tests.T * age)
        if mode.endswith(("_raw", "rank")) or mode == "linked":
            measure = a[:, -2 if mode.endswith("_raw") else -1]
            z.append(measure)
            if mode == "flex_raw":
                z.extend([measure**2, age * measure])
            if mode.startswith("linked"):
                z.extend([age * measure, *(tests.T * measure)])
        panels.append(np.column_stack(z))
    return np.stack(panels, axis=1)


def pair(train, test, y, mode):
    n, h = y.shape
    if len(train) != n:
        raise ValueError("Training rows must match labels")
    risk, target = events(y)

    def encode(x):
        return np.column_stack(
            [
                np.tile(np.eye(h), (len(x), 1)),
                features(x, mode, h).reshape(len(x) * h, -1),
            ]
        )

    a = encode(train)[risk.ravel()]
    b = encode(test)
    mean = a[:, h:].mean(0)
    sd = a[:, h:].std(0)
    for x in (a, b):
        x[:, h:] = (x[:, h:] - mean) / np.where(sd > 1e-10, sd, 1)

    def forecast(penalty):
        beta = logistic(a, target, penalty, h)
        return predict(b, beta, h), beta

    return forecast, (mean, sd)


def predict(x, beta, steps):
    return cumulative(
        (1 / (1 + np.exp(-np.clip(x @ beta, -45, 45)))).reshape(-1, steps)
    )


ROUTINE = (
    "background",
    "blood",
    "chemistry",
    "routine",
    "flex",
    "blood_flex",
    "chemistry_flex",
    "blood_hinge",
    "chemistry_hinge",
    "routine_hinge",
    "interaction",
)


def routine_design(train, test):
    """Only the first 17 columns are needed. A telomere reading is never inferred."""
    if any(
        x.ndim != 2
        or x.shape[1] not in (17, 18)
        or not np.isfinite(x[:, :17]).all()
        or np.any(x[:, 5:17] <= 0)
        for x in (train, test)
    ):
        raise ValueError("Expected routine readings")
    limits = np.quantile(train[:, :17], [0.01, 0.99], axis=0)
    limits[:, [1, 3, 4]] = [[0, 0, 0], [1, 1, 1]]

    def encode(x):
        a = x[:, :17].clip(*limits)
        a[:, 5:] = np.log(a[:, 5:])
        return a

    return encode(train), encode(test)


def richer(a, mode, knots):
    if mode not in ROUTINE:
        raise ValueError("Unknown routine predictor set")
    if mode in MODELS:
        return features(a, mode, 3)
    base = mode.split("_")[0]
    if base == "interaction":
        base = "routine"
    x = features(a, base, 3)
    cols = {"blood": slice(0, 6), "chemistry": slice(6, 12), "routine": slice(0, 12)}[
        base
    ]
    markers = a[:, 5:17][:, cols]
    result = []
    for j in range(3):
        ss = [x[:, j], markers**2, markers * x[:, j, 0, None]]
        if mode.endswith("hinge"):
            ss.extend(np.maximum(0, markers - h[cols]) for h in knots)
        if mode == "interaction":
            # Center at training medians so products carry less main-effect signal.
            q = markers - knots[1]
            ss.append((q[:, :6, None] * q[:, None, 6:]).reshape(len(a), 36))
        result.append(np.column_stack(ss))
    return np.stack(result, axis=1)


def routine_pair(a, b, y, mode):
    cuts = np.quantile(a[:, 5:17], [0.2, 0.5, 0.8], axis=0)
    mask, target = events(y[:, :3])
    z = richer(a, mode, cuts)[mask]
    mu, sd = z.mean(0), z.std(0)
    sd = np.where(sd > 1e-10, sd, 1)
    mat = np.column_stack([np.eye(3)[np.nonzero(mask)[1]], (z - mu) / sd])

    def fit(penalty):
        beta = logistic(mat, target, penalty, 3)

        def project(x):
            v = beta[:3] + ((richer(x, mode, cuts) - mu) / sd) @ beta[3:]
            return cumulative(1 / (1 + np.exp(-np.clip(v, -45, 45))))

        return project(b), project

    return fit
