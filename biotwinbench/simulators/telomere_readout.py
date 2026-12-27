"""Transport a telomere reading across measurement settings. No clinical use."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Study:
    name: str
    country: str
    trf: bool
    years: float
    age: float
    blind: bool
    n: int
    smokers: int
    first: float
    later: float
    sd0: float
    sd1: float
    correlation: float

    def __post_init__(self):
        values = self.first, self.later, self.sd0, self.sd1, self.years, self.age
        if not (
            self.n > 1
            and 0 <= self.smokers <= self.n
            and -1 <= self.correlation <= 1
            and all(np.isfinite(x) and x > 0 for x in values)
        ):
            raise ValueError("Invalid cohort summary")

    @property
    def slope(self):
        return self.correlation * self.sd1 / self.sd0

    @property
    def drift(self):
        return (self.later - self.first) / self.sd0

    def loss(self, b, shift=0.0):
        """MSE in population baseline variance units. SDs are sample SDs."""
        return (
            (self.sd1 / self.sd0) ** 2 * (1 - self.correlation**2)
            + (b - self.slope) ** 2
            + (self.drift - shift) ** 2 * self.n / (self.n - 1)
        )


def combine(groups):
    """Pool (n, mean, sample SD) triples including between-group variation."""
    if not groups or any(
        n < 1 or s < 0 or not np.isfinite([m, s]).all() for n, m, s in groups
    ):
        raise ValueError("Invalid stratum")
    n = sum(row[0] for row in groups)
    if n < 2:
        raise ValueError("Need two observations")
    m = sum(k * x for k, x, _ in groups) / n
    v = sum((k - 1) * s * s + k * (x - m) ** 2 for k, x, s in groups) / (n - 1)
    return m, v**0.5


def family_weight(r, s, a):
    """Compute own weight from same-person, cross-twin and within-lab moments."""
    if not all(-1 <= v <= 1 for v in (r, s, a)) or 1 + r <= abs(s + a):
        raise ValueError("Invalid history covariance")
    pair = np.array([[1 + r, s + a], [s + a, 1 + r]]) / 2
    weights = np.linalg.solve(pair, [r, s])
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("This model requires a convex blend")
    return float(weights[0] / weights.sum())


def grouped(x, y, groups, weight):
    """Group sums of moments, preserving fractional weights for family members."""
    z = np.column_stack([np.ones(len(x)), x, y])
    out = np.zeros((np.max(groups) + 1, z.shape[1], z.shape[1]))
    np.add.at(out, groups, z[:, :, None] * z[:, None, :] * weight[:, None, None])
    return out


def forecast(x, train, penalty=1.0):
    """Solve batched, centered ridge fits with training-only predictor scaling.

    train[...,0,0] is total weight. Columns in train are (1, predictors, y).
    x has one row per held-out observation, with optional leading batch axes.
    """
    if penalty <= 0 or np.any(train[..., 0, 0] <= 0):
        raise ValueError("Empty fit or invalid penalty")
    mu = train[..., 0, 1:] / train[..., 0, 0, None]
    centered = train[..., 1:, 1:] - train[..., 1:, 0, None] * mu[..., None, :]
    gram = centered[..., :-1, :-1].copy()
    var = gram.diagonal(axis1=-2, axis2=-1) / train[..., 0, 0, None]
    idx = np.arange(gram.shape[-1])
    gram[..., idx, idx] += penalty * np.where(var > 1e-12, var, 1.0)
    coef = np.linalg.solve(gram, centered[..., :-1, -1:])[..., 0]
    return mu[..., -1] + np.sum((x - mu[..., :-1]) * coef, axis=-1)


def study_features(studies):
    return np.array(
        [
            [v.age, v.years, np.log(v.n), float(v.blind), np.log(v.sd0 / v.first)]
            for v in studies
        ]
    )


def transport(studies, count=None, labels=None, *, country=False, extended=False):
    """Refit without the test study (or country) and all its bootstrap copies."""
    n = len(studies)
    label = np.array([v.trf for v in studies]) if labels is None else np.asarray(labels)
    reps = np.ones(n) if count is None else np.asarray(count, float)
    if reps.shape[-1] != n or (reps < 0).any() or label.shape[-1] != n:
        raise ValueError("Invalid training composition")
    keep = ~np.eye(n, dtype=bool)
    if country:
        code = np.array([v.country for v in studies])
        keep = code[:, None] != code
    w = reps[..., None, :] * keep
    matched = w * (label[..., None, :] == label[..., :, None])
    if np.any(matched.sum(-1) == 0):
        raise ValueError("Need another cohort with this method")
    b = np.array([s.slope for s in studies])
    delta = np.array([s.drift / s.years for s in studies])
    same = matched / matched.sum(-1, keepdims=True)
    x = study_features(studies)

    def ridge(z, p=1.0):
        z = np.broadcast_to(
            z, (*np.broadcast_shapes(z.shape[:-1], b.shape), z.shape[-1])
        )
        aug = np.concatenate(
            [np.ones_like(z[..., 0:1]), z, np.broadcast_to(b, z.shape[:-1])[..., None]],
            axis=-1,
        )
        moments = aug[..., None, :] * aug[..., None]
        total = np.einsum("...ij,...jkl->...ikl", w, moments)
        return forecast(z, total, p).clip(0, 1)

    joint = np.concatenate(
        [np.broadcast_to(x, (*label.shape, x.shape[1])), label[..., None]], axis=-1
    )
    slopes = {
        "history": ridge(x),
        "assay": ridge(joint),
        "class": (same @ b).clip(0, 1),
        "pooled": ((w @ b) / w.sum(-1)).clip(0, 1),
        "copy": np.ones(n),
        "mean": np.zeros(n),
    }
    if extended:
        smoke = np.array([s.smokers / s.n for s in studies])
        slopes.update(
            {
                "spread": ridge(x[:, -1:]),
                "time": ridge(x[:, :2]),
                "history_light": ridge(x, 0.1),
                "assay_light": ridge(joint, 0.1),
                "history_heavy": ridge(x, 10.0),
                "assay_heavy": ridge(joint, 10.0),
                "mix": ridge(np.column_stack((x, smoke))),
                "mix_assay": ridge(np.column_stack((joint, smoke))),
                "shift": slopes["class"],
                "oracle": b,
            }
        )
    factor = np.array([s.n / (s.n - 1) for s in studies])
    drift = np.array([s.drift for s in studies])
    floor = np.array([s.loss(s.slope, s.drift) for s in studies])
    losses = {}
    for key, val in slopes.items():
        shift = 0.0
        if key == "shift":
            shift = (same @ delta) * np.array([s.years for s in studies])
        if key == "oracle":
            shift = drift
        losses[key] = floor + (val - b) ** 2 + factor * (drift - shift) ** 2
    return slopes, losses


def mixture_bounds(target, own, shared, weight):
    """Optimistic gain from convex combinations of two *fixed* predictions."""
    if np.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("Invalid weights")
    difference = shared - own

    def mean(x):
        return np.average(x, weights=weight)

    c = mean((own - target) ** 2)
    b = 2 * mean((own - target) * difference)
    a = mean(difference**2)
    if c <= 0:
        raise ValueError("No error left to reduce")
    t = np.clip(-b / (2 * a), 0, 1) if a else 0.0
    return {"quadratic": [a, b, c], "weight": t, "max_gain": -100 * t * (a * t + b) / c}
