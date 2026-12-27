"""A common donor signal and an extra component shared within a region."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

PAIRS = {
    "skin": ("leg", "suprapubic"),
    "colon": ("colon", "sigmoid"),
    "esophagus": ("esophagus", "junction"),
    "brain": ("cerebellum", "hippocampus"),
}
MATE = {a: b for u, v in PAIRS.values() for a, b in ((u, v), (v, u))}
UNPAIRED = ("blood", "pancreas", "stomach", "lung", "thyroid", "kidney", "nerve")
SITES = (*MATE, *UNPAIRED)


def sources(d, target):
    """Reserve both regional containers, then use at most one site per region."""
    mate = MATE[target]
    r = d.readings
    if target not in r or mate not in r or r[target][0] == r[mate][0]:
        return ()
    used = {r[target][0], r[mate][0]}
    picked = [mate]
    for block in (*PAIRS.values(), *((v,) for v in UNPAIRED)):
        if target in block:
            continue
        for k in block:
            if k in r and r[k][0] not in used:
                picked.append(k)
                used.add(r[k][0])
                break
    return tuple(picked) if len(picked) >= 3 else ()


@dataclass(frozen=True)
class RegionalSignal:
    common: float
    related: float

    def __post_init__(self):
        if not 0 <= self.common <= self.related <= 0.95:
            raise ValueError("Invalid tissue correlation")

    @property
    def contrast(self):
        return (self.related - self.common) / (1 - self.common)

    def weights(self, count):
        if count < 1:
            raise ValueError("Expected a partner measurement")
        # inv(C) cov(X,Y) for equicorrelated X with the partner in slot zero.
        slope = self.contrast
        others = (1 - slope) * self.common / (1 + (count - 1) * self.common)
        return slope + others, others

    def predict(self, partner, others):
        a, b = self.weights(1 + len(others))
        return a * partner + b * sum(others)

    @classmethod
    def learn(cls, people, cal):
        pool = [[], []]
        for d in people:
            parts = [[], []]
            for a, b in combinations(d.readings, 2):
                if d.readings[a][0] == d.readings[b][0]:
                    continue
                x, y = cal.residual(d, a), cal.residual(d, b)
                parts[int(MATE.get(a) == b)].append([x * y, (x * x + y * y) / 2])
            for v, g in zip(parts, pool, strict=True):
                if v:
                    g.append(np.mean(v, axis=0))
        if not all(pool):
            raise ValueError("Insufficient coverage")
        raw = []
        for p in pool:
            xy, xx = np.mean(p, axis=0)
            if xx <= 0:
                raise ValueError("No variability")
            raw.append(float(xy / xx))
        common = float(np.clip(raw[0], 0, 0.95))
        return cls(common, float(np.clip(raw[1], common, 0.95)))


def contrasts(d, cal):
    """Use different organs within a donor, keeping all four containers distinct."""
    r = d.readings
    for one, two in combinations(PAIRS, 2):
        a, b = PAIRS[one]
        c, e = PAIRS[two]
        keys = (a, b, c, e)
        if all(k in r for k in keys) and len({r[k][0] for k in keys}) == 4:
            u, v, w, z = (cal.residual(d, k) for k in keys)
            yield one, two, u - w, v - z


def reserve_sources(d, target):
    """Exclude all new targets and the target's container from the evidence."""
    if target in SITES or target not in d.readings:
        raise ValueError("Need a reserved target")
    used = {d.readings[target][0]}
    picked = []
    for block in (*((v,) for v in UNPAIRED), *PAIRS.values()):
        for site in block:
            if site in d.readings and d.readings[site][0] not in used:
                used.add(d.readings[site][0])
                picked.append(site)
                break
    return tuple(picked) if len(picked) >= 3 else ()


def infer(values, weights, robust=True):
    """Mean of a standard-normal donor state under unit-variance site models."""
    x, w = np.asarray(values, float), np.asarray(weights, float)
    if (
        w.ndim != 1
        or not len(w)
        or x.ndim < 1
        or x.shape[-1] != len(w)
        or not np.isfinite(x).all()
        or not np.all((w >= 0) & (w <= 0.9))
    ):
        raise ValueError("Incompatible signals")
    var = 1 - w * w
    if not robust:
        return (x @ (w / var)) / (1 + np.sum(w * w / var))
    grid = np.arange(-8.0, 8.001, 0.05)
    logp = -0.5 * grid**2 - 3 * np.log1p(
        (x[..., None, :] - grid[:, None] * w) ** 2 / (3 * var)
    ).sum(-1)
    p = np.exp(logp - logp.max(axis=-1, keepdims=True))
    return p @ grid / p.sum(axis=-1)


def loadings(people, calibrators, common):
    if common <= 0:
        raise ValueError("Expected positive shared correlation")
    prior = np.sqrt(common)
    out = {}
    for k, cal in calibrators.items():
        scores = []
        for d in people:
            if k not in d.readings:
                continue
            xs = [
                calibrators[s].residual(d, s)
                for s in SITES
                if s in d.readings
                and MATE.get(k) != s
                and d.readings[s][0] != d.readings[k][0]
            ]
            if xs:
                scores.append(cal.residual(d, k) * np.mean(xs))
        out[k] = float(
            np.clip((sum(scores) / prior + 40 * prior) / (len(scores) + 40), 0, 0.9)
        )
    return out
