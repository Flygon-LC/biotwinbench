"""Forecast a separated interval of measured blood change. Statistical research only."""

from dataclasses import dataclass

import numpy as np

SPECS = ("level", "history", "identity", "proxy", "linked", "others")
COMPARE = {
    "history": "level",
    "identity": "history",
    "proxy": "history",
    "linked": "identity",
    "others": "linked",
}
PENALTIES = np.logspace(-3, 2, 6)


@dataclass(frozen=True)
class Panel:
    person: np.ndarray
    group: np.ndarray
    times: np.ndarray
    values: np.ndarray
    others: np.ndarray

    def __post_init__(self):
        n = len(self.person)
        if (
            not n
            or self.times.shape != (n, 4)
            or self.values.shape != (n, 4)
            or self.others.shape != (n, 3)
            or self.group.shape != (n,)
        ):
            raise ValueError("Expected one row per complete history")
        if not all(np.isfinite(a).all() for a in vars(self).values()) or np.any(
            np.diff(self.times, axis=1) <= 0
        ):
            raise ValueError("Nonfinite data or unordered ages")
        if (
            self.values.min() < 0
            or self.values.max() > 1
            or self.group.dtype.kind not in "iu"
            or self.group.min() < 0
        ):
            raise ValueError("Invalid measurements or group")
        if (
            self.person.ndim != 1
            or self.person.dtype.kind not in "iu"
            or not np.array_equal(
                np.unique(self.person), np.arange(len(np.unique(self.person)))
            )
        ):
            raise ValueError("Expected dense person indices")

    @property
    def size(self):
        return int(self.person.max()) + 1

    def weights(self, counts=None):
        c = np.ones(self.size) if counts is None else np.asarray(counts, float)
        if (
            c.shape != (self.size,)
            or np.any(c < 0)
            or not np.isfinite(c).all()
            or c.sum() <= 0
        ):
            raise ValueError("Invalid person weights")
        return (c / c.sum() / np.bincount(self.person))[self.person]

    def rates(self, raw=False):
        return np.diff(transform(self.values, raw), axis=1) / np.diff(
            self.times, axis=1
        )

    def designs(self, association, raw=False):
        return designs(
            self.times[:, :2],
            self.values[:, :2],
            self.group,
            self.others,
            association,
            raw,
        )


def transform(x, raw):
    return x if raw else np.arcsinh(x / 0.005)


def designs(times, values, group, others, association, raw=False):
    if (
        times.shape != values.shape
        or times.shape[1] != 2
        or np.any(times[:, 1] <= times[:, 0])
    ):
        raise ValueError("Exactly two ordered observations required")
    t = times[:, 1] - times[:, 0]
    a, b = transform(values, raw).T
    basic = np.column_stack([times[:, 1], t, b])
    past = np.column_stack([basic, a, (b - a) / t])
    extended = np.column_stack([past, association[group]])
    g = np.eye(len(association))[group]
    return {
        "level": (basic, None),
        "history": (past, None),
        "identity": (past, g),
        "proxy": (extended, None),
        "linked": (extended, g),
        "others": (np.column_stack([extended, others]), g),
    }


def standard(x, w):
    delta = x - w @ x
    sd = np.sqrt(w @ (delta**2))
    return np.divide(delta, sd, out=np.zeros_like(delta), where=sd > 1e-10)


def matrices(design, w):
    x, g = design
    z = standard(x, w)
    linear = z if g is None else np.column_stack([z, g])
    yield standard(linear, w)
    i, j = np.triu_indices(z.shape[1])
    parts = [linear, z[:, i] * z[:, j]]
    if g is not None:
        parts.append((z[:, :, None] * g[:, None, :]).reshape(len(z), -1))
    yield standard(np.column_stack(parts), w)


def path(design, y, w, rows):
    # y and w are training vectors. Evaluation rows have no targets in y.
    w = w / w.sum()
    mu = w @ y
    scores = [np.full((int(rows.sum()), 1), mu)]
    for z in matrices(design, np.pad(w, (0, len(rows) - len(w)))):
        train = z[: len(w)]
        keep = w > 0
        u = train[keep] * np.sqrt(w[keep, None])
        v = (y[keep] - mu) * np.sqrt(w[keep])
        gram = u.T @ u if u.shape[1] <= len(u) else u @ u.T
        eig, q = np.linalg.eigh(gram)
        c = q.T @ (u.T @ v if u.shape[1] <= len(u) else v)
        slopes = q @ (c[:, None] / (np.maximum(eig, 0)[:, None] + PENALTIES))
        if u.shape[1] > len(u):
            slopes = u.T @ slopes
        scores.append(mu + z[rows] @ slopes)
    return np.column_stack(scores)


def predict(source, target, y, person, weights, seed=6001, fixed=None):
    """Choose among intercept and twelve ridge fits with person-held-out loss."""
    n = len(y)
    if n != len(source[0]) or len(person) != n or weights.shape != (n,):
        raise ValueError("Invalid training arrays")
    groups = np.unique(person[weights > 0])
    if len(groups) < 5:
        raise ValueError("Need five training people")
    fold = np.full(person.max() + 1, -1)
    fold[groups] = np.random.default_rng(seed).permutation(len(groups)) % 5
    split = fold[person] if fixed is None else np.asarray(fixed)
    if (
        split.shape != (n,)
        or set(split[weights > 0]) != set(range(5))
        or len(set(zip(person, split, strict=True))) != len(set(person))
    ):
        raise ValueError("Invalid splits")
    loss = np.zeros(13)
    for k in range(5):
        hold = split == k
        pred = path(source, y, weights * (~hold), hold)
        loss += weights[hold] @ ((pred - y[hold, None]) ** 2)
    pick = int(loss.argmin())
    both = tuple(
        None if a is None else np.vstack([a, b])
        for a, b in zip(source, target, strict=True)
    )
    out = path(both, y, weights, np.arange(len(both[0])) >= n)
    return out[:, pick], pick
