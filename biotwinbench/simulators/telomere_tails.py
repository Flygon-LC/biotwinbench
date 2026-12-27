"""Compare lower-tail enrichment on chromosome sides or assembled copies."""

from dataclasses import dataclass

import numpy as np

SIDES = (*range(1, 13), *range(16, 21))
MODELS = {
    "technical": list(range(5)),
    "assembly": list(range(6)),
    "mean": list(range(7)),
    "pooled": list(range(14)),
    "linked": list(range(15)),
    "curve": [14],
    "length": list(range(6, 14)),
    "length_curve": list(range(6, 15)),
}
GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def contrast(copies, fraction=0.25):
    """Equal mass per copy. Return conditional share difference with exact tie handling."""
    if len(copies) not in (2, 4) or not 0 < fraction < 1:
        raise ValueError("Expected two or four copies and an interior fraction")
    x = np.concatenate(copies)
    if any(not len(a) for a in copies) or not np.isfinite(x).all():
        raise ValueError("Missing span")
    w = np.concatenate([np.full(len(a), 1 / len(a) / len(copies)) for a in copies])
    rank = x.argsort()
    edge = x[rank[min(len(x) - 1, np.searchsorted(w[rank].cumsum(), fraction))]]
    split = (fraction - w[x < edge].sum()) / w[x == edge].sum()
    matched = w * ((x < edge) + split * (x == edge))
    left = sum(map(len, copies[: len(copies) // 2]))
    return 2 * (matched[:left].sum() - matched[left:].sum())


def simulate(locations, fraction=0.25, scale=0.35):
    """Integrate a log-logistic mixture up to the common lower quantile."""
    mu = np.asarray(locations, float)
    if (
        mu.shape not in ((2,), (4,))
        or not np.isfinite(mu).all()
        or not 0 < fraction < 1
        or scale <= 0
    ):
        raise ValueError("Bad mixture")
    offset = scale * np.log(fraction / (1 - fraction))
    lo, hi = mu.min() + offset, mu.max() + offset
    for _ in range(48):
        mid = (lo + hi) * 0.5
        prob = 1 / (1 + np.exp((mu - mid) / scale))
        if prob.mean() < fraction:
            lo = mid
        else:
            hi = mid
    a, b = prob.reshape(2, -1)
    return a.mean() - b.mean()


def features(copies, fraction):
    """Only the source instrument and assembly enter the forecast."""

    def side(block):
        data = np.vstack(block)
        size, flank = np.quantile(data[:, 1:3], [0.5, 0.75], axis=0).T
        v = data[:, 0]
        return np.log1p(
            [
                len(v),
                *size,
                *flank,
                np.mean([x[0, 6] for x in block]),
                v.mean(),
                v.std(),
                *np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]),
            ]
        )

    half = len(copies) // 2
    x = [a[:, 0] for a in copies]
    mu = [np.log1p(np.quantile(a, 0.75)) for a in x]
    return np.r_[
        side(copies[:half]) - side(copies[half:]),
        contrast(x, fraction),
        simulate(mu, fraction),
    ]


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    content: np.ndarray
    sample: np.ndarray
    chromosome: np.ndarray
    sides: bool
    fraction: float

    def design(self, model):
        x = self.x[:, MODELS[model]]
        if self.sides:
            x = np.column_stack(
                [x, np.ones(len(x)), self.chromosome[:, None] == np.asarray(SIDES)]
            )
        return x


def make(data, sides, minimum=5, fraction=0.25):
    rows = []
    for i, (src, dest, shared) in enumerate(data):
        available = {
            k
            for k in src.keys() & dest.keys()
            if min(len(src[k]), len(dest[k])) >= minimum
        }
        if sides:
            sets = [[(c, k, h) for k in (b"-", b"+") for h in (1, 2)] for c in SIDES]
        else:
            sets = [[(c, k, 1), (c, k, 2)] for c, k, h in sorted(available) if h == 1]
        valid = [s for s in sets if available.issuperset(s)]
        if len(valid) < 3:
            continue
        for keys in valid:
            x = features([src[k] for k in keys], fraction)
            y, z = (contrast([dest[k][:, j] for k in keys], fraction) for j in (0, 4))
            rows.append((x, y, z, i, keys[0][0]))
    if not rows:
        raise ValueError("No eligible pairs")
    return Panel(*(np.asarray(a) for a in zip(*rows, strict=True)), sides, fraction)


def weights(g):
    _, index, n = np.unique(g, return_inverse=True, return_counts=True)
    return 1 / (len(n) * n[index])


def ridge(x, y, g, penalties=GRID):
    w = weights(g)
    s = np.sqrt(w @ (x * x))
    s[s < 1e-10] = 1
    u = x / s
    gram = u.T @ (w[:, None] * u)
    rhs = u.T @ (w * y)
    return np.stack(
        [np.linalg.solve(gram + a * np.eye(len(s)), rhs) / s for a in penalties], axis=1
    )


def fit(train, model):
    x, y = train.design(model), train.y
    _, i = np.unique(train.sample, return_inverse=True)
    if i.max() < 2:
        raise ValueError("Need three or more development samples")
    folds = i % 5
    estimates = np.empty((len(x), len(GRID)))
    for f in np.unique(folds):
        keep = folds != f
        estimates[~keep] = x[~keep] @ ridge(x[keep], y[keep], train.sample[keep])
    penalty = GRID[(weights(train.sample) @ ((y[:, None] - estimates) ** 2)).argmin()]
    return ridge(x, y, train.sample, [penalty])[:, 0], penalty


def predict(test, fits):
    bound = 2 * min(test.fraction, 1 - test.fraction)
    return {
        "equal": np.zeros(len(test.sample)),
        "raw": test.x[:, -1],
        **{
            name: np.clip(test.design(name) @ b, -bound, bound)
            for name, (b, _) in fits.items()
        },
    }
