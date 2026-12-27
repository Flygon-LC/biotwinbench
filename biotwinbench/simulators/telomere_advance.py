"""Categorical telomere-maintenance state transitions from aggregate chart counts.

The inner leave-one-out sweep uses the ridge deletion identity. All probabilities
are projected onto a simplex before evaluation. The outer fold is always a person.
"""

import numpy as np

GRID = np.array([0.001, 0.01, 0.1, 1.0, 10.0])


def simplex(v):
    v = np.asarray(v, float)
    if v.ndim < 1 or v.shape[-1] < 2 or not np.isfinite(v).all():
        raise ValueError("Bad state scores")
    a = np.sort(v, axis=-1)[..., ::-1]
    border = (a.cumsum(axis=-1) - 1) / np.arange(1, v.shape[-1] + 1)
    index = np.sum(a > border, axis=-1, keepdims=True) - 1
    return np.maximum(0, v - np.take_along_axis(border, index, axis=-1))


def encode(v, n):
    if v.ndim != 1 or v.dtype.kind not in "iu" or np.any(v < 0) or np.any(v >= n):
        raise ValueError("Invalid category")
    return np.eye(n)[v]


def inputs(start, hist, marker):
    # Deliberately no chart order, relapse flags or follow-up attributes.
    if len({len(start), len(hist), len(marker)}) != 1:
        raise ValueError("Column sizes")
    h = encode(hist, 6)
    st = encode(start, 4)
    encode(marker, 4)
    return {
        "history": st,
        "histology": h,
        "cross": (h[:, :, None] * st[:, None, :]).reshape(len(h), -1),
        "alt": (start[:, None] & 1).astype(float),
        "tel": (start[:, None] >> 1).astype(float),
        "atrx": (marker[:, None] & 1).astype(float),
        "promoter": (marker[:, None] >> 1).astype(float),
    }


def design(features, terms):
    return np.column_stack([features[name] for name in terms.split()])


def nested(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, d = x.shape
    if n < 4 or y.ndim != 2 or y.shape[0] != n or not np.isfinite(x).all():
        raise ValueError("Bad training shape")
    others = np.nonzero(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)
    z = x[others]
    m = z.mean(axis=1, keepdims=True)
    z -= m
    response = y[others]
    avg = response.mean(axis=1, keepdims=True)
    xt = z.transpose(0, 2, 1)
    gram = xt @ z
    rhs = xt @ (response - avg)
    outer = []
    risks = []
    for strength in [*GRID, None]:
        if strength is None:
            inner = (avg * (n - 1) - response) / (n - 2)
            pred = avg
        else:
            # For each outer split, compute every inner prediction after
            # deleting the validation row. Intercept leverage is 1/(n-1).
            inv = np.linalg.inv(gram + (n - 2) * strength * np.eye(d))
            h = z @ inv
            leverage = 1 / (n - 1) + np.sum(h * z, axis=-1, keepdims=True)
            inner = response + (avg + h @ rhs - response) / (1 - leverage)
            beta = np.linalg.solve(gram + (n - 1) * strength * np.eye(d), rhs)
            pred = avg + (x[:, None, :] - m) @ beta
        risks.append(((simplex(inner) - response) ** 2).sum((1, 2)))
        outer.append(simplex(pred[:, 0]))
    best = len(GRID) - np.argmin(risks[::-1], axis=0)
    return np.array(outer)[best, np.arange(n)]


def brier(y, p):
    if (
        np.shape(y) != np.shape(p)
        or np.min(p) < -1e-10
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Invalid probabilities")
    return np.square(y - p).sum(axis=1)


def prevalence(y):
    return (y.sum(0) - y) / (len(y) - 1)


def external(counts, marker):
    if counts.shape != (4, 4) or counts.min() < 0 or counts.sum() <= 0:
        raise ValueError("Invalid counts")
    p = counts.sum(0) / counts.sum()
    by = (counts + 4 * p) / (counts.sum(1, keepdims=True) + 4)
    return np.broadcast_to(p, (len(marker), 4)), encode(marker, 4) @ by


def retain(first, observed, prior, weight=None):
    """Retain some of the first measurement and revert the rest to a reference.

    The initial probabilities may be estimated on a separate series or computed
    inside each outer training set. Copies of each person stay together.
    """
    if weight is None:
        weight = np.ones(len(first))
    v = first - prior
    dot = np.sum(v * (observed - prior), axis=1) * weight
    sq = np.sum(v * v, axis=1) * weight
    a = dot.sum() - dot
    b = sq.sum() - sq
    rate = np.clip(np.divide(a, b, out=np.zeros_like(a), where=b > 1e-10), 0, 1)
    return prior + rate[:, None] * v, rate


def pooled_retention(first, observed, weight):
    """Re-estimate a constant reference and common retention leaving out each donor."""
    n = weight.sum() - weight
    if n.min() <= 0:
        raise ValueError("Need distinct people")

    def mean(v):
        z = weight[:, None] * v
        return (z.sum(0) - z) / n[:, None]

    base = mean(observed)
    dot = mean((first * observed).sum(1, keepdims=True))[:, 0]
    b = 1 - (base**2).sum(1)
    a = dot - (mean(first) * base).sum(1)
    rate = np.clip(np.divide(a, b, out=np.zeros_like(a), where=b > 1e-10), 0, 1)
    return base + rate[:, None] * (first - base), base


def independent(alt, tel):
    """Product distribution ordered as neither, ALT only, telomerase only, both."""
    return np.column_stack(
        [(1 - alt) * (1 - tel), alt * (1 - tel), (1 - alt) * tel, alt * tel]
    )


def by_state(first, observed, weight):
    """Nested ridge for one four-level category with integer bootstrap weights.

    For each held-out pair of levels (start, outcome), remove every copy of
    that person from the training contingency table. Repeat for each inner
    validation person and use weighted held-out Brier loss to select lambda.
    """
    w = np.asarray(weight)
    if (
        w.shape != first.shape
        or (w < 0).any()
        or not np.any(w > 0)
        or np.sum(w > 0) < 3
    ):
        raise ValueError("Weights require at least three distinct observations")
    groups = first * 4 + observed
    counts = np.bincount(groups, weights=w, minlength=16)
    unique, ix, inverse, size = np.unique(
        np.column_stack([groups, w]),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    g = unique[:, 0].astype(int)
    copies = unique[:, 1]
    delete = copies[:, None] * np.eye(16)[g]
    train = counts - delete
    inner = train[:, None, :] - delete[None, :, :]
    valid_weight = size * copies - np.diag(copies)
    inner[valid_weight == 0] = counts

    def candidates(table, target):
        tab = table.reshape(*table.shape[:-1], 4, 4)
        n = tab.sum(-1, keepdims=True)
        total = n.sum(-2, keepdims=True)
        lam = total[..., None, :, :] * GRID[:, None, None]
        inv = 1 / (n[..., None, :, :] + lam)
        intercept = (inv * tab[..., None, :, :]).sum(-2, keepdims=True) / (
            inv * n[..., None, :, :]
        ).sum(-2, keepdims=True)
        means = inv * (tab[..., None, :, :] + lam * intercept)
        p = (means * encode(target, 4)[:, None, :, None]).sum(-2)
        return np.concatenate([p, tab.sum(-2, keepdims=True) / total], axis=-2)

    loss = np.sum(
        (candidates(inner, first[ix]) - encode(observed[ix], 4)[:, None, :]) ** 2,
        axis=-1,
    )
    score = (loss * valid_weight[:, :, None]).sum(1)
    best = len(GRID) - np.argmin(score[:, ::-1], axis=-1)
    return candidates(train, first[ix])[np.arange(len(ix)), best][inverse]
