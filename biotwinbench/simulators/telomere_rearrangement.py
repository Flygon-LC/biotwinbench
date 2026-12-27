"""Study-level order predictions with separately tuned refits for each model."""

import numpy as np
from scipy.stats import rankdata

GRID = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
MODES = ("base", "host", "tumor", "ratio", "both", "link", "alone", "flex", "flex_link")


def rank(v):
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Malformed measurement")
    return (rankdata(v) - 0.5) / len(v) - 0.5


def split(n, seed):
    return np.random.default_rng(seed).permutation(n) % 5


class Batch:
    def __init__(self, raw, site, *, alt=False, cna=False):
        if site not in ("uk", "spain") or site == "spain" and (alt or cna):
            raise ValueError("Unknown assay")
        self.uk = site == "uk"
        if alt:
            raw = raw[(raw[:, 6:8] > 0).all(axis=1)]
        self.context = raw[:, 8 if self.uk else 7 :]
        t, h = raw[:, 6:8].T if alt else raw[:, 3:5].T
        if min(h.min(), t.min()) <= 0 or np.any(raw[:, :3] < 0):
            raise ValueError("Invalid input")
        self.t, self.h = rank(t), rank(h)
        self.r = rank(np.log(t) - np.log(h))
        self.sub = rank(raw[:, 1])
        self.sig = raw[:, 2] > 0
        self.base = np.column_stack([self.sub, rank(raw[:, 2]), self.sig])
        self.y = rank(raw[:, 5 if cna else 0])
        self.n = len(raw)
        self.folds = split(self.n, 227041)
        self.strata = self.sig.astype(int) * 3 + np.minimum(
            2, ((self.sub + 0.5) * 3).astype(int)
        )

    def features(self, key, local=False, shuffle=None):
        t = self.t if shuffle is None else self.t[shuffle]
        parts = [self.base]
        if key in ("host", "both", "link", "flex", "flex_link"):
            parts.append(self.h)
        if key in ("tumor", "both", "link", "flex", "flex_link"):
            parts.append(t)
        if key == "alone":
            parts = [t]
        if key == "ratio":
            parts.append(self.r)
        if key not in MODES:
            raise ValueError("Unknown comparison")
        x = np.column_stack(parts)
        if key in ("flex", "flex_link"):
            # Binary presence squared is identical to presence.
            x = np.column_stack(
                [x]
                + [
                    x[:, a] * x[:, b]
                    for a in range(5)
                    for b in range(a, 5)
                    if (a, b) not in [(0, 4), (2, 2)]
                ]
            )
        if key in ("flex_link", "link"):
            x = np.column_stack([x, self.sub * t])
        if local:
            x = np.column_stack([x, self.context])
        return x

    def permutation(self, rng):
        p = np.arange(self.n)
        for k in np.unique(self.strata):
            where = np.flatnonzero(self.strata == k)
            p[where] = rng.permutation(where)
        return p


def ridge(x, y, w, folds, penalty=None):
    """Center and scale in the fitting split only. Weighted sums keep copies together."""
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(w < 0)
        or w.sum() <= 0
    ):
        raise ValueError("Invalid fit")
    z = np.column_stack([np.ones(len(x)), x, y])

    def solve(g, p):
        g = g / g[..., :1, :1]
        a = g[..., 0, 1:]
        c = g[..., 1:, 1:] - a[..., None, :] * a[..., None]
        xx = c[..., :-1, :-1]
        scale = np.where(
            np.diagonal(xx, axis1=-2, axis2=-1) > 1e-12,
            np.diagonal(xx, axis1=-2, axis2=-1),
            1.0,
        )
        mat = xx + p[..., None, None] * (np.eye(x.shape[1]) * scale[..., None, :])
        r = np.linalg.solve(
            mat, np.broadcast_to(c[..., :-1, -1:], mat.shape[:-1] + (1,))
        )[..., 0]
        intercept = a[..., -1] - np.sum(r * a[..., :-1], axis=-1)
        return np.concatenate([intercept[..., None], r], axis=-1)

    full = (z.T * w) @ z
    if penalty is None:
        q = (folds[None, :] == np.arange(5)[:, None]) * w
        val = (q[:, None, :] * z.T) @ z
        if np.min(val[:, 0, 0]) <= 0:
            raise ValueError("Empty fold")
        b = solve((full - val)[:, None, :, :], GRID)
        e = np.concatenate([b, -np.ones(b.shape[:-1] + (1,))], axis=-1)
        cost = np.sum((e @ val) * e, axis=(0, 2))
        penalty = GRID[cost.argmin()]
    return solve(full, np.asarray(penalty)), float(penalty)


def predict(b, x):
    return x @ b[1:] + b[0]


def within(st, key):
    f = st.features(key, local=True)
    out = np.empty(st.n)
    for j in range(5):
        test = st.folds == j
        coef, _ = ridge(f, st.y, (~test).astype(float), split(st.n, 27 + j))
        out[test] = predict(coef, f[test])
    return out


def concordance(y, p):
    i, j = np.where(y[:, None] > y)
    if not len(i):
        raise ValueError("Constant outcome")
    return float(np.mean((p[i] > p[j]) + 0.5 * (p[i] == p[j])))
