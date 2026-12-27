"""Cross-study forecasts of relative blood assay levels. Research use only."""

from itertools import combinations_with_replacement

import numpy as np

GRID = np.array([0.0001, 0.001, 0.01, 0.1, 1.0, 10.0])


def percentile(y):
    """Within-stratum midranks on (0, 1), including ties."""
    x = np.asarray(y, float)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("Need a finite vector")
    _, inverse, n = np.unique(x, return_inverse=True, return_counts=True)
    return ((np.cumsum(n) - n / 2) / len(x))[inverse]


def center(studies, x, scale=False):
    x = np.asarray(x, float)
    if x.ndim not in (1, 2) or len(x) != len(studies) or not np.isfinite(x).all():
        raise ValueError("Unaligned or invalid predictors")
    out = np.zeros_like(x)
    for s in np.unique(studies):
        use = studies == s
        z = x[use] - x[use].mean(0)
        if scale:
            sd = z.std(0)
            z = np.divide(z, sd, out=np.zeros_like(z), where=sd > 1e-10)
        out[use] = z
    return out


def designs(study, base, panels):
    """First five modules are comparators. Last three are plasma, shelterin, polymerase."""
    if panels.shape != (len(base), 8):
        raise ValueError("Expected eight panels")
    immune = np.c_[base, panels[:, :5]]
    plasma = np.c_[immune, panels[:, 5]]
    add = np.c_[plasma, panels[:, 6:]]
    terms = center(
        study,
        np.column_stack(
            [
                panels[:, j] * panels[:, k]
                for j, k in combinations_with_replacement(range(8), 2)
                if (j, k) != (6, 7)
            ]
        ),
    )
    product = center(study, panels[:, 6] * panels[:, 7])
    flex = np.c_[add, terms]
    return {
        "clinical": base,
        "generic": immune,
        "simple": np.c_[base, panels[:, 5]],
        "plasma": plasma,
        "additive": add,
        "linked": np.c_[add, product],
        "flexible": flex,
        "full": np.c_[flex, product],
    }


class Studies:
    """An outer region split with each training study held out for tuning."""

    def __init__(self, study, region):
        self.study = np.asarray(study)
        region = np.asarray(region)
        if region.shape != self.study.shape or self.study.ndim != 1:
            raise ValueError("Invalid strata")
        self.names = np.unique(self.study)
        self.keys = [np.flatnonzero(self.study == s) for s in self.names]
        if any(len(np.unique(region[i])) != 1 for i in self.keys):
            raise ValueError("Each study must belong to exactly one region")
        self.region = np.array([region[i[0]] for i in self.keys])
        self.sites = np.unique(self.region)
        self.folds = {r: np.flatnonzero(self.region != r) for r in self.sites}
        if len(self.sites) < 2 or min(map(len, self.folds.values())) < 2:
            raise ValueError("Insufficient studies to tune on other regions")

    def resample(self, rng):
        w = np.empty(len(self.study), int)
        for rows in self.keys:
            w[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        return w

    def losses(self, errors, weights=None):
        w = np.ones(len(self.study)) if weights is None else np.asarray(weights)
        return np.array(
            [np.average(errors[idx] ** 2, axis=0, weights=w[idx]) for idx in self.keys]
        )

    def average(self, values):
        return np.mean([values[self.region == r].mean(0) for r in self.sites], axis=0)

    def forecast(self, x, y, weights=None, *, frozen=None, penalty_override=None):
        """Origin is the known middle rank. y is centered before calling."""
        w = np.ones(len(self.study)) if weights is None else np.asarray(weights)
        if (
            x.ndim != 2
            or x.shape[0] != len(w)
            or w.shape != y.shape
            or w.shape != self.study.shape
            or np.any(w < 0)
            or not np.isfinite(w).all()
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Nonfinite or incompatible arrays")
        z = np.column_stack([x, y])
        if any(w[i].sum() <= 0 for i in self.keys):
            raise ValueError("Every study needs observations")
        grams = np.stack(
            [z[i].T @ (z[i] * (w[i] / w[i].sum())[:, None]) for i in self.keys]
        )

        def fit(g, pen):
            a, b = g[..., :-1, :-1], g[..., :-1, -1]
            d = np.diagonal(a, axis1=-2, axis2=-1)
            # Train-only feature RMS scaling, expressed on the original scale.
            scale = np.where(d > 1e-14, d, 1.0)[..., None, :] * np.eye(x.shape[1])
            return np.linalg.solve(a + pen * scale, b[..., None])[..., 0]

        pred = np.empty_like(y, dtype=float)
        penalties = {}
        folds = self.folds if frozen is None else {"external": np.arange(len(grams))}
        for site, train in folds.items():
            selected = grams[train]
            inner = (selected.sum(0) - selected) / (len(train) - 1)
            coefs = fit(inner[None], GRID[:, None, None, None])
            res = np.concatenate((coefs, -np.ones((*coefs.shape[:-1], 1))), axis=-1)
            cost = np.einsum("psi,sij,psj->p", res, selected, res)
            penalty = float(GRID[cost.argmin()])
            if penalty_override is not None:
                penalty = float(penalty_override)
            penalties[str(site)] = penalty
            beta = fit(selected.mean(0), penalty)
            if frozen is not None:
                return frozen @ beta, penalties
            test = np.concatenate(
                [
                    idx
                    for idx, r in zip(self.keys, self.region, strict=True)
                    if r == site
                ]
            )
            pred[test] = x[test] @ beta
        return pred, penalties


def wrong_sample(err, contribution, blocks, weights, draws, rng):
    """Exchange a prediction component within blocks. No one gets their own.

    Under uniform derangements each row receives each other row equally often.
    This gives the expected squared error without Monte Carlo approximation.
    """
    if not np.array_equal(np.sort(np.concatenate(blocks)), np.arange(len(err))) or any(
        len(idx) < 2 for idx in blocks
    ):
        raise ValueError("Need a partition with at least two rows per block")
    n = len(err)
    if (
        contribution.shape != err.shape
        or weights.shape != err.shape
        or not np.isclose(weights.sum(), 1)
        or np.any(weights < 0)
    ):
        raise ValueError("Invalid weights or errors")
    swap = np.empty((draws, n), int)
    remain = err - contribution
    raw = mean = other = expected = 0.0
    for idx in blocks:
        m = len(idx)
        c = contribution[idx]
        r = remain[idx]
        w = weights[idx]
        raw += w @ (r + c) ** 2
        mean += w @ (r + c.mean()) ** 2
        loo = (c.sum() - c) / (m - 1)
        other += w @ (r + loo) ** 2
        expected += w @ (r * r + 2 * r * loo + (c @ c - c * c) / (m - 1))
        rem = np.arange(draws)
        while rem.size:
            sample = rng.permuted(np.broadcast_to(idx, (len(rem), m)), axis=1)
            swap[np.ix_(rem, idx)] = sample
            rem = rem[(sample == idx).any(1)]
    draws_mse = (remain + contribution[swap]) ** 2 @ weights
    return {
        "correct": float(raw),
        "mean": float(mean),
        "others": float(other),
        "expected_wrong": float(expected),
        "empirical": float(draws_mse.mean()),
        "wrong_interval": np.quantile(draws_mse, [0.025, 0.975]).tolist(),
        "tail": float((1 + (draws_mse <= raw).sum()) / (draws + 1)),
    }


def cross_half(groups, raw, transform, rng):
    """Build arm means from the opposite half, including all standardization."""
    halves = np.empty(len(groups), int)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            raise ValueError("Cannot split singleton")
        halves[rng.permutation(idx)] = np.arange(len(idx)) % 2
    out = None
    for f in (0, 1):
        donor = halves == f
        features = transform(raw[donor])
        if out is None:
            out = np.empty((len(raw), features.shape[1]))
        for g in np.unique(groups):
            out[~donor & (groups == g)] = features[groups[donor] == g].mean(0)
    return out


def personalization(err, part, blocks, weights, draws, rng):
    """Compare an observed RNA component with its arm mean and a partial blend."""
    dev = np.zeros_like(err, dtype=float)
    for i in blocks:
        dev[i] = part[i] - part[i].mean()
    base = err - dev
    loss = lambda e: float(weights @ (e**2))
    variance = loss(dev)
    cross = float(weights @ (dev * base))
    oracle = float(np.clip(-cross / variance, 0, 1)) if variance > 0 else 0.0
    # A no-self shuffle reverses the covariance at scale 1/(n-1).
    swap = (
        loss(base)
        + variance
        - 2 * sum(float(weights[i] @ (base[i] * dev[i])) / (len(i) - 1) for i in blocks)
    )
    weights_by_draw = np.zeros((draws + 1, len(err)))
    weights_by_draw[0] = weights
    for i in blocks:
        weights_by_draw[1:, i] = (
            rng.multinomial(len(i), np.ones(len(i)) / len(i), size=draws) * weights[i]
        )
    transferred = np.zeros(draws + 1)
    fractions = []
    for i in blocks:
        j = np.setdiff1d(np.arange(len(err)), i)
        num = -(weights_by_draw[:, j] @ (dev[j] * base[j]))
        den = weights_by_draw[:, j] @ dev[j] ** 2
        fraction = np.clip(
            np.divide(num, den, out=np.zeros_like(num), where=den > 0), 0, 1
        )
        fractions.append(float(fraction[0]))
        transferred += np.sum(
            weights_by_draw[:, i] * (base[i] + fraction[:, None] * dev[i]) ** 2, axis=1
        )
    result = {
        "group": loss(base),
        "personal": loss(err),
        "variance": variance,
        "cross": cross,
        "deranged": float(swap),
        "oracle_weight": oracle,
        "oracle_mse": loss(base + oracle * dev),
        "transferred_weights": fractions,
    }
    for key, e in [
        ("half", weights_by_draw @ ((err + base) / 2) ** 2),
        ("across", transferred),
    ]:
        row = {"loss": float(e[0])}
        for k, x in [("group", base), ("personal", err)]:
            gain = 100 * (1 - e / (weights_by_draw @ (x**2)))
            row[k] = [float(gain[0]), *np.quantile(gain[1:], [0.025, 0.975]).tolist()]
        result[key] = row
    return result
