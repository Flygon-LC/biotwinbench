"""Cross-cell turnover. Anonymous assignments and leakage-safe refits.

A fixed shared increment is a hypothesis about concurrent change, never an
input to a forward forecast. All errors below are prediction minus observation
or its negative, evaluated with squared loss in the source units.
"""

from itertools import product

import numpy as np
from scipy.sparse.csgraph import connected_components


def assignments(source, target, tolerance, limit=1_000_000):
    """All injective allocations over shared chart positions, split into blocks."""
    left, right = np.asarray(source, float), np.asarray(target, float)
    if (
        left.ndim != 1
        or right.ndim != 1
        or not 0 < len(left) <= len(right)
        or not np.isfinite(np.r_[left, right, tolerance]).all()
        or tolerance < 0
    ):
        raise ValueError("Invalid chart positions")
    ok = abs(left[:, None] - right) <= tolerance
    count, group = connected_components((ok @ ok.T), directed=False)
    n = 1
    blocks = []
    for k in range(count):
        ids = np.flatnonzero(group == k)
        ids = ids[np.argsort(ok[ids].sum(1))]
        candidates = [np.flatnonzero(ok[i]).tolist() for i in ids]

        def visit(chosen, available, candidates=candidates):
            if len(chosen) == len(candidates):
                yield tuple(chosen)
                return
            for c in candidates[len(chosen)]:
                if c not in available:
                    yield from visit([*chosen, c], available | {c})

        options = []
        for choice in visit([], set()):
            options.append(choice)
            if n * len(options) > limit:
                raise ValueError("Too many allocations")
        if not options:
            raise ValueError("No admissible allocation")
        n *= len(options)
        blocks.append((ids, options))
    # The order inside a block carries no biological meaning.
    order = np.argsort(np.concatenate([ids for ids, _ in blocks]))
    matrix = np.empty((n, len(left)), np.int32)
    for i, items in enumerate(product(*(choices for _, choices in blocks))):
        matrix[i] = sum(items, ())
    return matrix[:, order], group


def projection(features, groups, weights, penalty=0.0):
    """Batch of out-of-group hat matrices. A copy never trains on a sibling.

    Weighted empirical means and population standard deviations are computed in
    each training fold. The ridge coefficient applies to the sum of squared
    errors. Constant training features have coefficient zero.
    """
    x, g, w = (
        np.asarray(features, float),
        np.asarray(groups),
        np.asarray(weights, float),
    )
    if (
        g.ndim != 1
        or x.ndim != 2
        or x.shape[0] != len(g)
        or w.ndim != 2
        or w.shape[1] != len(g)
        or (w < 0).any()
        or penalty < 0
        or not all(np.isfinite(a).all() for a in (x, w, penalty))
    ):
        raise ValueError("Invalid design or weights")
    m = w[:, None, :] * (g[:, None] != g[None, :])
    totals = m.sum(2, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Holdout has no training rows")
    p = m / totals
    if not x.shape[1]:
        return p
    z = x[None, None, :, :] - (p @ x)[:, :, None, :]
    sd = np.sqrt(np.einsum("bij,bijp,bijp->bip", p, z, z))
    z /= np.where(sd > 1e-12, sd, np.inf)[:, :, None, :]
    wt = (m[:, :, :, None] * z).swapaxes(2, 3)
    gram = wt @ z
    inv = (
        np.linalg.inv(gram + penalty * np.eye(x.shape[1]))
        if penalty
        else np.linalg.pinv(gram, rcond=1e-12, hermitian=True)
    )
    query = np.einsum("biip->bip", z)[:, :, None, :]
    return p + (query @ inv @ wt)[:, :, 0, :]


def rmse(errors, w):
    """Errors are batch × observation × candidate or observation × candidate."""
    return np.sqrt(
        np.einsum(
            "bij,bi->bj", np.broadcast_to(errors, (*w.shape, errors.shape[-1])) ** 2, w
        )
        / w.sum(1)[:, None]
    )


def rolles_scores(x, y, g, groups, w, extra=False):
    """Predict lymphocyte changes (columns index candidate chart assignments)."""
    design = np.column_stack((x, x**2))
    r = np.eye(len(x)) - projection(design, groups, w)
    by = r @ y
    bg = r @ g[:, None]
    learned = np.eye(len(x)) - projection(np.column_stack((design, g)), groups, w)
    results = {
        "quadratic": rmse(by, w),
        "shared": rmse(by - bg, w),
        "learned": rmse(learned @ y, w),
    }
    if extra:
        spline = np.column_stack([x, *(np.maximum(0, x - k) for k in [40, 50, 60, 70])])
        for name, z, lam in [
            ("mean", design[:, :0], 0),
            ("linear", design[:, :1], 0),
            ("spline", spline, 1),
        ]:
            results[name] = rmse(y - projection(z, groups, w, lam) @ y, w)
        swapped = g.reshape(-1, 2)[:, ::-1].ravel()
        results.update(
            zero=rmse(y, w),
            copy=rmse(y - g[:, None], w),
            half=rmse(by - 0.5 * bg, w),
            negative=rmse(by + bg, w),
            neighbor=rmse(by - r @ swapped[:, None], w),
        )
    return results


def time_scores(data, groups, w):
    """Forecast using only first readings. Separate concurrent check uses both visits."""
    l0, g0, l1, g1 = data.T

    def predict(z, lam):
        return projection(z, groups, w, lam) @ l1[:, None]

    history = predict(data[:, :1], 1.0)
    paired = predict(data[:, :2], 1.0)
    mean = projection(data[:, :0], groups, w)
    dl = (l1 - l0)[:, None]
    dg = (g1 - g0)[:, None]
    return {
        "own": rmse(l1[:, None] - history, w),
        "paired": rmse(l1[:, None] - paired, w),
        "repeat": rmse(dl, w),
        "drift": rmse(dl - mean @ dl, w),
        "shared": rmse((dl - dg) - mean @ (dl - dg), w),
        "copy": rmse(dl - dg, w),
    }


def resamples(groups, n, rng, minimum):
    """Draw groups, preserving each group's size. Keep every copy together."""
    levels, key = np.unique(groups, return_inverse=True)
    if not 2 <= minimum <= len(levels):
        raise ValueError("Insufficient distinct sampling units")
    draws = []
    while sum(map(len, draws)) < n:
        w = rng.multinomial(len(levels), np.ones(len(levels)) / len(levels), size=n)
        draws.append(w[(w > 0).sum(1) >= minimum])
    return np.vstack(draws)[:n, key]


def gain(linked, control):
    """Relative reduction in root mean squared error, percentage points of baseline error."""
    if (np.asarray(control) <= 0).any():
        raise ValueError("Cannot scale by zero")
    return 100 * (1 - linked / control)


def compare(samples, keys):
    return {f"{a}_vs_{b}": gain(samples[a], samples[b]) for a, b in keys}


def inference(groups, score, keys, seed, n=4000, minimum=3):
    """Refit after every cluster deletion and within every paired resample."""
    removed = compare(score((groups != np.unique(groups)[:, None]).astype(float)), keys)
    w = resamples(groups, n, np.random.default_rng(seed), minimum)
    batches = [compare(score(w[i : i + 48]), keys) for i in range(0, n, 48)]
    result = {}
    for k, drop in removed.items():
        dist = np.vstack([b[k] for b in batches])
        low, high = np.quantile(dist, [0.025, 0.975], axis=0)
        result[k] = {"low": span(low), "high": span(high), "deletion": span(drop)}
    return result


def span(x):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite range")
    return [float(np.min(x)), float(np.max(x))]


def affine_ceiling(r2):
    """Upper bound on percent leave-one-out RMSE gain over the training mean.

    One observation per person. Ordinary univariate R² including an intercept.
    See studies/telomere/turnover/CEILING.md for assumptions and proof.
    """
    z = np.asarray(r2, float)
    if not np.isfinite(z).all() or (z < 0).any() or (z > 1).any():
        raise ValueError("Expected ordinary R-squared from zero to one")
    return 100 * z / (1 + np.sqrt(1 - z))


def check_ceiling(x, y):
    """Test the bound against direct held-out fits and optimistic shrinkage."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if (
        x.shape != (n,)
        or y.shape != x.shape
        or n < 3
        or not np.isfinite([x, y]).all()
        or np.ptp(y) == 0
    ):
        raise ValueError("Expected two finite vectors with nonconstant response")
    errors = []
    for i in range(n):
        train = np.arange(n) != i
        a, b = x[train], y[train]
        if np.ptp(a) == 0:
            raise ValueError("Constant input in a fold")
        z = (a - a.mean()) / a.std()
        diff = (x[i] - a.mean()) / a.std()
        baseline = y[i] - b.mean()
        adjustment = diff * (z @ (b - b.mean())) / (z @ z)
        errors.append([baseline, adjustment])
    err, step = np.asarray(errors).T
    alpha = np.clip(err @ step / (step @ step), 0, 1) if np.any(step) else 0.0

    def actual(a):
        return gain(np.linalg.norm(err - a * step), np.linalg.norm(err))

    r2 = min(1.0, np.corrcoef(x, y)[0, 1] ** 2)
    cap = affine_ceiling(r2)
    if actual(alpha) > cap + 1e-9:
        raise ValueError("Model exceeded ceiling")
    return {
        "r_squared": r2,
        "ceiling_pct": cap,
        "ols_pct": actual(1.0),
        "ridge_pct": actual((n - 1) / n),
        "optimistic_blend_pct": actual(alpha),
        "optimistic_ols_weight": alpha,
    }
