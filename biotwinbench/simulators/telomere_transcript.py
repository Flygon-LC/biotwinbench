"""End-specific RNA and DNA comparisons. Neither input represents a longitudinal rate."""

import numpy as np


def gain(reference, model):
    return 100 * (1 - np.sum(model**2, axis=-1) / np.sum(reference**2, axis=-1))


def association(x, y, groups, rng):
    """Leave out a symbol. The regression is refit analytically by the hat matrix."""
    groups = np.asarray(groups)
    bins = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    if len(bins) != 2 or min(map(len, bins)) < 4 or not np.isfinite([x, y]).all():
        raise ValueError("Two observed groups required")

    def center(v):
        z = v.copy()
        for idx in bins:
            z[..., idx] -= v[..., idx].mean(axis=-1, keepdims=True)
        return z

    def ratio(a, b):
        return np.corrcoef(a, b)[0, 1]

    def loo(design):
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("Collinear")
        h = design @ np.linalg.pinv(design)
        return (y - h @ y) / (1 - h.diagonal())

    base = np.column_stack([np.ones(len(y)), groups])
    simple = loo(base[:, :1])
    pooled = loo(np.column_stack([base[:, 0], x]))
    ref = loo(base)
    dx, dy = center(x), center(y)
    alt = loo(np.column_stack([base, x]))
    separate = loo(np.column_stack([base, x, x * groups]))
    boot = np.column_stack([rng.choice(i, (5000, len(i))) for i in bins])
    permuted = np.tile(dx, (9999, 1))
    for idx in bins:
        permuted[:, idx] = rng.permuted(permuted[:, idx], axis=1)
    squared = dx @ dx
    leverage = np.zeros(len(x))
    for idx in bins:
        leverage[idx] = 1 / len(idx)
    null = (dy - permuted * ((permuted @ dy) / squared)[:, None]) / (
        1 - leverage - permuted**2 / squared
    )
    delta = gain(ref, alt)
    return {
        "n": len(x),
        "r": ratio(x, y),
        "within_r": ratio(dx, dy),
        "between_pct": 100 * (1 - dx @ dy / ((x - x.mean()) @ (y - y.mean()))),
        "pooled_gain": gain(simple, pooled),
        "added_gain": delta,
        "separate_gain": gain(ref, separate),
        "interval": np.quantile(gain(ref[boot], alt[boot]), [0.025, 0.975]).tolist(),
        "shuffle_tail": (1 + int(np.sum(gain(ref, null) >= delta))) / 10000,
        "groups": [
            {"n": len(i), "r": ratio(x[i], y[i]), "gain": gain(ref[i], alt[i])}
            for i in bins
        ],
    }


def source_bounds(age, values, source, threshold):
    """Sharp bounds over unknown assignments to cell sources at identical ages."""
    older = (age >= threshold).astype(float)
    if not (len(age) == len(values) == len(source)):
        raise ValueError("Unequal lengths")
    centered = older.copy()
    summaries = []
    for label in np.unique(source):
        select = source == label
        centered[select] -= older[select].mean()
        summaries.append(
            {
                "name": str(label),
                "adult": int(sum(select & (older == 0))),
                "older": int(sum(select & (older == 1))),
            }
        )

    def bounds(coef):
        a = b = 0.0
        for year in np.unique(age):
            yy = np.sort(values[age == year])
            cc = np.sort(coef[age == year])
            a += cc @ yy[::-1]
            b += cc @ yy
        return [float(a), float(b)]

    for row in summaries:
        if min(row["adult"], row["older"]) > 0:
            row["interval"] = bounds(
                (source == row["name"])
                * (older / row["older"] - (1 - older) / row["adult"])
            )
    return {
        "sources": summaries,
        "pooled": float(values[older == 1].mean() - values[older == 0].mean()),
        "adjusted": bounds(centered / (centered @ centered))
        if centered @ centered > 0
        else None,
    }


def transfer(chrom, train, target, response):
    """Nested ridge. Jointly solve repeated marker assignments at identical folds."""
    if len(chrom) < 6 or len(np.unique(chrom)) < 4 or train.shape != target.shape:
        raise ValueError("Need separate chromosomes for nested holdout")
    train = train if train.ndim == 3 else train[None]
    target = target if target.ndim == 3 else target[None]
    m, n, d = train.shape
    if (
        len(chrom) != n
        or response.shape != (n,)
        or not np.isfinite(response).all()
        or not np.isfinite(train).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Bad predictors")
    grid = np.array([0.01, 0.1, 1, 10, 100])
    labs = np.unique(chrom)
    # Fit once per distinct exclusion pair. Never use target outcomes in a fit.
    outer = chrom[None, :] != labs[:, None]
    left, right = np.triu_indices(len(labs), 1)
    mask = np.vstack([outer, outer[left] & outer[right]])
    weights = mask / mask.sum(1, keepdims=True)
    yy = weights @ response
    beta = np.empty((m, len(mask), d + 1, len(grid)))
    for i in range(0, m, 12):
        z = train[i : i + 12]
        mean = weights @ z
        gram = (
            weights @ (z[:, :, :, None] * z[:, :, None, :]).reshape(len(z), n, d * d)
        ).reshape(len(z), -1, d, d) - mean[:, :, :, None] * mean[:, :, None, :]
        sd = np.sqrt(np.maximum(0, np.diagonal(gram, axis1=-2, axis2=-1)))
        sd[sd < 1e-10] = 1
        rhs = ((weights * response) @ z - mean * yy[:, None]) / sd
        standardized = gram / sd[:, :, :, None] / sd[:, :, None, :]
        matrix = standardized[:, :, None] + np.eye(d) * grid[:, None, None]
        slopes = (
            np.linalg.solve(matrix, rhs[:, :, None, :, None])[..., 0].swapaxes(-1, -2)
            / sd[:, :, :, None]
        )
        beta[i : i + 12, :, 1:] = slopes
        beta[i : i + 12, :, 0] = yy[:, None] - (mean[:, :, :, None] * slopes).sum(
            axis=2
        )
    risk = np.zeros((m, len(labs), len(grid)))
    pairs = beta[:, len(labs) :]
    for a, b in [(left, right), (right, left)]:
        # Each validation end contributes once to each eligible outer fold.
        pair, row = np.where(~outer[b])
        err = (
            pairs[:, pair, 0]
            + (pairs[:, pair, 1:] * train[:, row, :, None]).sum(2)
            - response[row, None]
        )
        risk += (a[pair, None] == np.arange(len(labs))).T.astype(float) @ err**2
    idx = np.searchsorted(labs, chrom)
    opt = np.argmin(risk, axis=-1)[:, idx]
    coef = beta[:, idx]
    pred = coef[:, :, 0] + (coef[:, :, 1:] * target[:, :, :, None]).sum(2)
    return np.take_along_axis(pred, opt[:, :, None], axis=-1)[:, :, 0]


def compare(chrom, static, dna, source, target, seed, repeats=499):
    """One row per matched end, with adult fraction and older-minus-adult change."""
    base = np.column_stack([static, source[0]])
    after = np.column_stack([static, target[0]])
    y = source[1]

    def fit(extra):
        return transfer(
            chrom, np.column_stack([base, extra]), np.column_stack([after, extra]), y
        )[0]

    pred = {
        "zero": np.zeros(len(y)),
        "mean": np.array([y[chrom != c].mean() for c in chrom]),
        "base": transfer(chrom, base, after, y)[0],
        "length": fit(dna[:, 0]),
        "slope": fit(dna[:, 1]),
        "both": fit(dna),
    }
    err = {key: v - target[1] for key, v in pred.items()}
    labs = np.unique(chrom)
    rng = np.random.default_rng(seed)
    weight = (labs[:, None] == chrom).astype(float)
    boot = (
        rng.multinomial(len(labs), np.ones(len(labs)) / len(labs), size=10000) @ weight
    )

    def delta(w):
        return 100 * (1 - (w @ err["both"] ** 2) / (w @ err["base"] ** 2))

    deleted = delta(1 - weight)
    out = {
        "rmse": {k: np.sqrt(np.mean(e**2)) for k, e in err.items()},
        "gain": gain(err["base"], err["both"]),
        "interval": np.quantile(delta(boot), [0.025, 0.975]).tolist(),
        "delete_range": [deleted.min(), deleted.max()],
        "drop8": deleted[labs == 8].item(),
    }
    if repeats:
        indices = np.tile(np.arange(len(y)), (repeats, 1))
        for side in (0, 1):
            mask = static[:, 0] == side
            indices[:, mask] = rng.permuted(indices[:, mask], axis=1)

        def add(a):
            return np.concatenate(
                [np.broadcast_to(a, (repeats, *a.shape)), dna[indices]], axis=-1
            )

        draws = transfer(chrom, add(base), add(after), y)
        out["shuffle_tail"] = (
            1 + int((gain(err["base"], draws - target[1]) >= out["gain"] - 1e-9).sum())
        ) / (1 + repeats)
    return out


def box_extrema(matrix, low, high):
    """Extrema of [1, z]' M [1, z] for at most four unknown coordinates.

    Each face minimum or maximum occurs on its boundary or is stationary
    in the relative interior. A singular family can move to the boundary
    without changing value. Check all faces, including all corners.
    """
    from itertools import product

    n = len(low)
    if (
        n > 4
        or np.any(low > high)
        or matrix.shape != (n + 1, n + 1)
        or not np.allclose(matrix, matrix.T)
    ):
        raise ValueError("Invalid quadratic or bounds")
    values = []
    for face in product([0, 1, 2], repeat=n):
        free = np.r_[False, np.array(face) == 2]
        x = np.r_[1.0, np.where(np.array(face) == 0, low, high)]
        if free.any():
            v = matrix[free]
            try:
                x[free] = np.linalg.solve(v[:, free], -v[:, ~free] @ x[~free])
            except np.linalg.LinAlgError:
                continue
            if np.any(x[1:] < low) or np.any(x[1:] > high):
                continue
        values.append(x @ matrix @ x)
    return min(values), max(values)


def gain_envelope(base, alt, low, high):
    """Close both ratio bounds using residual quadratic signs."""
    minimum, _ = box_extrema(base, low, high)
    if minimum <= 0:
        raise ValueError("Baseline can be perfect")
    largest = box_extrema(alt, low, high)[1] / minimum
    bounds = []
    for index in [0, 1]:
        l, r = 0.0, largest
        for _ in range(32):
            mid = (l + r) / 2
            if box_extrema(alt - mid * base, low, high)[index] > 0:
                l = mid
            else:
                r = mid
        bounds.append(100 * (1 - (l + r) / 2))
    return bounds[::-1]


def error_forms(age, design, y, fold):
    """Sum of squared residuals as a function of the unplotted responses."""
    error = np.empty_like(y, dtype=float)
    for f in np.unique(fold):
        mask = fold == f
        if (
            len(age) != len(fold)
            or np.linalg.matrix_rank(design[~mask]) != design.shape[1]
        ):
            raise ValueError("No identifiable training fit")
        fit = np.linalg.lstsq(design[~mask], y[~mask], rcond=None)[0]
        error[mask] = design[mask] @ fit - y[mask]
    return error.T @ error


def correlation_form(age, y, r):
    """Quadratic C <= 0 is necessary when absolute Pearson correlation >= r."""
    u = age - age.mean()
    b = y - y.mean(0)
    return (r * r) * (b.T @ b) - np.outer(u @ b, u @ b) / (u @ u)


def certified_gain(base, alt, condition, low, high):
    """Conservative lower bound using C <= 0 for every admissible response."""
    minimum, maximum = box_extrema(base, low, high)
    if minimum <= 0:
        raise ValueError("Baseline must be positive")
    grid = np.r_[0.0, np.geomspace(0.005, 100, 44)]
    # Use the best multiplier at zero gain. Then tighten the bound with that fixed multiplier.
    best, weight = max(
        (box_extrema(base - alt + w * condition, low, high)[0], w) for w in grid
    )
    delta = best / (maximum if best >= 0 else minimum)
    for _ in range(5):
        margin, _ = box_extrema(
            (1 - delta) * base - alt + weight * condition, low, high
        )
        if margin < 1e-6:
            break
        delta += margin / maximum
    safe = np.floor(10000 * delta - 1e-6) / 10000
    slack, _ = box_extrema((1 - safe) * base - alt + weight * condition, low, high)
    if slack <= 0:
        raise ValueError("Nonpositive slack")
    return {
        "gain_floor": round(float(100 * safe), 2),
        "weight": float(weight),
        "slack": float(slack),
    }
