"""Transport donor-stratified survival curves and score marginal forecasts.

Array positions are older-short, older-long and younger (undivided).
No latent participant times or donor selection are inferred here.
"""

import numpy as np


def horizon(t, s, year):
    """Estimate S and upper bound Greenwood variance using displayed steps."""
    t, s = np.asarray(t, float), np.asarray(s, float)
    if (
        t.ndim != 1
        or not len(t)
        or t.shape != s.shape
        or not np.isfinite([t, s]).all()
        or (t < 0).any()
        or (np.diff(t) <= 0).any()
        or (s <= 0).any()
        or (np.diff(np.r_[1.0, s]) >= 0).any()
        or not 0 < year <= 2.05
    ):
        raise ValueError("Invalid steps or horizon")
    surv = np.r_[1.0, s[t <= year]]
    # At a tied death time, fraction d/r gives a d-fold upper bound on d/(r*(r-d)).
    r = surv[1:] / surv[:-1]
    return np.array([surv[-1], surv[-1] * np.sqrt(np.sum((1 - r) ** 2 / r))])


def brier(q, p, w):
    """Expected squared survival error with KM pseudo-outcome probabilities."""
    p, q, w = map(np.asarray, (p, q, w))
    if (
        w.ndim != 1
        or (w < 0).any()
        or not w.sum() > 0
        or p.shape[-1] != len(w)
        or q.shape[-1] != len(w)
        or any(
            not np.isfinite(x).all() or (x < 0).any() or (x > 1).any() for x in [p, q]
        )
    ):
        raise ValueError("Invalid weight or probability")
    return (p * (1 - p) + (p - q) ** 2) @ (w / w.sum())


def grouped(x, w):
    """Refit two age-band means. Preserve a separate young curve."""
    older = x[..., :2] @ (w[:2] / sum(w[:2]))
    return np.stack([older, older, x[..., 2]], axis=-1)


def risks(source, target, pool, n, m):
    """Reductions are in Brier points times 1000. Negative means more error."""
    n, m = np.array(n, float), np.array(m, float)
    age = grouped(source, n)
    shifted = grouped(source, m)
    best = grouped(target, m)
    reverse = source[..., [1, 0, 2]]
    older = m[:2] / m[:2].sum()
    all_fit = brier(source, target, m)
    old_fit = brier(source[..., :2], target[..., :2], older)
    d = source[..., 1] - source[..., 0]
    gap = target[..., 1] - target[..., 0]
    centered = older.prod() * d * (2 * gap - d)
    return {
        "brier": all_fit,
        "age_brier": brier(age, target, m),
        "oracle_brier": brier(best, target, m),
        "older_brier": old_fit,
        "pooled_brier": brier(pool, target[..., :2], older),
        "training_gap": 100 * d,
        "test_gap": 100 * gap,
        "age": 1000 * (brier(age, target, m) - all_fit),
        "age_shifted": 1000 * (brier(shifted, target, m) - all_fit),
        "best_age": 1000 * (brier(best, target, m) - all_fit),
        "reversed": 1000 * (brier(reverse, target, m) - all_fit),
        "older_age": 1000 * (brier(age[..., :2], target[..., :2], older) - old_fit),
        "older_best_age": 1000
        * (brier(best[..., :2], target[..., :2], older) - old_fit),
        "older_pooled": 1000 * (brier(pool, target[..., :2], older) - old_fit),
        "older_centered": 1000 * centered,
        "older_calibration_cost": 1000
        * ((source[..., :2] - target[..., :2]) @ older) ** 2,
        "max_possible": 1000 * older.prod() * gap**2,
    }


def evaluate(panel, year):
    values = [np.stack([horizon(t, s, year) for t, s, _ in curves]) for curves in panel]
    n, m = [np.array([row[2][0] for row in g]) for g in panel[:2]]
    return values, n, m


def worst_pool(source, target, pool, m):
    """Upper bound on delta-method SE for older-only gain over overlapping pooled group."""
    weights = m[:2] / m[:2].sum()
    x, y, z = (v[:2, 0] for v in [source, target, pool])
    sx, sy, sz = (v[:2, 1] for v in [source, target, pool])
    # Source vs pooled overlap unknown. Groups within each fit are disjoint.
    source_sd = np.linalg.norm(weights * (x - y) * sx) + np.linalg.norm(
        weights * (z - y) * sz
    )
    test_sd = np.linalg.norm(weights * (x - z) * sy)
    return 2000 * np.hypot(source_sd, test_sd)


def completion_bounds(curve, year):
    """Conservative outer bounds on the event-free count given right censoring."""
    t, _, counts = curve
    if year not in (1, 2) or np.min(abs(t - year)) < 0.0005:
        raise ValueError("Ambiguous horizon")
    lo = counts[year]
    hi = counts[0] - int((t < year).sum())
    if not 0 <= lo <= hi <= counts[0]:
        raise ValueError("Inconsistent risk set")
    return lo, hi


def supported_counts(curve, year):
    lo, outer = completion_bounds(curve, year)
    events, _ = event_counts(curve, year)
    high = curve[2][0] - events
    if high > outer or lo > high:
        raise ValueError("Impossible count bounds")
    return lo, high


def censor_stress(groups, year):
    """Assess all integer count combinations in an outer set. No pseudo-records."""
    values, n, w = evaluate(groups, year)
    x = values[0][:2, 0]
    age = grouped(values[0][:, 0], n)[:2]
    bounds = [supported_counts(c, year) for c in groups[1][:2]]
    curves = []
    for short in range(bounds[0][0], bounds[0][1] + 1):
        p = (
            np.array([[short, long] for long in range(bounds[1][0], bounds[1][1] + 1)])
            / w[:2]
        )
        # The age and linked forecasts coincide for younger donors.
        gains = 1000 * (brier(age, p, w[:2]) - brier(x, p, w[:2])) * sum(w[:2]) / sum(w)
        curves.append(gains)
    return bounds, np.array(curves)


def event_counts(curve, year, epsilon=0.0001):
    """Enclose tied event counts using integer risk constraints and chart tolerance."""
    t, s, counts = curve
    for y in range(1, year + 1):
        completion_bounds(curve, y)
    bounds = []
    for a in range(year):
        steps = np.flatnonzero((t > a) & (t < a + 1))
        for j, i in enumerate(steps):
            u = s[i - 1] if i else 1.0
            v = s[i]
            # At least one event per remaining jump including this one.
            minimum_r = counts[a + 1] + len(steps) - j
            maximum_r = counts[a] - j
            lo = max(1, int(np.ceil(minimum_r * (1 - (v + epsilon) / (u - epsilon)))))
            hi = int(np.floor(maximum_r * (1 - (v - epsilon) / (u + epsilon))))
            if hi < lo:
                raise ValueError("Incompatible jump")
            bounds.append((lo, hi))
    return sum(i for i, j in bounds), sum(j for i, j in bounds)
