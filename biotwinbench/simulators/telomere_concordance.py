"""Simulate joint tails in aggregate flow-FISH tables. No patient-level outputs."""

from itertools import permutations, product

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc, rankdata


def healthy(rows, sex):
    """Estimate rank dependence after subtracting age and sex in one preparation."""
    a = rows[:, [0, 1, 2, 3, 4, 6]]
    ok = np.isfinite(a).all(1)
    age, *cells = a[ok].T
    x = np.column_stack(
        (np.ones_like(age), age, np.minimum(age, 1), np.minimum(age, 18), sex[ok])
    )
    y = np.array(cells).T
    err = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return int(ok.sum()), np.corrcoef(
        ndtri((rankdata(err, axis=0) - 0.5) / len(err)), rowvar=False
    )


def exchangeable(rho):
    return np.eye(5) * (1 - rho) + rho


def just_bulk(r):
    a = np.outer(r[0], r[0])
    np.fill_diagonal(a, 1)
    return a


def draws(r, bits, seed):
    u = qmc.Sobol(5, scramble=True, seed=seed).random_base2(bits)
    return ndtr(ndtri(u) @ np.linalg.cholesky(r).T).T.copy()


def event(draw, margin):
    """Conditional three-of-four probability for bulk negative, then positive."""
    if np.shape(margin) != (5,) or not np.all((margin > 0) & (margin < 1)):
        raise ValueError("five interior marginal rates required")
    bulk = draw[0] < margin[0]
    detail = (draw[1:] < margin[1:, None]).sum(axis=0) >= 3
    return np.array([detail[~bulk].mean(), detail[bulk].mean()])


def independent(p):
    # sum of all four triple probabilities counts a fourfold hit four times
    return np.prod(p, axis=-1) * (np.sum(1 / p, axis=-1) - 3)


def loss(q, counts):
    q = np.clip(q, 1e-10, 1 - 1e-10)
    return -(counts[..., 1] * np.log(q) + counts[..., 0] * np.log1p(-q)).sum(axis=-1)


def project(r, margin, bits=18, seed=29):
    d = draws(r, bits, seed)
    return np.array([event(d, p) for p in margin])


def refit(margin, counts, bits):
    """Choose rho on exactly two strata, never on the evaluated stratum."""
    grid = np.arange(0, 1, 0.02)
    estimates = np.array([project(exchangeable(t), margin, bits) for t in grid])
    costs = loss(estimates, counts)
    take = (costs @ (1 - np.eye(len(margin)))).argmin(axis=0)
    return grid[take], estimates[take, np.arange(len(take))]


def assess(r, margin, counts, bits=18, seed=29):
    q = project(r, margin, bits, seed)
    total = loss(q, counts).sum()
    # Permute thresholds rather than reordering the random numbers.
    d = draws(r, bits, seed)
    costs = []
    for order in permutations(range(1, 5)):
        trial = np.array([event(d, p[[0, *order]]) for p in margin])
        costs.append(loss(trial, counts).sum())
    return q, {
        "rank": int(np.sum(np.array(costs) < total) + 1),
        "best_loss": min(costs) / counts.sum(),
        "ties": int(np.sum(np.array(costs) == total)),
    }


def rounding(r, margin, counts, bits=18):
    d = draws(r, bits, 29)
    limits = []
    for p, n in zip(margin, counts.sum(axis=(1, 2)), strict=True):
        values = [
            event(d, p + np.array((0, *v)) / n) @ np.array([1 - p[0], p[0]]) * n
            for v in product([-1, 0, 1], repeat=4)
        ]
        limits.append([min(values), max(values)])
    return np.sum(limits, axis=0)


def no_link_null(margins, sizes, reps=19999):
    """Exact column totals. For each new marker draw overlaps by hypergeometric."""
    rng = np.random.default_rng(2941)
    total = np.zeros(reps, dtype=int)
    for cols, n in zip(margins, sizes, strict=True):
        histogram = np.zeros((reps, 5), dtype=int)
        histogram[:, 0] = n
        for j, k in enumerate(cols[1:]):
            left = np.full(reps, k)
            remaining = np.full(reps, n)
            for b in range(j, -1, -1):
                group = histogram[:, b].copy()
                selected = (
                    rng.hypergeometric(group, remaining - group, left) if b else left
                )
                histogram[:, b] -= selected
                histogram[:, b + 1] += selected
                left = left - selected
                remaining -= group
        total += histogram[:, 3:].sum(axis=1)
    return total


def likelihood(source, prevalence=0.05):
    """Rows encode two rules, columns encode hit rates in references and cases."""
    f, s = np.asarray(source).T
    prior = prevalence / (1 - prevalence)
    odds = prior * np.stack(((1 - s) / (1 - f), s / f), axis=-1)
    return odds / (1 + odds)


def brier(table, rule, prob=None, stratify=False):
    """Sum squared errors on strata x bulk x detail x label counts."""
    if rule not in (0, 1):
        raise ValueError("invalid rule")
    a = table.sum(axis=2 - rule)
    if not stratify:
        a = a.sum(axis=0, keepdims=True)
    if prob is None:
        # Exclude one person of the scored class from its own flag cell.
        total = np.maximum(a.sum(axis=-1), 1)
        p0 = (a[..., 1] + 0.5) / total
        p1 = (a[..., 1] - 0.5) / total
    else:
        p0 = p1 = prob[rule]
    return (a[..., 0] * p0**2 + a[..., 1] * (1 - p1) ** 2).sum() / a.sum()


def shared(r, margin, counts, bits=17, seed=29, permutations_check=False):
    """Use conditional integration over the bulk score given four simulated subsets."""
    grid = np.arange(0, 1, 0.02)
    orders = list(permutations(range(4))) if permutations_check else [tuple(range(4))]
    u = ndtri(qmc.Sobol(4, scramble=True, seed=seed).random_base2(bits)).T.copy()
    # Each of the 4 possible rates per subset gives a nested event.
    # Collapse draws into a small histogram of these events before relabeling.
    bins = np.indices((5,) * 4).reshape(4, -1)
    targets = ndtri(margin)
    design = [
        np.stack(
            [
                (bins <= rankdata(row[1:], method="min")[list(order), None] - 1).sum(
                    axis=0
                )
                >= 3
                for order in orders
            ]
        ).astype(float)
        for row in targets
    ]
    curves = []
    for w in grid:
        corr = (1 - w) * r + w
        a = corr[1:, 1:]
        z = np.linalg.cholesky(a) @ u
        beta = np.linalg.solve(a, corr[1:, 0])
        means = beta @ z
        sd = np.sqrt(1 - beta @ corr[1:, 0])
        values = []
        for j, t in enumerate(targets):
            idx = np.ravel_multi_index(np.searchsorted(np.sort(t[1:]), z), (5,) * 4)
            weight = ndtr((t[0] - means) / sd)
            hits = np.bincount(idx, weights=weight, minlength=625)
            no = np.bincount(idx, minlength=625) - hits
            values.append(
                design[j] @ np.stack((no / no.sum(), hits / hits.sum()), axis=1)
            )
        curves.append(np.stack(values, axis=1))
    curves = np.array(curves)
    costs = loss(curves, counts)
    take = (costs @ (1 - np.eye(len(counts)))).argmin(axis=0)
    pred = curves[take, np.arange(len(orders))[:, None], np.arange(len(counts))]
    score = loss(pred, counts).sum(axis=1) / counts.sum()
    return {
        "loss": score[0],
        "w": grid[take[0]],
        "hits": pred[0] * counts.sum(axis=-1),
        "rank": int((score < score[0]).sum() + 1),
        "permutations": len(orders),
        "best": score.min(),
        "worst": score.max(),
    }


def pooled(counts):
    other = counts.sum(axis=0) - counts
    return (other[:, :, 1] + 0.5) / (other.sum(axis=-1) + 1)
