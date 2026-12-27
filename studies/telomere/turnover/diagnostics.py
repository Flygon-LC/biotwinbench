"""Exploratory checks decided after scoring. See STRESS.md."""

from itertools import product

import numpy as np

from biotwinbench.simulators.telomere_turnover import (
    assignments,
    compare,
    gain,
    projection,
    span,
    time_scores,
)

from . import alter, group, sources
from .changes import _extremes


def _patterns(changes, labels, delta):
    ix, _ = assignments(changes, labels[:, 0], delta)
    return np.unique(labels[ix, 1], axis=0)


def _group_arrays(lymph, gran, labs, t, delta):
    a, b = (
        _patterns(rows[:, 1], labels, delta)
        for rows, labels in zip([lymph, gran], labs)
    )
    ix, _ = assignments(gran[:, 0], lymph[:, 0], t)
    for flags in b:
        matches = np.zeros(len(ix), dtype=bool)
        for options in a:
            matches |= (options[ix] == flags).all(axis=1)
        if matches.any():
            yield flags, ix[matches]


def _adjusted(lymph, gran, labs, t, delta):
    x, g = gran.T
    n = len(g)
    splits = np.arange(n)
    w = np.ones((1, n))
    matrices = []
    keys = set()
    for flags, idx in _group_arrays(lymph, gran, labs, t, delta):
        keys.update(map(tuple, idx))
        base = np.column_stack((x, x**2, flags))
        y = lymph[idx, 1].T
        r = np.eye(n) - projection(base, splits, w)[0]
        free = np.eye(n) - projection(np.column_stack([base, g]), splits, w)[0]

        def rms(z):
            return np.sqrt(np.mean(z * z, axis=0))

        e = rms(r @ y)
        linked = rms(free @ y)
        shared = rms(r @ (y - g[:, None]))
        # Describe, without cross-validation, the part left after linear adjustment.
        control = np.column_stack([np.ones(n), base])
        residual = np.eye(n) - control @ np.linalg.pinv(control)
        vg = np.sum((residual @ g) ** 2) / (n - 4)
        vy = np.sum((residual @ y) ** 2, axis=0) / (n - 4)
        cov = (residual @ g) @ (residual @ y) / (n - 4)
        if min(cov) <= 0:
            raise ValueError("Shared positive noise model inapplicable")
        matrices.append(
            np.column_stack(
                (
                    e,
                    linked,
                    shared,
                    gain(linked, e),
                    gain(shared, e),
                    cov,
                    cov**2 / vg / vy,
                    np.sqrt(cov / 2),
                    cov <= np.minimum(vg, vy),
                    np.sqrt(vy / 2) * np.sqrt(cov / np.sqrt(vg * vy)),
                    np.sqrt(vg / 2) * np.sqrt(cov / np.sqrt(vg * vy)),
                )
            )
        )
    rows = np.vstack(matrices)
    names = [
        "control_rmse",
        "learned_rmse",
        "unit_rmse",
        "learned_gain_pct",
        "unit_gain_pct",
        "covariance",
        "partial_r_squared",
        "required_equal_noise_per_visit_kb",
        "equal_feasible",
        "scaled_noise_per_visit_l",
        "scaled_noise_per_visit_g",
    ]
    return dict(
        assignments=len(keys),
        configurations=len(rows),
        **{k: span(v) for k, v in zip(names, rows.T)},
    )


def weight_loss(root):
    lymph, gran = sources.rolles(root)
    labs = group.rolles_groups(root)
    x, g = gran.T

    def breakpoint():
        gaps = np.unique(abs(x[:, None] - lymph[None, :, 0]))
        lo = np.searchsorted(gaps, 0.05)
        hi = len(gaps) - 1
        if (
            not _extremes(x, g, lymph, gaps[lo])[0]
            > 0
            >= _extremes(x, g, lymph, gaps[hi])[0]
        ):
            raise ValueError("No sign change")
        while hi - lo > 1:
            i = (hi + lo) // 2
            if _extremes(x, g, lymph, gaps[i])[0] > 0:
                lo = i
            else:
                hi = i
        return {
            "last_safe_gap": gaps[lo],
            "first_unsafe_gap": gaps[hi],
            "minimum_before_pct": _extremes(x, g, lymph, gaps[lo])[0],
            "minimum_after_pct": _extremes(x, g, lymph, gaps[hi])[0],
        }

    return {
        "breakpoint": breakpoint(),
        "max_marginal_kb": [
            abs(np.sort(a[:, 1]) - np.sort(b[:, 0])).max()
            for a, b in zip([lymph, gran], labs)
        ],
        "scenarios": {
            f"{t:.2f}_{delta:.2f}": _adjusted(lymph, gran, labs, t, delta)
            for t, delta in product([0.05, 0.1, 0.2, 0.3], [0.01, 0.02])
        },
    }


def family_sensitivity(root):
    data, groups = alter.load(root)
    units = np.unique(groups)
    weights = np.asarray(
        [
            np.bincount(v, minlength=len(units))
            for v in product(units, repeat=len(units))
            if len(set(v)) >= 3
        ]
    )
    counts, repeats = np.unique(weights, axis=0, return_counts=True)
    scores = time_scores(data, groups, counts[:, groups].astype(float))
    checks = compare(
        scores,
        [("paired", k) for k in ["own", "repeat", "drift"]] + [("shared", "drift")],
    )
    exact = {
        key: np.quantile(np.repeat(values[:, 0], repeats), [0.025, 0.975]).tolist()
        for key, values in checks.items()
    }

    def rmse(v):
        return np.sqrt((v**2).mean())

    base = data[:, 0]
    future = data[:, 2]
    changes = future - base
    w = np.ones((1, len(data)))
    result = {}
    for lam in [0, 0.1, 1, 10, 100]:
        row = {}
        for i, name in [(1, "own"), (2, "pair")]:
            p = projection(data[:, :i], groups, w, lam)[0]
            row[name + "_level"] = rmse(future - p @ future)
            row[name + "_change"] = rmse(changes - p @ changes)
        result[str(lam)] = row
    return {
        "exact_draws": len(weights),
        "configurations": len(counts),
        "exact_interval_pct": exact,
        "ridge_rmse": result,
        "constant_change_rmse": rmse(
            changes - projection(data[:, :0], groups, w)[0] @ changes
        ),
    }


def variance_floor():
    # de Beer et al. Results, 6 months, in kb. Conditional on same participants.
    return {
        cohort: {
            str(a): {
                "sd_l_kb": l,
                "sd_g_kb": g,
                "minimum_residual_sd_kb": abs(l - a * g),
                "max_gain_pct": 100 * (1 - abs(l - a * g) / l),
            }
            for a in [1, 0.5]
        }
        for cohort, l, g in [("controls", 0.046, 0.214), ("pad", 0.320, 0.412)]
    }
