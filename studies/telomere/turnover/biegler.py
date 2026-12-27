"""Secondary stress test on plotted MFI differences. See BIEGLER.md."""

from pathlib import Path

import numpy as np

from . import stress


def _matches(left, right, limit, *, allow_empty=False):
    """All injections from left to right under a shared-coordinate tolerance."""
    if len(left) > len(right):
        raise ValueError("Unbalanced panels")
    candidates = [np.flatnonzero(abs(right - a) <= limit).tolist() for a in left]
    order = sorted(range(len(left)), key=lambda i: len(candidates[i]))
    current = [0] * len(left)
    found = []

    def search(k, used):
        if k == len(order):
            found.append(current.copy())
            return
        i = order[k]
        for j in candidates[i]:
            if not used & (1 << j):
                current[i] = j
                search(k + 1, used | (1 << j))

    search(0, 0)
    if not found and not allow_empty:
        raise ValueError("No compatible assignment")
    return np.asarray(found)


def _rmse(error):
    return np.sqrt(np.mean(error * error, axis=-1))


def _range(values):
    return [float(np.min(values)), float(np.max(values))]


def _controls(delta, baseline=None):
    """All controls depend on a single panel so are invariant to matching."""
    q = len(delta) / (len(delta) - 1)
    y = delta - delta.mean()
    scores = {"zero": float(_rmse(delta)), "mean": float(_rmse(q * y))}
    if baseline is not None:
        x = baseline - baseline.mean()
        # Centered cross-products after removing each observation.
        beta = (x @ y - q * x * y) / (q * (x @ x - q * x * x))
        scores["own"] = float(_rmse(q * (y - x * beta)))
    return scores


def _compare(scores, controls):
    gains = {k: _range(100 * (1 - scores / value)) for k, value in controls.items()}
    return {
        "rmse": _range(scores),
        "reduction_pct": gains,
        "all_ge_5pct": all(low >= 5 for low, _ in gains.values()),
    }


def _ridge_pair(plus, minus, permutations, *, history=False):
    """Two linked fits, evaluated in plus-panel order. One row per assignment."""
    # Columns are [change, baseline]. Only baselines enter the design.
    y, x = (plus - plus.mean(axis=0)).T
    v, z = (minus - minus.mean(axis=0)).T
    q = len(x) / (len(x) - 1)
    # Training size m=n-1: ridge 1 on population-standardized predictors
    # multiplies the centered Gram diagonals by 1+1/m = q in original units.
    a = q * (x @ x - q * x**2)
    c = (q * (z @ z - q * z**2))[permutations]
    z, v = z[permutations], v[permutations]
    b = (z @ x)[:, None] - q * x * z
    det = a * c - b**2
    if np.any(det <= 0):
        raise ValueError("Degenerate training design")
    # Multiply the inverse penalized training Gram by the centered input.
    u = (x * c - z * b) / det
    w = (z * a - x * b) / det
    # Training cross-products are full sums minus q times the omitted
    # outer product. Held-out deviations from training means scale by q.
    h = 1 + q * (x * u + z * w)
    e_plus = q * (h * y - u * (x @ y) - w * (z @ y)[:, None])
    e_minus = q * (h * v - u * (v @ x)[:, None] - w * (z * v).sum(axis=1)[:, None])
    if history:
        # Same fold projection as above, with later level as target.
        # For the unit model, fit level minus the peer's change.
        level_p = e_plus + q * (h * x - u * (x @ x) - w * (z @ x)[:, None])
        level_m = e_minus + q * (
            h * z - u * (z @ x)[:, None] - w * (z * z).sum(axis=1)[:, None]
        )

        # Exploratory free-slope diagnostic. Eliminate the two baseline
        # coefficients via the Schur complement in every ridge refit.
        def learned(target, peer, full, residual_peer):
            def cross(left, right):
                ab = left * right
                return ab.sum(axis=-1, keepdims=True) - q * ab

            cx, cz = cross(peer, x), cross(peer, z)
            bx = (c * cx - b * cz) / det
            bz = (a * cz - b * cx) / det
            numer = cross(peer, target) - bx * cross(x, target) - bz * cross(z, target)
            denom = q * cross(peer, peer) - bx * cx - bz * cz
            if np.any(denom <= 0):
                raise ValueError("Degenerate extra feature")
            return 100 * (
                1 - _rmse(full - (numer / denom) * residual_peer) / _rmse(full)
            )

        return np.array(
            [
                100 * (1 - _rmse(level_p - e_minus) / _rmse(level_p)),
                100 * (1 - _rmse(level_m - e_plus) / _rmse(level_m)),
                learned(y + x, v, level_p, e_minus),
                learned(v + z, y, level_m, e_plus),
            ]
        )
    return _rmse(e_plus), _rmse(e_minus)


def _forecast(panels, shared, within):
    # Each map carries the Fig. 3 positive rows to Fig. 3 negative rows
    # through the two Fig. 4 panels. Different paths may give the same map.
    # Preserve all paths. Only the extrema enter the decision.
    plus, minus = panels
    parts = []
    history = []
    for left in within[0]:
        bridge = shared[:, np.argsort(left)]
        for right in within[1]:
            parts.append(_ridge_pair(plus, minus, right[bridge]))
            history.append(_ridge_pair(plus, minus, right[bridge], history=True))
    result = {}
    for i, name in enumerate(("cd14_plus", "cd14_minus")):
        scores = np.concatenate([part[i] for part in parts])
        controls = _controls(*panels[i].T)
        result[name] = {"controls": controls, "both": _compare(scores, controls)}
        result[name]["post_score_unit_gain_vs_level_with_both_pct"] = _range(
            [h[i] for h in history]
        )
        result[name]["post_score_learned_gain_vs_level_with_both_pct"] = _range(
            [h[i + 2] for h in history]
        )
    return result


def _concurrent(target, other):
    """One target vector, a matrix of other-cell changes in compatible orders."""
    controls = _controls(target)
    q = len(target) / (len(target) - 1)
    x = other - other.mean(axis=1, keepdims=True)
    y = target - target.mean()
    slope = ((x @ y)[:, None] - q * x * y) / ((x**2).sum(axis=1)[:, None] - q * x**2)
    return {
        "controls": controls,
        "copy": _compare(_rmse(target - other), controls),
        "unit": _compare(_rmse(q * (y - x)), controls),
        "ols": _compare(_rmse(q * (y - x * slope)), controls),
    }


def _pixel(fig, panel, axis):
    ticks = stress._AXES[fig][panel][axis]
    labels = (stress._X if axis == 0 else stress._Y)[fig]
    return float(abs(np.polyfit(ticks, labels, 1)[0]))


def _baseline_check(data, pixels, maps, within, injections):
    """Further post-score check of the 17-point subset using Fig. 6.

    Require agreement on the marker between Figs. 5 and 6 within each
    cell type, and across the two Fig. 6 panels. Also require agreement
    on baseline MFI between Fig. 6 and the paths through Figs. 5, 4, 3.
    Only distinct resulting Fig. 3 permutations enter the range.
    """
    baseline_limits = [pixels * max(_pixel(3, j, 0), _pixel(6, j, 0)) for j in (0, 1)]
    marker_limits = [pixels * max(_pixel(5, j, 1), _pixel(6, j, 1)) for j in (0, 1)]
    shared_limit = pixels * max(_pixel(6, j, 1) for j in (0, 1))
    paths = [[], []]
    match_counts = []
    for j in (0, 1):
        to_six = _matches(
            data[5][j][:, 0], data[6][j][:, 0], marker_limits[j], allow_empty=True
        )
        match_counts.append(len(to_six))
        for to_four in injections[j]:
            for to_three in within[j]:
                predicted = data[3][j][to_three[to_four], 1]
                for six in to_six:
                    if (
                        np.max(abs(predicted - data[6][j][six, 1]))
                        <= baseline_limits[j]
                    ):
                        paths[j].append((to_four, to_three, data[6][j][six, 0]))
    retained = set()
    for pos4, pos3, pos6_marker in paths[0]:
        for neg4, neg3, neg6_marker in paths[1]:
            for paired in maps[5]:
                if np.max(abs(pos6_marker - neg6_marker[paired])) > shared_limit:
                    continue
                keep = (maps[4][:, pos4] == neg4[paired]).all(axis=1)
                for paired4 in maps[4][keep]:
                    retained.add(tuple(neg3[paired4[np.argsort(pos3)]]))
    out = {
        "baseline_tolerances_plus_minus": baseline_limits,
        "marker_tolerances_plus_minus": marker_limits,
        "figure6_marker_tolerance": shared_limit,
        "marker_matches_plus_minus": match_counts,
        "within_paths_plus_minus": list(map(len, paths)),
        "distinct_forecast_assignments": len(retained),
    }
    if retained:
        scores = _ridge_pair(*data[3], np.asarray(sorted(retained)))
        if len(retained) == 1:
            from .history import diagnostic

            left, right = data[3]
            right = right[np.asarray(next(iter(retained)))]
            out["post_score_history"] = {
                k: diagnostic(
                    np.column_stack([a[:, 1], b[:, 1], a.sum(1), b.sum(1)]),
                    np.arange(len(a)),
                    73108,
                )
                for k, a, b in [("positive", left, right), ("negative", right, left)]
            }
        out["forecast"] = {
            name: _compare(scores[j], _controls(*data[3][j].T))
            for j, name in enumerate(("cd14_plus", "cd14_minus"))
        }
    return out


def _subset(data, pixels, maps, within):
    """Post-scoring sensitivity assuming Fig. 5 is a subset of Fig. 4.

    Keep a Fig. 4 alignment if at least one injection of all Fig. 5 pairs
    respects both change axes. Count each retained Fig. 4 alignment once.
    """
    limits = [pixels * max(_pixel(4, j, 0), _pixel(5, j, 0)) for j in (0, 1)]
    plus, minus = [
        _matches(data[5][j][:, 1], data[4][j][:, 1], limits[j]) for j in (0, 1)
    ]
    keep = np.zeros(len(maps[4]), dtype=bool)
    for left in plus:
        induced = maps[4][:, left]
        for right in minus:
            for paired in maps[5]:
                keep |= (induced == right[paired]).all(axis=1)
    compatible = maps[4][keep]
    out = {
        "delta_tolerances_plus_minus": limits,
        "injections_plus_minus": [len(plus), len(minus)],
        "compatible_figure4": len(compatible),
        "forecast_assignments": len(compatible) * len(within[0]) * len(within[1]),
    }
    out["figure6_check"] = _baseline_check(data, pixels, maps, within, (plus, minus))
    if len(compatible):
        p, m = data[4]
        out["forecast"] = _forecast(data[3], compatible, within)
        out["concurrent"] = {
            "cd14_plus": _concurrent(p[:, 1], m[compatible, 1]),
            "cd14_minus": _concurrent(m[:, 1], p[np.argsort(compatible, axis=1), 1]),
        }
    return out


def _analyze(data, pixels):
    result = {}
    maps = {}
    for fig in (4, 5):
        p, m = data[fig]
        limit = pixels * max(_pixel(fig, j, 1) for j in (0, 1))
        shared = _matches(p[:, 0], m[:, 0], limit)
        maps[fig] = shared
        result[f"figure{fig}"] = {
            "n": len(p),
            "marker_tolerance": limit,
            "assignments": len(shared),
            "cd14_plus": _concurrent(p[:, 1], m[shared, 1]),
            "cd14_minus": _concurrent(m[:, 1], p[np.argsort(shared, axis=1), 1]),
        }
        if fig == 4:
            limits = [pixels * max(_pixel(3, j, 1), _pixel(4, j, 0)) for j in (0, 1)]
            within = [
                _matches(data[4][j][:, 1], data[3][j][:, 0], limits[j]) for j in (0, 1)
            ]
            result["forecast"] = {
                "n": len(p),
                "marker_tolerance": limit,
                "delta_tolerances_plus_minus": limits,
                "delta_matches_plus_minus": list(map(len, within)),
                "assignments": len(shared) * len(within[0]) * len(within[1]),
                **_forecast(data[3], shared, within),
            }
    result["post_score_subset"] = _subset(data, pixels, maps, within)
    return result


def analyze(root: Path) -> dict:
    """Only aggregate scores. No unique linkage is inferred or returned."""
    panels = stress.load(root)
    return {
        "plotted_mean_change": {
            "figure3": [float(a[:, 0].mean()) for a in panels[3]],
            "figure4": [float(a[:, 1].mean()) for a in panels[4]],
        },
        "two_pixels": _analyze(panels, 2),
        "one_pixel": _analyze(panels, 1),
    }
