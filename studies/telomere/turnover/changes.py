"""Locked chart comparisons. Output ranges over assignments, never subject rows."""

from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from biotwinbench.simulators.telomere_turnover import (
    assignments,
    compare,
    gain,
    inference,
    projection,
    rolles_scores,
    span,
    time_scores,
)

from . import alter, sources

CONTROLS = ["zero", "mean", "linear", "quadratic", "spline", "oracle"]
SEED = 73101


def _unit_sensitivity(x, g, y, score):
    n = len(x)
    design = np.column_stack((x, x**2))
    r = np.eye(n) - projection(design, np.arange(n), np.ones((1, n)))[0]
    bound = np.sqrt(np.mean(np.sum(abs(r), axis=1) ** 2))
    worst = score["shared"] + 0.02 * bound

    # Each coordinate can shift by .01, so the in-sample residual RMS
    # (distance to a fixed subspace) can fall by no more than .01.
    def worst_gain(key, change):
        return float(np.min(gain(worst, score[key] - change)))

    rng = np.random.default_rng(SEED + 1)
    shuffled = r @ np.stack([rng.permutation(g) for _ in range(4999)], axis=1)
    null = np.sum(shuffled**2, axis=0)[:, None] - 2 * shuffled.T @ (r @ y)
    actual = np.sum((r @ g) ** 2) - 2 * (r @ g) @ (r @ y)
    return {
        "vertical_minimum_gain_pct": {
            "quadratic": worst_gain("quadratic", 0.01 * bound),
            "oracle": worst_gain("oracle", 0.01),
            "zero": worst_gain("zero", 0.01),
        },
        "shuffled_at_least_as_good": span(
            (1 + (null <= actual + 1e-12).sum(axis=0)) / 5000
        ),
    }


def _extremes(x, g, lymph, t):
    """Sharp bounds on copy vs no-change including ambiguous omitted marks.

    Dinkelbach ratio optimization. Each iterate solves a rectangular linear
    assignment for SSE(copy) minus a trial ratio times SSE(zero).
    """
    allowed = abs(x[:, None] - lymph[None, :, 0]) <= t
    num = (g[:, None] - lymph[None, :, 1]) ** 2
    den = np.broadcast_to(lymph[None, :, 1] ** 2, num.shape)
    out = []
    for sign in [1, -1]:
        ratio = 1.0
        for _ in range(50):
            i, j = linear_sum_assignment(
                np.where(allowed, sign * (num - ratio * den), np.inf)
            )
            candidate = num[i, j].sum() / den[i, j].sum()
            if abs(candidate - ratio) < 1e-13:
                out.append(100 * (1 - np.sqrt(candidate)))
                break
            ratio = candidate
        else:
            raise ArithmeticError("Extremum did not converge")
    return span(out)


def _panel(x, g, lymph, t):
    idx, groups = assignments(x, lymph[:, 0], t)
    n = len(g)
    single = np.arange(n)
    once = np.ones((1, n))
    header = {"count": len(idx), "blocks": len(np.unique(groups))}
    exact = _extremes(x, g, lymph, t)
    if t == 0.50:
        ranges = []
        for start in range(0, len(idx), 2048):
            y = lymph[:, 1][idx[start : start + 2048]]
            z = np.sqrt(np.mean(y**2, axis=1))
            error = np.sqrt(np.mean((y - g) ** 2, axis=1))
            ranges.append([span(z), span(error), span(gain(error, z))])
        for name, bounds in zip(
            ["zero", "copy", "copy_vs_zero"], np.moveaxis(ranges, 1, 0)
        ):
            header[name] = span(bounds)
        np.testing.assert_allclose(exact, header["copy_vs_zero"], atol=1e-9)
        return header, None
    y = lymph[:, 1][idx.T]
    results = rolles_scores(x, y, g, single, once, True)
    oracle = np.column_stack([np.ones(n), x, x**2])
    resid = y - oracle @ np.linalg.lstsq(oracle, y, rcond=None)[0]
    results["oracle"] = np.sqrt(np.mean(resid**2, axis=0))
    paired = compare(
        results, [("shared", k) for k in CONTROLS + ["learned", "copy", "half"]]
    )
    blocked = rolles_scores(x, y, g, groups, once, True)
    blocked["oracle"] = results["oracle"]
    summary = dict(
        **header,
        rmse={k: span(v) for k, v in results.items()},
        shared_gain_pct={k: span(s) for k, s in paired.items()},
        block_gain_pct={
            k: span(gain(blocked["shared"], blocked[k])) for k in CONTROLS + ["learned"]
        },
        copy_vs_zero=span(gain(results["copy"], results["zero"])),
    )
    np.testing.assert_allclose(exact, summary["copy_vs_zero"], atol=1e-9)
    slope = g @ y / (g @ g)
    summary["through_origin_slope"] = span(slope)
    if t == 0.05:
        drops = rolles_scores(x, y, g, single, 1.0 - np.eye(n), True)
        reduced = []
        for i in single:
            a, b = oracle[single != i], y[single != i]
            reduced.append(
                np.sqrt(
                    np.mean((b - a @ np.linalg.lstsq(a, b, rcond=None)[0]) ** 2, axis=0)
                )
            )
        drops["oracle"] = np.vstack(reduced)
        summary["deletion_gain_pct"] = {
            k: span(gain(drops["shared"], drops[k])) for k in CONTROLS + ["learned"]
        }
        summary.update(_unit_sensitivity(x, g, y, results))
        summary["inference_pct"] = inference(
            single,
            lambda w: rolles_scores(x, y, g, single, w),
            [("shared", "quadratic"), ("shared", "learned"), ("learned", "quadratic")],
            SEED,
            minimum=5,
        )
    return summary, slope


def surgery(root):
    lymph, gran = sources.rolles(root)
    x, g = gran.T
    panels = {}
    for t in [0.05, 0.10, 0.20, 0.30, 0.50]:
        report, current = _panel(x, g, lymph, t)
        panels[f"{t:.2f}"] = report
        if t == 0.05:
            slopes = current
    s = panels["0.05"]
    wider = panels["0.20"]["shared_gain_pct"]

    def screen(k):
        v = s["inference_pct"]["shared_vs_" + k]
        return (
            v["low"][0] > 0 and v["deletion"][0] > 0 and s["block_gain_pct"][k][0] > 0
        )

    checks = {
        "all_controls": all(
            s["shared_gain_pct"]["shared_vs_" + k][0] >= 5 for k in CONTROLS
        ),
        "deletion_controls": all(s["deletion_gain_pct"][k][0] > 0 for k in CONTROLS),
        "blocked_controls": all(s["block_gain_pct"][k][0] > 0 for k in CONTROLS),
        "quadratic_inference": screen("quadratic"),
        "permutations": s["shuffled_at_least_as_good"][1] <= 0.05,
        "wider": all(wider["shared_vs_" + k][0] > 0 for k in ["zero", "oracle"]),
    }
    return {
        "axes_r2": [np.corrcoef(panel.T)[0, 1] ** 2 for panel in [lymph, gran]],
        "tolerance": panels,
        "checks": checks,
        "measurement_pass": all(checks.values()),
        "specific_pass": all(checks.values())
        and screen("learned")
        and s["shared_gain_pct"]["shared_vs_learned"][0] >= 5,
        "extra_copy_bounds": {
            str(t): _extremes(x, g, lymph, t) for t in [0.75, 1, 2, 5, 50]
        },
    }, slopes


def _counterexample(data, groups, key):
    # Deterministic adverse movements along the local gradient. Sufficient
    # to exhibit sensitivity, not a guarantee about the worst case.
    def objective(d):
        s = time_scores(d, groups, np.ones((1, len(d))))
        return gain(s[key], s["drift"]).item()

    gradient = np.empty_like(data)
    for idx in np.ndindex(data.shape):
        step = np.zeros_like(data)
        step[idx] = 1e-4
        gradient[idx] = objective(data + step) - objective(data - step)
    return {str(e): objective(data - e * np.sign(gradient)) for e in [0.02, 0.10, 0.13]}


def families(root, slopes):
    d, groups = alter.load(root)
    once = np.ones((1, len(d)))
    keys = [("paired", k) for k in ["own", "repeat", "drift"]] + [("shared", "drift")]

    def run(w):
        return time_scores(d, groups, w)

    err = run(once)
    ratios = compare(err, keys)
    ci = inference(groups, run, keys, SEED + 2)

    def passed(k):
        return (
            ratios[k].item() >= 5 and ci[k]["low"][0] > 0 and ci[k]["deletion"][0] > 0
        )

    deltas = d[:, 2:] - d[:, :2]
    transported = np.sqrt(
        np.mean((deltas[:, 0:1] - deltas[:, 1:2] * slopes) ** 2, axis=0)
    )
    image = alter._read(root)
    variants = []
    for r, c, j in product([1.8, 2.05, 2.4], [-12, 0, 12], [-0.75, 0, 0.75]):
        new, blocks, _, _ = alter._extract(image, r, c, j)
        if not np.array_equal(blocks, groups):
            raise ValueError("Family chart changed")
        variants.append(compare(time_scores(new, blocks, once), keys))
    return {
        "people": len(d),
        "blocks": len(np.unique(groups)),
        "rmse": {k: v.item() for k, v in err.items()},
        "surgery_no_refit_rmse": span(transported),
        "gain_pct": {k: v.item() for k, v in ratios.items()},
        "paired_inference_pct": ci,
        "screen_pass": all(passed(k) for k in ratios if k.startswith("paired")),
        "reader_variants_pct": {k: span([u[k] for u in variants]) for k in ratios},
        "adverse_vs_drift_pct": {
            k: _counterexample(d, groups, k) for k in ["shared", "paired"]
        },
    }
