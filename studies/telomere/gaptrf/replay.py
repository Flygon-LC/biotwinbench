"""Rebuild aggregate interval scores, refits, and uncertainty from public inputs."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_gaptrf import RateModel

from .source import DIGEST, load

HERE = Path(__file__).resolve().parent
PLAN = "6043ce7f39fd1b5f8d64da79cfb08e0ea373055d9dfd97a5056b30a825367eb5"
FOLLOWUP = "d0fb3d9d7e56cab9d55b3a16b931bc8711f87c8053d32a1dce1632635844831a"
BOOT = 5000
SHUFFLES = 9999


def forecasts(x, y):
    """Point estimates use explicit line exclusions, including all quantile work."""
    predictions = {
        k: [] for k in ("mean", "median", "persistence", "free", "reversal", "clipped")
    }
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        a, b = x[train], y[train]
        predictions["mean"].append(b.mean())
        predictions["median"].append(np.median(b))
        for name, bounds in (
            ("persistence", (0, 1)),
            ("free", None),
            ("reversal", (-1, 0)),
            ("clipped", (0, 1)),
        ):
            model = RateModel.fit(a, b, bounds, robust=name == "clipped")
            predictions[name].append(model.predict(x[i]))
    return {
        **{k: np.asarray(v) for k, v in predictions.items()},
        "repeat": x,
        "zero": np.zeros_like(x),
    }


def gain(error, reference):
    return 100 * (1 - error / reference)


def scores(predictions, y):
    reference = abs(predictions["mean"] - y)
    result = {}
    for name, pred in predictions.items():
        error = abs(pred - y)
        tied = np.isclose(error, reference, rtol=1e-12, atol=1e-10)
        mse = np.mean(error**2)
        result[name] = {
            "rmse": np.sqrt(mse),
            "mae": error.mean(),
            "gain_vs_mean_pct": gain(mse, np.mean(reference**2)),
            "wins": int(np.sum((error < reference) & ~tied)),
            "ties": int(tied.sum()),
            "losses": int(np.sum((error > reference) & ~tied)),
        }
    return result


def refits(x, y, copies):
    """Vectorized grouped leave-one-out, one row per resample or permutation.

    The column index is a line, never a copy. Each diagonal zero excludes
    all copies of the corresponding line from the training distribution.
    """
    n = len(y)
    x = np.broadcast_to(x, copies.shape)
    if copies.shape[1] != n or np.any((copies > 0).sum(axis=1) < 2):
        raise ValueError("Expected at least two distinct lines per draw")
    results = []
    for start in range(0, len(copies), 128):
        batch = slice(start, start + 128)
        counts = copies[batch]
        weights = counts / counts.sum(axis=1, keepdims=True)
        train = weights[:, None, :] * (1.0 - np.eye(n))
        train /= train.sum(axis=2, keepdims=True)
        # One extra row fits the descriptive slope using the complete draw.
        train = np.concatenate((train, weights[:, None, :]), axis=1)
        xx = x[batch, None, :]
        mx = np.sum(train * xx, axis=2)
        my = np.sum(train * y, axis=2)
        dx = xx - mx[..., None]
        variance = np.sum(train * dx**2, axis=2)
        cov = np.sum(train * dx * (y - my[..., None]), axis=2)
        spread = np.ptp(np.where(train > 0, xx, mx[..., None]), axis=2)
        slope = np.divide(cov, variance, out=np.zeros_like(cov), where=spread > 1e-12)
        center = my[:, :-1]
        pred = center + slope[:, :-1].clip(0, 1) * (x[batch] - mx[:, :-1])
        mse = np.sum(weights * (pred - y) ** 2, axis=1)
        reference = np.sum(weights * (center - y) ** 2, axis=1)
        if (reference <= 0).any():
            raise ValueError("Cannot form a relative error for a constant target")
        repeat = np.sum(weights * (x[batch] - y) ** 2, axis=1)
        results.append(
            np.column_stack(
                (gain(mse, reference), slope[:, -1], mse, gain(repeat, reference))
            )
        )
    return np.vstack(results)


def interval(numbers):
    return np.quantile(numbers, [0.025, 0.975]).tolist()


def boot_counts(n, draws=BOOT):
    indices = np.random.default_rng(41376).integers(n, size=(draws, n))
    counts = np.zeros((draws, n), dtype=int)
    np.add.at(counts, (np.arange(draws)[:, None], indices), 1)
    return counts


def comparison(x, y, copies):
    point = scores(forecasts(x, y), y)
    slope = RateModel.fit(x, y, bounds=None).slope
    primary = point["persistence"]
    observed = [
        primary["gain_vs_mean_pct"],
        slope,
        primary["rmse"] ** 2,
        point["repeat"]["gain_vs_mean_pct"],
    ]
    # Independently check the fast refit used for resampling against explicit folds.
    np.testing.assert_allclose(
        refits(x, y, np.ones((1, len(y))))[0], observed, rtol=1e-10, atol=1e-9
    )
    boot = refits(x, y, copies)
    return {
        "lines": len(x),
        "forecasts": point,
        "free_slope": slope,
        "free_slope_95": interval(boot[:, 1]),
        "persistence_gain_vs_mean_95_pct": interval(boot[:, 0]),
    }, boot


def omission(x, y, count, *, repeat=False):
    omitted = np.asarray(list(combinations(range(len(y)), count)))
    weights = np.ones((len(omitted), len(y)))
    weights[np.arange(len(omitted))[:, None], omitted] = 0
    gains = refits(x, y, weights)[:, 3 if repeat else 0]
    return {
        "refits": len(gains),
        "minimum_gain_pct": gains.min(),
        "maximum_gain_pct": gains.max(),
        "positive": int((gains > 1e-10).sum()),
        "negative": int((gains < -1e-10).sum()),
        "tied": int((abs(gains) <= 1e-10).sum()),
    }


def midranks(x):
    return (x[:, None] > x).sum(axis=1) + 0.5 * (x[:, None] == x).sum(axis=1)


def slope_bound(x, y):
    """Error minus mean-only error at fixed slope b is linear*b + square*b²."""
    # Holding out line i multiplies its full-sample centered values by n/(n-1).
    factor = len(y) / (len(y) - 1)
    dx = factor * (x - x.mean())
    dy = factor * (y - y.mean())
    linear = -2 * (dx * dy).mean()
    square = (dx**2).mean()
    best = max(0.0, -linear / (2 * square)) if square else 0.0
    change = linear * best + square * best**2
    # Verify by refitting the intercept for each held-out line at the optimum.
    residual = y - best * x
    direct = np.array(
        [v - np.delete(residual, i).mean() for i, v in enumerate(residual)]
    )
    np.testing.assert_allclose(
        np.mean(direct**2), np.mean(dy**2) + change, atol=1e-9, rtol=1e-10
    )
    return {
        "linear": linear,
        "square": square,
        "best_nonnegative_slope": best,
        "maximum_gain_pct": -100 * change / np.mean(dy**2) if best else 0.0,
    }


def followup(x, adjacent, y, boot_recent):
    reference = forecasts(adjacent, y)["mean"]
    savings = (reference - y) ** 2 - (adjacent - y) ** 2
    return {
        "plan_sha256": FOLLOWUP,
        "primary_common_slope_bound": slope_bound(x, y),
        "adjacent_common_slope_bound": slope_bound(adjacent, y),
        "adjacent_repeat_gain_vs_mean_95_pct": interval(boot_recent[:, 3]),
        "adjacent_repeat_largest_saving_over_net": savings.max() / savings.sum(),
        "adjacent_repeat_omit_one": omission(adjacent, y, 1, repeat=True),
        "adjacent_repeat_omit_two": omission(adjacent, y, 2, repeat=True),
    }


def run(data):
    x, adjacent, y = data[np.isfinite(data[:, 2])].T
    copies = boot_counts(len(y))
    gap, bg = comparison(x, y, copies)
    recent, br = comparison(adjacent, y, copies)
    early, be = comparison(x, adjacent, copies)
    all_lines, _ = comparison(data[:, 0], data[:, 1], boot_counts(len(data)))
    averages, _ = comparison((x + adjacent) / 2, y, copies)
    stats = gap["forecasts"]
    current = stats["persistence"]
    shuffled = np.random.default_rng(41377).permuted(
        np.broadcast_to(x, (SHUFFLES, len(x))), axis=1
    )
    null = refits(shuffled, y, np.ones_like(shuffled))[:, 0]
    exceed = int((null >= current["gain_vs_mean_pct"] - 1e-10).sum())
    tail = (1 + exceed) / (1 + SHUFFLES)
    passed = (
        gap["persistence_gain_vs_mean_95_pct"][0] > 0
        and tail < 0.05
        and all(current["rmse"] < stats[k]["rmse"] for k in ("repeat", "zero"))
    )
    return {
        "plan_sha256": PLAN,
        "workbook_sha256": DIGEST,
        "bootstrap_draws": BOOT,
        "primary_T1_T3": gap,
        "adjacent_T2_T3": recent,
        "adjacent_T1_T2": early,
        "all_T1_T2": all_lines,
        "average_T1_T2_to_T3": averages,
        "primary_checks": {
            "passed": bool(passed),
            "rank_correlation": np.corrcoef(midranks(x), midranks(y))[0, 1],
            "mse_gain_pct": {
                k: gain(current["rmse"] ** 2, stats[k]["rmse"] ** 2)
                for k in ("mean", "median", "repeat", "zero")
            },
            "mae_gain_vs_mean_pct": gain(current["mae"], stats["mean"]["mae"]),
            "permutations": SHUFFLES,
            "at_least_as_good": exceed,
            "tail_fraction": tail,
            "omit_one": omission(x, y, 1),
            "omit_two": omission(x, y, 2),
        },
        "exploratory_followup": followup(x, adjacent, y, br),
        "paired_contrasts": {
            "gap_minus_recent_mse": current["rmse"] ** 2
            - recent["forecasts"]["persistence"]["rmse"] ** 2,
            "gap_minus_recent_mse_95": interval(bg[:, 2] - br[:, 2]),
            "gap_minus_recent_slope": gap["free_slope"] - recent["free_slope"],
            "gap_minus_recent_slope_95": interval(bg[:, 1] - br[:, 1]),
            "gap_minus_early_slope": gap["free_slope"] - early["free_slope"],
            "gap_minus_early_slope_95": interval(bg[:, 1] - be[:, 1]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan checksum mismatch")
    if sha256((HERE / "FOLLOWUP.md").read_bytes()).hexdigest() != FOLLOWUP:
        raise ValueError("Follow-up checksum mismatch")
    results = run(load(args.cache, args.download))
    # Limit machine-dependent roundoff in the published aggregate replay.
    encoded = json.dumps(results, allow_nan=False)
    rounded = json.loads(encoded, parse_float=lambda t: round(float(t), 6))
    if args.check:
        if rounded != json.loads((HERE / "results.json").read_text()):
            raise ValueError("Aggregate replay differs from results.json")
        print("All TRF interval aggregates verified.")
    else:
        print(json.dumps(rounded, indent=2))


if __name__ == "__main__":
    main()
