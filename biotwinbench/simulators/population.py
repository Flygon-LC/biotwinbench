"""Release-date-aware U.S. period projections and separate reconstructions."""

from itertools import pairwise
from math import exp, fsum, log, sqrt
from statistics import fmean, median

from . import period_rates, period_tables, virtual_human

AGES = range(20, 101)
EVALUATION = range(2020, 2025)
BANDS = range(20, 100, 5)
SCOPE = (
    "U.S. period survival conditional on reaching age 20. "
    "A synthetic population scenario, unsuitable for individual prognosis."
)


def vintages(year):
    """Use five consecutive period tables published before the target year."""
    if type(year) is not int or not 2018 <= year <= 2027:
        raise ValueError("Choose a forecast year from 2018 to 2027")
    available = sorted(
        y
        for y in period_tables.YEARS
        if y < year and period_tables.RELEASED[y] < f"{year}-01-01"
    )
    selected = available[-5:]
    if len(selected) != 5 or selected[-1] - selected[0] != 4:
        raise ValueError("Need five consecutive earlier tables")
    return selected


def _panel(seed, pairs):
    if (
        type(seed) is not int
        or seed < 0
        or type(pairs) is not int
        or not 1 <= pairs <= 256
    ):
        raise ValueError("Choose a nonnegative seed and 1 to 256 pairs")
    records = []
    _, clock = virtual_human._growth_clock()
    for i in range(seed, seed + pairs):
        _, _, ledgers = virtual_human._prenatal(i, 1.0)
        for _, _, _, adult in virtual_human._linked_adults(
            ledgers, clock, 0.08, 0.045, "wildtype_human_aging", i
        ):
            records.append(
                {
                    r["age"]: r["survival"]
                    for r in adult["trajectory"]
                    if r["age"] <= 100
                }
            )
    return records


def _mean_curve(curves):
    return {a: fmean(c[a] for c in curves) for a in AGES}


def _annual(curve):
    return {a: log(curve[a] / curve[a + 1]) for a in range(20, 100)}


def _allocate(anchor, shape):
    """Keep five-year log hazards and distribute them by simulated age."""
    weights = _annual(shape)
    hazard = {}
    for b in BANDS:
        total = log(anchor[b] / anchor[b + 5])
        denom = fsum(weights[a] for a in range(b, b + 5))
        for a in range(b, b + 5):
            hazard[a] = total * weights[a] / denom if denom else total / 5
    return hazard


def _curve(hazard):
    result = {20: 1.0}
    for a in range(20, 100):
        result[a + 1] = result[a] * exp(-hazard[a])
    return result


def _trend_guard(history):
    """Avoid extending a trend dominated by a single inter-table change."""
    changes = [
        fsum(abs(after[a] - before[a]) for a in range(21, 101))
        for before, after in pairwise(history)
    ]
    total = fsum(changes)
    share = max(changes) / total if total else 0.0
    return {"largest_change_share": share, "fallback_to_median": share > 0.5}


def _trend_curves(year, periods, history):
    """Extrapolate log band hazards using repeated-median slopes."""
    full, half = {}, {}
    for b in BANDS:
        # The five-year cumulative hazard is positive in every bundled band.
        levels = {
            y: log(log(c[b] / c[b + 5])) for y, c in zip(periods, history, strict=True)
        }
        slope = median(
            median((z - value) / (t - y) for t, z in levels.items() if t != y)
            for y, value in levels.items()
        )
        for scale, hazards in ((1.0, full), (0.5, half)):
            # Recenter on the median after projecting each period to the
            # target. Use elapsed period years, including the publication lag.
            level = median(
                value + scale * slope * (year - y) for y, value in levels.items()
            )
            hazards.update(dict.fromkeys(range(b, b + 5), exp(level) / 5))
    return _curve(full), _curve(half)


def _forecast(year, shape):
    selected = vintages(year)
    history = [period_tables.survival(y) for y in selected]
    anchor = {a: median(c[a] for c in history) for a in AGES}
    unlinked = {r["age"]: r["survival"] for r in virtual_human._reference()}
    curves = {
        "latest_table": history[-1],
        "median_only": anchor,
        "linked_forecast": _curve(_allocate(anchor, shape)),
        "unlinked_shape": _curve(_allocate(anchor, unlinked)),
        "flat_shape": _curve(
            {
                a: log(anchor[b] / anchor[b + 5]) / 5
                for b in BANDS
                for a in range(b, b + 5)
            }
        ),
    }
    guard = _trend_guard(history)
    trend, half = _trend_curves(year, selected, history)
    fallback = guard["fallback_to_median"]
    curves["guarded_trend"] = (curves["flat_shape"] if fallback else trend).copy()
    curves["guarded_linked"] = (
        curves["linked_forecast"].copy()
        if fallback
        else _curve(_allocate(trend, shape))
    )
    curves["unguarded_trend"] = trend
    curves["guarded_half_trend"] = curves["flat_shape"].copy() if fallback else half
    return selected, curves, guard


def _reconstruct(year, shape):
    # This comparison deliberately includes same-year grouped mortality.
    prior = period_tables.survival(2019)
    start, end = period_rates.rates(2019), period_rates.rates(year)
    multiplier = {b: end[b] / start[b] for b in start}

    def apply(hazard):
        return _curve(
            {
                a: h * multiplier[min(85, 15 + (a - 15) // 10 * 10)]
                for a, h in hazard.items()
            }
        )

    return {
        "fixed_2019": prior,
        "rates_only": apply(_annual(prior)),
        "linked_reconstruction": apply(_allocate(prior, shape)),
    }


def project(year, *, seed=0, pairs=32, use_period_rates=False):
    """Generate a curve without consulting the target single-age table."""
    if type(use_period_rates) is not bool:
        raise ValueError("Expected a boolean use_period_rates")
    if use_period_rates:
        if type(year) is not int or year not in EVALUATION:
            raise ValueError("Choose a reconstruction year from 2020 to 2024")
        sources = [2019]
    else:
        sources = vintages(year)
    shape = _mean_curve(_panel(seed, pairs))
    report = {
        "scope": SCOPE,
        "mode": "reconstruction" if use_period_rates else "forecast",
        "year": year,
        "first_seed": seed,
        "pairs": pairs,
        "table_years": sources,
        "rate_years": [2019, year] if use_period_rates else [],
    }
    if use_period_rates:
        report["curves"] = _reconstruct(year, shape)
    else:
        _, report["curves"], report["trend_guard"] = _forecast(year, shape)
    return report


def _metrics(prediction, truth):
    errors = [prediction[a] - truth[a] for a in range(21, 101)]
    return {
        "mae_pp": 100 * fmean(map(abs, errors)),
        "rmse_pp": 100 * sqrt(fmean(x * x for x in errors)),
        "bias_pp": 100 * fmean(errors),
        "max_error_pp": 100 * max(map(abs, errors)),
    }


def _trend_sensitivity(evaluations):
    """Re-average the fixed forecasts, omitting one year or input window."""
    windows = {}
    for year, row in evaluations.items():
        periods = row["table_years"]
        windows.setdefault(f"{periods[0]}-{periods[-1]}", []).append(year)

    def omit(years):
        kept = [row["forecast"] for y, row in evaluations.items() if y not in years]
        return {
            name: fmean(scores[name]["mae_pp"] for scores in kept)
            for name in ("flat_shape", "guarded_trend", "guarded_linked")
        }

    return {
        "omit_year": {year: omit([year]) for year in evaluations},
        "omit_window": {window: omit(years) for window, years in windows.items()},
    }


def _earlier_check(shape):
    """Keep pre-2020 forecast comparisons out of the development mean."""
    years = {}
    for year in (2018, 2019):
        periods, forecasts, guard = _forecast(year, shape)
        truth = period_tables.survival(year)
        years[str(year)] = {
            "table_years": periods,
            "trend_guard": guard,
            "mae_pp": {k: _metrics(c, truth)["mae_pp"] for k, c in forecasts.items()},
        }
    return {
        "method": (
            "Same rule applied after method selection to two earlier years. "
            "These public tables also appear as inputs for later forecasts."
        ),
        "by_year": years,
        "mean_mae_pp": {
            k: fmean(row["mae_pp"][k] for row in years.values())
            for k in years["2018"]["mae_pp"]
        },
    }


def audit():
    """Run a retrospective comparison with outcomes known during study design."""
    records = _panel(0, 32)
    shape = _mean_curve(records)
    evaluations = {}
    for year in EVALUATION:
        selected, forecast, guard = _forecast(year, shape)
        reconstruction = _reconstruct(year, shape)
        truth = period_tables.survival(year)
        evaluations[str(year)] = {
            "table_years": selected,
            "trend_guard": guard,
            "forecast": {k: _metrics(c, truth) for k, c in forecast.items()},
            "reconstruction": {
                k: _metrics(c, truth) for k, c in reconstruction.items()
            },
        }
    prior, target = period_tables.survival(2019), period_tables.survival(2023)
    legacy = []
    for c in records:
        rows = [{"age": a, "survival": c[a]} for a in AGES]
        legacy.append(
            {r["age"]: r["survival"] for r in virtual_human.adjust_survival(rows)}
        )
    comparison = {
        name: _metrics(c, target)
        for name, c in (
            ("legacy_pooled", _mean_curve(legacy)),
            ("recalibrated_pooled", _curve(_allocate(prior, shape))),
            ("flat_2019", _curve(_allocate(prior, dict.fromkeys(AGES, 1.0)))),
            ("fixed_2019", prior),
        )
    }
    averages = {}
    for section in ("forecast", "reconstruction"):
        averages[section] = {
            k: fmean(item[section][k]["mae_pp"] for item in evaluations.values())
            for k in evaluations["2020"][section]
        }
    return {
        "scope": SCOPE,
        "pairs": 32,
        "first_seed": 0,
        "ages_per_year": 80,
        "units": "percentage points",
        "method": (
            "Retrospective comparison with outcomes known during study design. "
            "Each age and year receives equal weight. "
            "Only reconstruction uses same-year death rates."
        ),
        "mean_mae_pp": averages,
        "by_year": evaluations,
        "trend_sensitivity_mae_pp": _trend_sensitivity(evaluations),
        "earlier_forecast_check": _earlier_check(shape),
        "same_2019_anchor_vs_2023": comparison,
    }
