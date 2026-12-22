"""Release-date-aware U.S. period projections and separate reconstructions."""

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
    if type(year) is not int or not 2020 <= year <= 2026:
        raise ValueError("Choose a forecast year from 2020 to 2026")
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


def _forecast(year, shape):
    selected = vintages(year)
    history = [period_tables.survival(y) for y in selected]
    anchor = {a: median(c[a] for c in history) for a in AGES}
    unlinked = {r["age"]: r["survival"] for r in virtual_human._reference()}
    return selected, {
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
    if use_period_rates:
        curves = _reconstruct(year, shape)
    else:
        _, curves = _forecast(year, shape)
    return {
        "scope": SCOPE,
        "mode": "reconstruction" if use_period_rates else "forecast",
        "year": year,
        "first_seed": seed,
        "pairs": pairs,
        "table_years": sources,
        "rate_years": [2019, year] if use_period_rates else [],
        "curves": curves,
    }


def _metrics(prediction, truth):
    errors = [prediction[a] - truth[a] for a in range(21, 101)]
    return {
        "mae_pp": 100 * fmean(map(abs, errors)),
        "rmse_pp": 100 * sqrt(fmean(x * x for x in errors)),
        "bias_pp": 100 * fmean(errors),
        "max_error_pp": 100 * max(map(abs, errors)),
    }


def audit():
    """Run a retrospective comparison with outcomes known during study design."""
    records = _panel(0, 32)
    shape = _mean_curve(records)
    evaluations = {}
    for year in EVALUATION:
        selected, forecast = _forecast(year, shape)
        reconstruction = _reconstruct(year, shape)
        truth = period_tables.survival(year)
        evaluations[str(year)] = {
            "table_years": selected,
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
        "same_2019_anchor_vs_2023": comparison,
    }
