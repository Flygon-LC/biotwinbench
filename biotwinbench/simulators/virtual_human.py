"""Linked synthetic development, growth and aging, with separate population references."""

import csv
from dataclasses import asdict
from functools import lru_cache
from math import log
from random import Random
from statistics import fmean, median

from ..grader import _is_finite_number
from ..loader import repo_root
from . import (
    adult_validation,
    development_engine,
    growth,
    human_body_engine,
    lifecourse,
)

SCOPE = (
    "A synthetic paired experiment. Prenatal masses are substrate equivalents. "
    "Postnatal survival is conditional on live birth. These are not individual forecasts."
)


def _growth_clock():
    """Equal-weight chart mean, then distribute the same 18 model years over ages 2–20."""
    heights = {
        a: fmean(
            growth.reference_growth(a, s)["stature_cm"] for s in ("male", "female")
        )
        for a in range(2, 21)
    }
    scale = 18 / (heights[20] - heights[2])
    return heights, [1.0, 1.0] + [
        (heights[y + 1] - heights[y]) * scale for y in range(2, 20)
    ]


def _reference():
    protocol = human_body_engine.HumanBodyProtocol(end_age=100)
    return human_body_engine.run_human_body_experiment(protocol)["trajectory"]


@lru_cache(maxsize=1)
def _scales():
    # Fit one baseline multiplier per five-year band on the *unlinked* default.
    # Do not refit per simulated arm, intervention, or test population.
    train = adult_validation.training_survival()
    base = {r["age"]: r["survival"] for r in _reference()}
    return {
        a: log(train[a] / train[a + 5]) / log(base[a] / base[a + 5])
        for a in range(20, 100, 5)
    }


def adjust_survival(trajectory):
    """Rescale conditional hazard increments through age 100. Keep raw outputs intact."""
    factors = _scales()
    adjusted = [{"age": 20, "survival": 1.0}]
    if not isinstance(trajectory, (list, tuple)) or not trajectory:
        raise ValueError("Expected a nonempty trajectory")
    for age, row in enumerate(trajectory[:81], 20):
        if (
            not isinstance(row, dict)
            or type(row.get("age")) is not int
            or row["age"] != age
            or not _is_finite_number(row.get("survival"))
        ):
            raise ValueError("Expected annual age and survival records")
    if trajectory[0]["survival"] != 1:
        raise ValueError("Expected a trajectory conditional on age 20")
    prev = 1.0
    for age, row in enumerate(trajectory[1:81], 21):
        raw = row["survival"]
        if not 0 <= raw <= prev:
            raise ValueError("Expected annual nonincreasing survival")
        ratio = (raw / prev) ** factors[(age - 1) // 5 * 5] if prev else 0.0
        adjusted.append({"age": age, "survival": adjusted[-1]["survival"] * ratio})
        prev = raw
    return adjusted


def _prenatal(seed, supply_scale):
    # Activation, the placental draw and all supply terms are paired between arms.
    activation = development_engine.run_development_experiment(
        "zygote_to_morula", seed
    )["result"]
    params = development_engine.get_builtin_protocol(
        "inheritance_to_birth"
    ).params.copy()
    params["capacity"] *= activation["outputs"]["atp"] / 0.70
    params["delta"] *= supply_scale
    trace = {}
    ledgers = development_engine.simulate_inheritance_to_birth(
        Random(seed), **params, trace=trace
    )
    return activation, trace, ledgers


def _linked_adults(ledgers, clock, catchup, loss, protocol, seed):
    """Run the raw handoff without reading the mortality reference series."""
    for name, birth in lifecourse.endowments(ledgers).items():
        history = list(lifecourse.childhood(birth, catchup, loss, growth_weights=clock))
        adult = human_body_engine.run_human_body_experiment(
            protocol, seed, age20=history[-1]
        )
        yield name, birth, history, adult


def simulate(
    seed=42,
    protocol="wildtype_human_aging",
    *,
    supply_scale=1.0,
    catchup=0.08,
    loss=0.045,
):
    """One coupled run. The annual timeline owns each age exactly once, including age 20."""
    if not all(_is_finite_number(v) for v in (supply_scale, catchup, loss)):
        raise ValueError("All model coefficients must be finite numbers")
    if type(seed) is not int or seed < 0 or not 0.85 <= supply_scale <= 1.15:
        raise ValueError("Provide a nonnegative integer seed and supply_scale in [0.85,1.15]")
    if protocol not in human_body_engine.list_builtin_protocols():
        raise ValueError("Unknown adult protocol")
    activation, trace, ledgers = _prenatal(seed, supply_scale)
    heights, clock = _growth_clock()
    survival = adult_validation.training_child_survival()
    arms = {}
    for name, birth, history, adult in _linked_adults(ledgers, clock, catchup, loss, protocol, seed):
        # Keep the native adult simulation separate from the reference-adjusted series.
        raw = adult.pop("trajectory")
        calibrated = {r["age"]: r["survival"] for r in adjust_survival(raw)}
        timeline = []
        for age, state in enumerate(history):
            timeline.append(
                {
                    "age": age,
                    "stature_reference_cm": heights.get(age),
                    "mean_end_kb": fmean(state.ends),
                    "short_end_count": sum(k < 5 for k in state.ends),
                    "reserves": lifecourse.adult_reserves(state),
                    "survival_from_birth": survival[age],
                }
            )
        for row in raw:
            age = row["age"]
            if age > 20:
                timeline.append({"age": age})
            timeline[-1].update(
                {
                    "adult": row,
                    "survival_from_birth": survival[20] * calibrated[age]
                    if age <= 100
                    else None,
                }
            )
        timeline[20]["applied_reserves"] = timeline[20]["adult"].pop("applied_reserves")
        arms[name] = {
            "prenatal": trace[name],
            "delivery": ledgers[name],
            "birth": asdict(birth),
            "years": timeline,
            "raw_adult_summary": adult,
        }
    summary = {}
    for name, arm in arms.items():
        summary[name] = {
            "mean_birth_mass_equivalent": arm["delivery"]["mean_mass"],
            "delivered_by_day_280": arm["delivery"]["outputs"]["delivered"],
            "nephron_reserve_at_20": arm["years"][20]["reserves"]["nephron_reserve"],
            "survival_from_birth_at_80": arm["years"][80]["survival_from_birth"],
            "raw_healthspan": arm["raw_adult_summary"]["healthspan"],
        }
    return {
        "scope": SCOPE,
        "seed": seed,
        "protocol": protocol,
        "activation": activation,
        "parameters": {"supply_scale": supply_scale, "catchup": catchup, "loss": loss},
        "summary": summary,
        "arms": arms,
    }


def _distribution(xs):
    values = sorted(xs)
    return {
        "min": values[0],
        "median": median(values),
        "max": values[-1],
        "mean": fmean(values),
    }


def cohort(seed=42, size=8, protocol="wildtype_human_aging", **kwargs):
    """Compute paired contrasts before aggregating over shared synthetic draws."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Provide a nonnegative integer seed")
    if type(size) is not int or not 1 <= size <= 256:
        raise ValueError("Use 1 to 256 paired draws")
    first = simulate(seed, protocol, **kwargs)
    rows = [first["summary"]] + [
        simulate(seed + i, protocol, **kwargs)["summary"] for i in range(1, size)
    ]
    return {
        "scope": SCOPE,
        "first_seed": seed,
        "pairs": size,
        "protocol": protocol,
        "parameters": first["parameters"],
        "reciprocal_minus_original": {
            k: _distribution([r["reciprocal"][k] - r["original"][k] for r in rows])
            for k in rows[0]["original"]
        },
    }


def _survival_metrics(rows):
    report = adult_validation.validation_report(rows)
    return {
        k: report[k]
        for k in (
            "mean_absolute_error",
            "max_absolute_error",
            "age_at_max_absolute_error",
        )
    }


def validate(seed=42):
    """Report discrepancies, including an earlier-table persistence baseline."""
    pair = simulate(seed)
    reference = _reference()
    prior = [
        {"age": age, "survival": s}
        for age, s in adult_validation.training_survival().items()
    ]
    metrics = {
        "unlinked_raw": _survival_metrics(reference),
        "unlinked_adjusted": _survival_metrics(adjust_survival(reference)),
        "prior_table_only": _survival_metrics(prior),
    }
    who = repo_root() / "benchmarks/ontogenybench/data/22_who_efw.tsv"
    with who.open(encoding="utf-8") as stream:
        medians = {
            int(r["week_ga"]): int(r["p50_g"])
            for r in csv.DictReader(stream, delimiter="\t")
        }
    shape = {}
    for name, arm in pair["arms"].items():
        rows = [y["adult"] for y in arm["years"] if y["age"] >= 20]
        metrics[name + "_raw"] = _survival_metrics(rows)
        metrics[name + "_adjusted"] = _survival_metrics(adjust_survival(rows))
        # Compare normalized shapes only. A mass-equivalent is not a gram.
        mass = {r["day_pf"]: r["mass_equivalent"] for r in arm["prenatal"]["daily"]}
        errors = [
            mass[7 * week - 14] / mass[266] - m / medians[40]
            for week, m in medians.items()
            if week < 40
        ]
        shape[name] = {
            "n": len(errors),
            "mean_absolute_fraction_error": fmean(map(abs, errors)),
        }
    return {
        "scope": SCOPE,
        "seed": seed,
        "prenatal_shape_vs_who_table_11": shape,
        "stature": growth.validation_report(),
        "survival_train": adult_validation.TRAINING_SOURCE,
        "survival_comparison": adult_validation.validation_report(reference)["source"],
        "five_year_hazard_scales": {str(k): v for k, v in _scales().items()},
        "conditional_survival_21_to_100": metrics,
    }


def validate_panel(seed=0, size=32):
    """Compare sensitivity across draws to the same fixed population references."""
    if type(seed) is not int or seed < 0 or type(size) is not int or not 1 <= size <= 256:
        raise ValueError("Provide a nonnegative integer seed and 1 to 256 paired draws")
    metrics = [
        validate(seed + i)["conditional_survival_21_to_100"] for i in range(size)
    ]
    persistence = metrics[0]["prior_table_only"]["mean_absolute_error"]
    arms = {}
    for arm in ("original", "reciprocal"):
        raw = [r[arm + "_raw"]["mean_absolute_error"] for r in metrics]
        adjusted = [r[arm + "_adjusted"]["mean_absolute_error"] for r in metrics]
        arms[arm] = {
            "raw_mae": _distribution(raw),
            "adjusted_mae": _distribution(adjusted),
            "improved_vs_raw": sum(a < r for a, r in zip(adjusted, raw, strict=True)),
            "improved_vs_prior_table": sum(a < persistence for a in adjusted),
        }
    return {
        "first_seed": seed,
        "pairs": size,
        "scope": "Sensitivity to synthetic starting conditions using one fixed population comparison.",
        "prior_table_mae": persistence,
        "arms": arms,
    }
