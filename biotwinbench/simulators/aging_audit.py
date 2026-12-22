"""Paired model experiments, numerical controls and qualitative evidence checks."""

from collections import Counter
from statistics import fmean

from . import aging, aging_evidence
from .tissue_aging import Tissue


def _at(run, age):
    return run["trajectory"][age - 20]


def _readout(run, age):
    row = _at(run, age)
    return {
        key: fmean(t[key] for t in row["tissues"].values())
        for key in (
            "functional",
            "persistent",
            "vacant",
            "stem_reserve",
            "capacity",
            "reserve",
        )
    } | {"inflammation": row["systemic"]["inflammation"]}


def _refinement(run, refined):
    tissue = max(
        abs(a["tissues"][name][k] - b["tissues"][name][k])
        for a, b in zip(run["trajectory"], refined["trajectory"], strict=True)
        for name in a["tissues"]
        for k in (*Tissue._fields, "capacity", "reserve")
    )

    # A unit floor avoids dividing by zero for quantities that cross it.
    organs = max(
        abs(value - b["organs"][name][key]) / max(1, abs(b["organs"][name][key]))
        for a, b in zip(run["trajectory"], refined["trajectory"], strict=True)
        for name, organ in a["organs"].items()
        for key, value in organ.items()
    )
    return tissue, organs


def _recovery(control, injured):
    event = injured["injury"]
    age, organ = event["age"], event["organ"]

    def gap(year, target=organ, field="functional"):
        return (
            _at(control, year)["tissues"][target][field]
            - _at(injured, year)["tissues"][target][field]
        )

    loss = gap(age)
    return {
        "initial_functional_loss": loss,
        "fraction_of_gap_closed_after_one_year": 1 - gap(age + 1) / loss,
        "fraction_of_gap_closed_after_five_years": 1 - gap(age + 5) / loss,
        "excess_persistent_after_five_years": -gap(age + 5, organ, "persistent"),
        "excess_lung_signal_after_one_year": -gap(
            age + 1, "pulmonary", "inflammatory_signal"
        ),
    }


def _markers(baseline):
    # Keep the trivial null visible next to the real comparison.
    null = {
        "trajectory": [
            {
                "age": row["age"],
                "tissues": {
                    name: {"transient": 0, "persistent": row["age"] / 1000}
                    for name in row["tissues"]
                },
            }
            for row in baseline["trajectory"]
        ]
    }
    report = aging_evidence.compare(baseline)

    def tally(result):
        return dict(Counter(item["status"] for item in result["comparisons"]))

    return {
        **report,
        "status_counts": tally(report),
        "age_only_control": {
            "rule": "All tissues have burden age / 1000.",
            "status_counts": tally(aging_evidence.compare(null)),
        },
    }


def _organ_profiles(base):
    """Compare dimensionless age profiles. Never pool sexes or compare raw units."""
    ages = list(range(20, 81, 10))

    def profile(organ, field, source, male, female):
        def index(values):
            return [x / values[1] * 100 for x in values]

        model = index([_at(base, a)["organs"][organ][field] for a in ages])
        result = {"source": source, "model": model}
        for label, series in (("male", male), ("female", female)):
            reference = index(series)
            result[label] = {
                "reference": reference,
                "model_minus_reference_points": [
                    x - y for x, y in zip(model, reference, strict=True)
                ],
            }
        return result

    return {
        "scope": "Each series indexed to 100 at age 30. Cross-sectional references. The model has no sex strata. Measured filtration is body-surface indexed, the simulated proxy is not.",
        "ages": ages,
        "grip": profile(
            "musculoskeletal",
            "grip_strength_kg",
            "Dodds et al. (2014), Table 2, median kg. https://doi.org/10.1371/journal.pone.0113637",
            [40, 51, 50, 48, 45, 39, 32],
            [28, 31, 31, 29, 27, 24, 19],
        ),
        "filtration": profile(
            "renal",
            "egfr_ml_min",
            "Fenton et al. (2018), Table 1, mean measured GFR. https://doi.org/10.1186/s12882-018-1126-8",
            [100, 100, 96, 90, 83, 77, 70],
            [99, 99, 95, 87, 79, 71, 63],
        ),
    }


def audit():
    """Track errors in solver or wiring separately from scientific limitations."""
    peak = 0.0

    def run(scenario="baseline", **kwargs):
        nonlocal peak
        result = aging.simulate(scenario, **kwargs)
        peak = max(peak, result["peak_conservation_error"])
        return result

    base = run()
    names = [name for name in aging.SCENARIOS if name != "local_injury"]
    at80 = {"baseline": _readout(base, 80)}
    matched = True
    for name in names[1:]:
        other = run(name, end_age=80)
        matched &= base["trajectory"][:30] == other["trajectory"][:30]
        at80[name] = _readout(other, 80)
    # Vary clearance at both renewal settings. Keep the four raw endpoints.
    contrasts = {}
    for level, low, high in (
        ("default_renewal", "baseline", "faster_clearance"),
        (
            "limited_renewal",
            "impaired_regeneration",
            "faster_clearance_limited_renewal",
        ),
    ):
        contrasts[level] = {k: at80[high][k] - v for k, v in at80[low].items()}

    recovery = {}
    for age in (30, 80):
        injured = run(injury_organ="renal", injury_age=age, end_age=age + 5)
        matched &= injured["trajectory"][: age - 20] == base["trajectory"][: age - 20]
        recovery[str(age)] = _recovery(base, injured)
    refined = run(injury_organ="renal", injury_age=80, end_age=85, steps_per_year=24)
    error, organ_error = _refinement(injured, refined)
    for scenario in ("no_circulating_sasp", "no_transient_support"):
        params = {"change_age": 80, "end_age": 85}
        peer = run(scenario, **params)
        hit = run(scenario, **params, injury_organ="renal", injury_age=80)
        matched &= (
            hit["trajectory"][:60] == peer["trajectory"][:60] == base["trajectory"][:60]
        )
        recovery["80_" + scenario] = _recovery(peer, hit)

    late = recovery["80"]
    checks = {
        "no_pre_event_difference": matched,
        "conserved_sites": peak < 1e-10,
        "refinement_within_1e_minus_5": max(error, organ_error) < 1e-5,
        "clearance_affects_persistence": all(
            c["persistent"] < 0 for c in contrasts.values()
        ),
        "regeneration_affects_vacancies": at80["impaired_regeneration"]["vacant"]
        > at80["baseline"]["vacant"],
        "transient_support_affects_recovery": late[
            "fraction_of_gap_closed_after_one_year"
        ]
        > recovery["80_no_transient_support"]["fraction_of_gap_closed_after_one_year"],
        "circulation_affects_remote_signal": late["excess_lung_signal_after_one_year"]
        > recovery["80_no_circulating_sasp"]["excess_lung_signal_after_one_year"],
    }
    return {
        "scope": aging.SCOPE,
        "design": "Seed 42, original arm. Equal tissue weights. Mechanism changes at 50 except for the paired recovery controls at 80.",
        "numerics": {
            "peak_site_balance_error": peak,
            "max_annual_tissue_change_12_vs_24_steps": error,
            "max_scaled_organ_change_12_vs_24_steps": organ_error,
        },
        "checks": checks,
        "failures": [k for k, v in checks.items() if not v],
        "mean_at_age_80": at80,
        "faster_minus_default_clearance_at_age_80": contrasts,
        "renal_injury": {
            "design": "Transfer 15% of functional sites once. Compare with a same-age, same-settings uninjured peer.",
            "by_event_age": recovery,
        },
        "markers": _markers(base),
        "organ_profiles": _organ_profiles(base),
    }
