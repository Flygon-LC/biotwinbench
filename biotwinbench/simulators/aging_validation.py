"""Human measurement checks kept separate from the synthetic recovery contest."""

from statistics import median

from . import aging, aging_markers, aging_organs, human_body_engine, lifecourse


def _legacy(seed, arm):
    """Use the same developmental reserves, time grid and wild-type protocol."""
    handoff = list(lifecourse.childhood(lifecourse.birth_pair(seed)[arm]))[-1]
    protocol = human_body_engine.HumanBodyProtocol(end_age=80, dt_years=1 / 12)
    old = human_body_engine.run_human_body_experiment(protocol, seed, age20=handoff)
    return {"scenario": "baseline", "trajectory": old["trajectory"]}


def _error_pairs(current, legacy):
    result = {}
    for name, profile in current["profiles"].items():
        prior = legacy["profiles"][name]
        result[name] = {}
        for label, reference in profile["strata"].items():
            old = prior["strata"][label]["scores"]["model"]["mae"]
            result[name][label] = {
                **{method: s["mae"] for method, s in reference["scores"].items()},
                "legacy": old,
            }
    return result


def _summary(pairs):
    summary = {}
    for profile, strata in pairs[0]["mae"].items():
        summary[profile] = {}
        for stratum in strata:
            rows = [p["mae"][profile][stratum] for p in pairs]
            diffs = [r["model"] - r["legacy"] for r in rows]
            summary[profile][stratum] = {
                "paired_mae_difference": {
                    "min": min(diffs),
                    "median": median(diffs),
                    "max": max(diffs),
                },
                "lower_mae_counts": {
                    k: sum(r["model"] < r[k] for r in rows)
                    for k in ("legacy", "linear", "constant")
                },
            }
    return summary


def validate():
    """Compare four profiles at fixed parameters and test label specificity."""
    base = aging.simulate()
    organs = aging_organs.compare(base)
    cases = []
    for seed in (42, 0, 1, 2, 3):
        for arm in ("original", "reciprocal"):
            current = (
                organs
                if (seed, arm) == (42, "original")
                else aging_organs.compare(
                    aging.simulate(seed=seed, arm=arm, end_age=80)
                )
            )
            legacy = aging_organs.compare(_legacy(seed, arm))
            cases.append(
                {"seed": seed, "arm": arm, "mae": _error_pairs(current, legacy)}
            )
    return {
        "scope": "Descriptive checks against cross-sectional human measurements. No fitting, individual predictions or treatment inference.",
        "default": {"seed": 42, "arm": "original", "steps_per_year": 12},
        "organs": organs,
        "markers": aging_markers.compare(base),
        "sensitivity": {
            "design": "Five seeds on both developmental arms. Both body engines receive identical age-20 reserves. MAE in index points, difference = coupled minus legacy. Negative favors the coupled simulator. Counts are paired checks, not independent donors.",
            "pairs": cases,
            "summary": _summary(cases),
        },
    }
