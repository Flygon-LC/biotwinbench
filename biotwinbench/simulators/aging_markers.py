"""Exploratory cross-system marker ordering. See spec/aging_markers.md."""

from collections.abc import Mapping
from itertools import combinations, permutations
from math import isclose, isfinite
from statistics import fmean, geometric_mean
from typing import Any

from .aging_evidence import _SITES, _burden
from .human_body_engine import ORGAN_NAMES

_CURVES = ("model", "age_only", "pooled_age_only")
_AGES = range(20, 101)


def _curves(run):
    if (
        not isinstance(run, Mapping)
        or run.get("scenario") != "baseline"
        or type(run.get("seed")) is not int
        or run["seed"] != 42
        or run.get("arm") != "original"
        or run.get("injury", True) is not None
    ):
        raise ValueError("Expected seed 42, original arm, uninjured baseline")
    rows = run.get("trajectory")
    if not isinstance(rows, list) or len(rows) != len(_AGES):
        raise ValueError("Expected a full annual trajectory from age 20 through 100")

    local = {organ: {} for organ in ORGAN_NAMES}
    pooled = {}
    for age, row in zip(_AGES, rows, strict=True):
        if (
            not isinstance(row, Mapping)
            or type(row.get("age")) is not int
            or row["age"] != age
        ):
            raise ValueError(f"Expected an annual record at age {age}")
        for organ in ORGAN_NAMES:
            local[organ][age] = _burden(row, organ)
        pooled[age] = fmean(curve[age] for curve in local.values())
    # Both controls use the same tissue-specific age bands as the model.
    linear = {age: age / 1000 for age in _AGES}
    return {
        organ: {"model": curve, "age_only": linear, "pooled_age_only": pooled}
        for organ, curve in local.items()
    }


def _contrast(curve, middle, old):
    """Uniform-age estimate and extremes for any age weights in each band."""
    earlier = [curve[a] for a in range(middle[0], middle[1] + 1)]
    later = [curve[a] for a in range(old[0], old[1] + 1)]
    if min(earlier) <= 0 or not isfinite(max(later) / min(earlier)):
        raise ValueError(
            f"Undefined burden ratio for middle ages {middle} and old ages {old}"
        )
    return {
        "ratio": fmean(later) / fmean(earlier),
        "min_ratio": min(later) / max(earlier),
        "max_ratio": max(later) / min(earlier),
    }


def _order(a, b):
    if isclose(a, b, rel_tol=1e-12):
        return 0
    return 1 if a > b else -1


def _score(systems, curve):
    """Compare each unordered pair once, always orienting by observed ratio."""
    concordant = ties = observed_ties = 0
    discordant_pairs = []
    stable_matches = stable_reversals = 0
    for a, b in combinations(sorted(systems), 2):
        observed = _order(systems[a]["marker_ratio"], systems[b]["marker_ratio"])
        if not observed:
            observed_ties += 1
            continue
        if observed < 0:
            a, b = b, a
        high, low = systems[a][curve], systems[b][curve]
        predicted = _order(high["ratio"], low["ratio"])
        if predicted > 0:
            concordant += 1
        elif predicted < 0:
            discordant_pairs.append([a, b])
        else:
            ties += 1
        if _order(high["min_ratio"], low["max_ratio"]) > 0:
            stable_matches += 1
        elif _order(high["max_ratio"], low["min_ratio"]) < 0:
            stable_reversals += 1

    pairs = concordant + len(discordant_pairs) + ties
    return {
        "pairs": pairs,
        "observed_ties_excluded": observed_ties,
        "concordant": concordant,
        "discordant": len(discordant_pairs),
        "discordant_pairs_higher_marker_first": discordant_pairs,
        "ties": ties,
        "concordance": (concordant + 0.5 * ties) / pairs if pairs else None,
        "age_sensitivity": {
            "always_concordant": stable_matches,
            "always_discordant": stable_reversals,
            "unresolved": pairs - stable_matches - stable_reversals,
        },
    }


def _label_permutation(systems, curves):
    """Keep the donor bands fixed and reassign whole trajectories without replacement."""
    names = sorted(systems)
    indices = range(len(names))
    # Rows are the sampled systems, columns are candidate trajectories.
    ratios = [
        [
            _contrast(
                curves[source]["model"],
                systems[target]["middle_ages"],
                systems[target]["old_ages"],
            )["ratio"]
            for source in names
        ]
        for target in names
    ]
    observed = [systems[name]["marker_ratio"] for name in names]
    # Orient each distinct pair once and compare integer half-points exactly.
    pairs = [
        (i, j) for i in indices for j in indices if _order(observed[i], observed[j]) > 0
    ]

    def half_points(assignment):
        return sum(
            1 + _order(ratios[i][assignment[i]], ratios[j][assignment[j]])
            for i, j in pairs
        )

    identity = half_points(indices)
    points = [half_points(p) for p in permutations(indices)]
    below = sum(score < identity for score in points)
    return {
        "scope": "All curve assignments including identity. Descriptive counts only, no p-value.",
        "permutations": len(points),
        "at_least_observed": len(points) - below,
        "equal_observed": points.count(identity),
        "below_observed": below,
        "identity_concordance": identity / (2 * len(pairs)) if pairs else None,
        "mean_concordance": sum(points) / (2 * len(pairs) * len(points))
        if pairs
        else None,
    }


def _marker(marker, curves):
    systems = {}
    excluded = []
    for site in _SITES:
        stain = getattr(site, marker)
        region = {"panel": stain.panel, "tissue": site.tissue}
        if stain.folds is None or site.organ is None:
            reason = "undetected" if stain.folds is None else "unmapped_tissue"
            excluded.append({**region, "reason": reason})
            continue
        middle, old = stain.folds
        if site.organ not in systems:
            systems[site.organ] = {
                "middle_ages": list(site.middle),
                "old_ages": list(site.old),
                "regions": [],
                **{
                    key: _contrast(curve, site.middle, site.old)
                    for key, curve in curves[site.organ].items()
                },
            }
        system = systems[site.organ]
        if system["middle_ages"] != list(site.middle) or system["old_ages"] != list(
            site.old
        ):
            raise ValueError("Cannot combine regions with different donor age bands")
        system["regions"].append(
            {
                **region,
                "middle_fold_vs_young": middle,
                "old_fold_vs_young": old,
                "marker_ratio": old / middle,
                "old_vs_middle_p_less_than": stain.p_lt,
            }
        )

    for system in systems.values():
        ratios = [r["marker_ratio"] for r in system["regions"]]
        system["marker_ratio"] = (
            ratios[0] if len(ratios) == 1 else geometric_mean(ratios)
        )

    # Keep a single vote per system. Show how using each skin layer alone
    # changes the score, without choosing a layer using the simulated values.
    sensitivity = {}
    for organ, system in systems.items():
        if len(system["regions"]) < 2:
            continue
        for region in system["regions"]:
            alternate = {
                **systems,
                organ: {**system, "marker_ratio": region["marker_ratio"]},
            }
            sensitivity[region["panel"]] = {
                key: _score(alternate, key)["concordance"] for key in _CURVES
            }
    return {
        "systems": systems,
        "scores": {key: _score(systems, key) for key in _CURVES},
        "label_permutation": _label_permutation(systems, curves),
        "region_sensitivity": sensitivity,
        "excluded": excluded,
    }


def compare(run: Mapping[str, Any]) -> dict[str, Any]:
    """Compare all measurable mapped marker ratios in a full seed-42 baseline."""
    curves = _curves(run)
    return {
        "scope": "Exploratory ordering of cross-sectional marker changes. No fitting or clinical inference.",
        "source": {
            "citation": "Idda et al. (2020), Tables 1–2 and Figures 1–9",
            "url": "https://doi.org/10.18632/aging.102903",
            "cores_per_tissue_per_age_group": 5,
            "measurement": "Old divided by middle-aged fold in percentage positive for each stain.",
        },
        "design": {
            "run": "Uninjured baseline, seed 42, original arm, ages 20–100.",
            "model": "Persistent plus transient fractions of all tissue sites.",
            "age_only": "Age divided by 1000, identical across systems.",
            "pooled_age_only": "Mean model burden across all ten systems at each age.",
            "ratio": "Old mean divided by middle-aged mean, equal weight per integer age.",
            "age_sensitivity": "Strictly separated ratio ranges under arbitrary weights within each age band.",
            "regions": "Geometric mean within system. Also report each duplicate region alone.",
            "concordance": "One point per matching system pair, half for a predicted tie. "
            "Exclude observed ties. Relative tie tolerance 1e-12.",
        },
        "limitations": [
            "A stain cannot identify a latent cell state or the duration of senescence.",
            "Different donor ages alone can rank systems. Age ranges are not confidence intervals.",
            "Published folds are rounded. Unmarked contrasts are included regardless of significance.",
            "Pairs share systems. Small samples and cell composition can change the ordering.",
        ],
        "markers": {name: _marker(name, curves) for name in ("p16", "p21")},
    }
