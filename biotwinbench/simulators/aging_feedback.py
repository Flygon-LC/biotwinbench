"""Compare both tissue feedback loops separately and together with human profiles."""

import hashlib
import json
from pathlib import Path
from statistics import fmean, linear_regression

from . import aging, aging_organs, aging_rna

FIXTURE = Path(__file__).with_name("aging_telomeres.json")
DIGEST = "41753e1128de2b30eb4e3677cba475ec0defc6aac8a81fd06fcd99dc77c3a02f"
DECADES = tuple(range(start, start + 10) for start in range(20, 80, 10))
BANDS = [f"{ages.start}–{ages.stop - 1}" for ages in DECADES]


def load_panel():
    data = FIXTURE.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Telomere measurements differ from the frozen panel")
    return json.loads(data)


def _retention(run):
    by_age = {
        row["age"]: 1 - row["tissues"]["immune_hematopoietic"]["telomere_attrition"]
        for row in run["trajectory"]
    }
    return [fmean(by_age[age] for age in ages) for ages in DECADES]


def _fit(features, target):
    """Accept only the means for the fitting cycle and eligible ages."""
    fits = {}
    for name, values in features.items():
        slope, intercept = linear_regression(values[: len(target)], target)
        fits[name] = {"slope": slope, "intercept": intercept}
    fits["constant"] = {"slope": 0.0, "intercept": fmean(target)}
    return fits


def _compare(cycles, features, fit, test, *, older=False):
    count = 3 if older else 6
    start = count if older else 0
    training = [row["mean"] for row in cycles[fit][:count]]
    fits = _fit(features, training)
    predictions = {
        name: [
            params["intercept"] + params["slope"] * x
            for x in features.get(name, features["age"])[start:]
        ]
        for name, params in fits.items()
    }
    if not older:
        predictions["training"] = training
    held_out = cycles[test][start:]
    observed = [row["mean"] for row in held_out]
    residuals = {
        name: [a - b for a, b in zip(pred, observed, strict=True)]
        for name, pred in predictions.items()
    }
    return {
        "fit_cycle": fit,
        "test_cycle": test,
        "fit_bands": BANDS[:count],
        "bands": BANDS[start:],
        "observed": observed,
        "counts": [row["n"] for row in held_out],
        "fits": fits,
        "predictions": predictions,
        "mae": {name: fmean(map(abs, diff)) for name, diff in residuals.items()},
        "diagnostics": {
            name: {
                "signed_errors": diff,
                "bias": fmean(diff),
                "rmse": fmean(d * d for d in diff) ** 0.5,
            }
            for name, diff in residuals.items()
        },
    }


def _telomeres(runs):
    panel = load_panel()
    features = {name: _retention(run) for name, run in runs.items()}
    features["age"] = [fmean(ages) for ages in DECADES]
    first, second = "1999-2000", "2001-2002"
    cycles = panel["cycles"]
    return {
        "source": panel["source"],
        "units": "Weighted mean leukocyte T/S ratio. Equal weight per decade in the fit and score.",
        "features": features,
        "primary": _compare(cycles, features, first, second),
        "reverse": _compare(cycles, features, second, first),
        "older": _compare(cycles, features, first, second, older=True),
        "older_reverse": _compare(cycles, features, second, first, older=True),
    }


def _rna(runs):
    panel = aging_rna.load_panel()
    features = {
        name: aging_rna._features(run["trajectory"], panel["systems"])
        for name, run in runs.items()
    }
    scores = {}
    for gene in aging_rna.GENES:
        results = {}
        for key, fit, test in (("mae", "fit", "test"), ("reverse_mae", "test", "fit")):
            methods = {
                name: aging_rna._evaluate(panel, x, gene, fit, test)
                for name, x in features.items()
            }
            # Both controls depend only on the human training split.
            controls = methods["original"]["mae"]
            results[key] = {
                **{name: v["mae"]["coupled"] for name, v in methods.items()},
                "age": controls["linear"],
                "training": controls["training"],
            }
            results[key + "_by_tissue"] = {
                organ: {
                    **{
                        name: v["tissues"][organ]["mae"]["coupled"]
                        for name, v in methods.items()
                    },
                    "age": row["mae"]["linear"],
                    "training": row["mae"]["training"],
                }
                for organ, row in methods["original"]["tissues"].items()
            }
        scores[gene] = results
    return scores


def _organs(runs):
    errors = {}
    for name, run in runs.items():
        for metric, profile in aging_organs.compare(run)["profiles"].items():
            for group, row in profile["strata"].items():
                label = metric.replace("_", " ").capitalize() + " · " + group
                errors.setdefault(label, {})[name] = row["scores"]["model"]["mae"]
                errors[label]["constant"] = row["scores"]["constant"]["mae"]
    return errors


def validate():
    """Run the fixed tissue feedback comparison with no tuning of dynamics."""
    settings = {"seed": 42, "arm": "original", "steps_per_year": 12, "end_age": 80}
    runs = {
        name: aging.simulate(feedback=name, **settings) for name in aging.FEEDBACK_MODES
    }
    return {
        "scope": (
            "Cross-sectional comparisons of group means. Telomeres are the new endpoint. "
            "GTEx RNA and organ profiles were seen previously. No individual predictions, "
            "senescent cell counts or treatment effects."
        ),
        "settings": settings,
        "telomeres": _telomeres(runs),
        "rna": _rna(runs),
        "organs": _organs(runs),
        "tissues_at_80": {
            mode: {
                name: {
                    k: t[k]
                    for k in (
                        "persistent",
                        "functional",
                        "telomere_attrition",
                        "stem_reserve",
                        "dna_damage",
                        "immune_workload",
                        "replicative_stress",
                        "reserve",
                    )
                    if k in t
                }
                for name, t in run["trajectory"][-1]["tissues"].items()
            }
            for mode, run in runs.items()
        },
    }
