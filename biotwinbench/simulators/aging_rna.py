"""Map synthetic senescent-site changes to aggregate tissue RNA contrasts.

This observation model never feeds expression back into cell transitions.
The frozen fitting protocol and independent checks are in spec/aging_rna_plan.md.
"""

import hashlib
import json
from itertools import combinations
from math import fsum, isclose, log2
from pathlib import Path
from statistics import fmean, geometric_mean

from ..grader import _is_finite_number
from . import aging

FIXTURE = Path(__file__).with_name("aging_gtex_v8.json")
DIGEST = "0ccdabad8f9517002066e93567a1bb0deb9cea74c7d4038295c8204d5f33a1e0"
GENES = ("CDKN2A", "CDKN1A")
BANDS = (range(20, 40), range(40, 50), range(50, 60), range(60, 70))
METHODS = ("coupled", "shared", "linear", "flat", "age_mean", "training")

# Approximate means in percent, digitized from Park et al. (2024), Fig. S1a.
# CC BY 4.0. Each compartment has younger and older group means, in that order.
_PARK = {
    "gi_microbiome": {
        "epithelium": (0.119084, 0.164885),
        "stroma": (0.40243, 0.591456),
    },
    "pulmonary": {"alveola": (0.14275, 0.181271), "stroma": (0.223936, 0.240275)},
    "metabolic_hepatic": {"parenchyma": (0.008061, 0.013433)},
}


def load_panel():
    data = FIXTURE.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("GTEx aggregate file differs from the frozen panel")
    return json.loads(data)


def _changes(values):
    return [x - values[0] for x in values]


def _bands(annual):
    return [fmean(annual[age] for age in years) for years in BANDS]


def _features(trajectory, systems):
    """Within-tissue log changes relative to ages 20–39, without RNA data."""
    if (
        not isinstance(trajectory, list)
        or len(trajectory) < 50
        or any(
            not isinstance(row, dict)
            or type(row.get("age")) is not int
            or row["age"] != age
            for age, row in enumerate(trajectory[:50], 20)
        )
    ):
        raise ValueError("Expected annual tissue records from age 20 through 69")
    features = {}
    for system in systems:
        annual = {}
        for row in trajectory[:50]:
            try:
                tissue = row["tissues"][system]
                persistent, transient, vacant = (
                    tissue[k] for k in ("persistent", "transient", "vacant")
                )
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Missing site fractions for {system}") from exc
            if not all(
                _is_finite_number(v) and 0 <= v <= 1
                for v in (persistent, transient, vacant)
            ):
                raise ValueError(f"Invalid site fractions for {system}")
            occupied = 1 - vacant
            arrested = persistent + transient
            if not 0 < arrested <= occupied <= 1:
                raise ValueError("Expected some arrested sites among occupied sites")
            annual[row["age"]] = log2(arrested / occupied)
        features[system] = _changes(_bands(annual))
    return features


def _expression(panel, gene, split):
    return {
        system: _changes([r[gene]["mean"] for r in data[split]])
        for system, data in panel["systems"].items()
    }


def _slopes(inputs, targets):
    """Least-squares fits through zero with nonnegative slopes and fixed pooling."""
    numer = {}
    denom = {}
    for system, x in inputs.items():
        numer[system] = fsum(a * b for a, b in zip(x, targets[system], strict=True))
        denom[system] = fsum(a * a for a in x)
    if min(denom.values()) <= 0:
        raise ValueError("Cannot calibrate a constant trajectory")
    shared = max(0.0, fsum(numer.values()) / fsum(denom.values()))
    local = {s: max(0.0, numer[s] / denom[s]) for s in inputs}
    return shared, {s: (shared + value) / 2 for s, value in local.items()}


def _fit(features, training):
    """Only training contrasts and simulated states enter any prediction."""
    shared, slopes = _slopes(features, training)
    ages = _changes([fmean(band) for band in BANDS])
    _, linear = _slopes(dict.fromkeys(features, ages), training)
    means = [fmean(values) for values in zip(*training.values(), strict=True)]
    predictions = {}
    for system, x in features.items():
        predictions[system] = {
            "coupled": [slopes[system] * v for v in x],
            "shared": [shared * v for v in x],
            "linear": [linear[system] * age for age in ages],
            "flat": [0.0] * len(BANDS),
            "age_mean": means.copy(),
            "training": training[system].copy(),
        }
    return predictions, {"shared": shared, "coupled": slopes, "linear": linear}


def _order(a, b):
    return 0 if isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) else (1 if a > b else -1)


def _ordering(reference, predicted):
    """Give predicted ties half credit. Skip unorderable reference pairs."""
    wins = ties = total = 0
    for a, b in combinations(reference, 2):
        target = _order(reference[a], reference[b])
        if target:
            guess = _order(predicted[a], predicted[b])
            total += 1
            wins += guess == target
            ties += guess == 0
    return {
        "pairs": total,
        "concordant": wins,
        "ties": ties,
        "concordance": (wins + 0.5 * ties) / total if total else None,
    }


def _reference(panel, feedback="original"):
    run = aging.simulate(
        seed=42, arm="original", end_age=69, steps_per_year=12, feedback=feedback
    )
    return _features(run["trajectory"], panel["systems"])


def project(run):
    """Apply fixed reference calibration to another uninjured baseline.

    Alternative starting conditions are synthetic sensitivity checks. Fitting
    uses the default seed and arm for the selected feedback mode.
    """
    if (
        not isinstance(run, dict)
        or run.get("scenario") != "baseline"
        or run.get("injury", True) is not None
    ):
        raise ValueError("RNA readouts require an uninjured baseline")
    panel = load_panel()
    features = _features(run.get("trajectory"), panel["systems"])
    reference = _reference(panel, run.get("feedback", "original"))
    markers = {}
    for gene in GENES:
        _, slopes = _slopes(reference, _expression(panel, gene, "fit"))
        markers[gene] = {s: [slopes[s] * v for v in x] for s, x in features.items()}
    return {
        "bands": panel["bands"],
        "scope": (
            "Synthetic changes in mean log2(1 + TPM) versus ages 20–39. "
            "Calibrated on the reference baseline for this feedback mode. Other starting conditions are exploratory. "
            "No cell counts or treatment inference."
        ),
        "predicted_changes": markers,
    }


def _evaluate(panel, features, gene, fit, test):
    trained, slopes = _fit(features, _expression(panel, gene, fit))
    held_out = _expression(panel, gene, test)
    rows = {}
    for system, data in panel["systems"].items():
        obs = held_out[system]
        pred = trained[system]
        rows[system] = {
            "tissue": data["tissue"],
            "fit_n": [r["n"] for r in data[fit]],
            "test_n": [r["n"] for r in data[test]],
            "observed": obs,
            "predictions": pred,
            "mae": {
                k: fmean(abs(a - b) for a, b in zip(obs[1:], p[1:], strict=True))
                for k, p in pred.items()
            },
        }
    ranks = {}
    for i, band in enumerate(panel["bands"][1:], 1):
        obs = {s: v[i] for s, v in held_out.items()}
        ranks[band] = {
            k: _ordering(obs, {s: v[k][i] for s, v in trained.items()}) for k in METHODS
        }
    return {
        "slopes": slopes,
        "mae": {k: fmean(v["mae"][k] for v in rows.values()) for k in METHODS},
        "ordering": ranks,
        "tissues": rows,
    }


def _park(result):
    """Cross-assay order only. No conversion between bulk TPM and staining."""
    ratios = {
        system: geometric_mean(old / young for young, old in regions.values())
        for system, regions in _PARK.items()
    }
    rows = result["tissues"]
    return {
        "source": "Park et al. (2024), Supplementary Figure 1a, https://doi.org/10.1038/s12276-024-01354-4",
        "scope": (
            "Approximate p16 staining ratios. Compare rank only to the oldest GTEx band "
            "versus the youngest. The assays and donor ages differ. "
            "None of these staining contrasts was statistically significant."
        ),
        "older_over_younger": ratios,
        "ordering": {
            method: _ordering(
                ratios, {s: rows[s]["predictions"][method][-1] for s in ratios}
            )
            for method in METHODS
        },
    }


def validate():
    """Run the fixed GTEx comparison and its reverse-split sensitivity check."""
    panel = load_panel()
    features = _reference(panel)
    results = {}
    for gene in GENES:
        primary = _evaluate(panel, features, gene, "fit", "test")
        reverse = _evaluate(panel, features, gene, "test", "fit")
        primary["reverse_mae"] = reverse["mae"]
        # Supplemental diagnostic. Omit one tissue from scoring without refitting.
        rows = primary["tissues"]
        primary["omit_one_mae"] = {
            omitted: {
                k: fmean(r["mae"][k] for s, r in rows.items() if s != omitted)
                for k in METHODS
            }
            for omitted in rows
        }
        results[gene] = primary
    return {
        "source": panel["source"],
        "scope": (
            "Change in mean log2(1 + TPM) from ages 20–39. Equal tissue and age-band "
            "weights. RNA measurements cannot identify senescent cell counts or treatment effects."
        ),
        "bands": panel["bands"],
        "donors": panel["donors"],
        "excluded": panel["excluded"],
        "simulated_log2_changes": features,
        "genes": results,
        "independent_staining": _park(results["CDKN2A"]),
    }
