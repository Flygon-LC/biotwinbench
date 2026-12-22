"""Offline cross-sectional comparisons. See spec/aging_organs.md for provenance."""

from collections.abc import Mapping
from statistics import fmean

from ..grader import _is_finite_number
from . import aging_audit

# Bia & Zócalo (2021), Table 8, cfPWV_Real_SCOR 50th centile, combined group.
# CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
_PWV = [6.2, 6.7, 7.2, 7.5, 7.7, 7.8, 7.9, 8.1, 8.3, 8.6, 9.1, 10.0, 11.3]

# NCHS Series 11 No. 232, Tables 1 and 2, all races, means in g/dL.
# Public domain. Exclude 18–24 because the simulation starts at 20.
_HEMOGLOBIN = {
    "male": [15.3, 15.2, 15.1, 15.1, 14.8],
    "female": [13.3, 13.4, 13.6, 13.7, 13.7],
}


def _index(values, anchor):
    return [v / values[anchor] * 100 for v in values]


def _profile(source, ages, anchor, model, references):
    # All grids are equally spaced. Extend the line backwards before the anchor.
    slope = (model[-1] - 100) / (len(ages) - 1 - anchor)
    predictions = {
        "model": model,
        "constant": [100] * len(ages),
        "linear": [100 + slope * (i - anchor) for i in range(len(ages))],
    }
    strata = {}
    for label, reference in references.items():
        scores = {}
        for name, prediction in predictions.items():
            errors = [x - y for x, y in zip(prediction, reference, strict=True)]
            scored = errors[:anchor] + errors[anchor + 1 :]
            scores[name] = {
                "mae": fmean(map(abs, scored)),
                "bias": fmean(scored),
                "rmse": fmean(e * e for e in scored) ** 0.5,
                "signed_errors": errors,
            }
        strata[label] = {"reference": reference, "scores": scores}
    return {
        "source": source,
        "ages": ages,
        "anchor": ages[anchor],
        "n_scored": len(ages) - 1,
        "predictions": predictions,
        "strata": strata,
    }


def compare(run):
    """Score separate age profiles for an unperturbed adult trajectory."""
    if (
        not isinstance(run, Mapping)
        or run.get("scenario") != "baseline"
        or run.get("injury") is not None
    ):
        raise ValueError("Expected an uninjured baseline run")
    rows = run.get("trajectory")
    if (
        not isinstance(rows, (list, tuple))
        or len(rows) < 61
        or any(
            not isinstance(r, Mapping) or type(r.get("age")) is not int or r["age"] != a
            for a, r in enumerate(rows, 20)
        )
    ):
        raise ValueError("Expected consecutive annual ages from 20 through at least 80")

    def value(age, system, field):
        try:
            x = rows[age - 20]["organs"][system][field]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing {field} at age {age}") from exc
        if not _is_finite_number(x) or x <= 0:
            raise ValueError(f"Expected a positive finite {field} at age {age}")
        return x

    for age in range(20, 81, 10):
        value(age, "musculoskeletal", "grip_strength_kg")
        value(age, "renal", "egfr_ml_min")
    legacy = aging_audit._organ_profiles(run)
    profiles = {}
    for name in ("grip", "filtration"):
        data = legacy[name]
        profiles[name] = _profile(
            data["source"],
            legacy["ages"],
            1,
            data["model"],
            {sex: data[sex]["reference"] for sex in ("male", "female")},
        )

    ages = list(range(20, 81, 5))
    pwv = [value(a, "cardiovascular", "pwv_m_s") for a in ages]
    profiles["pulse_wave_velocity"] = _profile(
        "Bia & Zócalo (2021), Table 8, carotid–femoral median. https://doi.org/10.3390/jcdd8010003",
        ages,
        2,
        _index(pwv, 2),
        {"all": _index(_PWV, 2)},
    )
    profiles["pulse_wave_velocity"]["levels"] = {
        "units": "m/s",
        "model": pwv,
        "reference": {"all": list(_PWV)},
        "limit": "The aortic proxy has no instrument or path-length model.",
    }

    bands = [[lo, lo + 9] for lo in range(25, 66, 10)]
    hb = [
        fmean(value(a, "immune_hematopoietic", "hb_g_dl") for a in range(lo, hi + 1))
        for lo, hi in bands
    ]
    profiles["hemoglobin"] = _profile(
        "NCHS, NHANES II (1976–80), Tables 1–2, means. https://www.cdc.gov/nchs/data/series/sr_11/sr11_232.pdf#page=21",
        bands,
        0,
        _index(hb, 0),
        {sex: _index(v, 0) for sex, v in _HEMOGLOBIN.items()},
    )
    profiles["hemoglobin"]["levels"] = {
        "units": "g/dL",
        "model": hb,
        "reference": {k: list(v) for k, v in _HEMOGLOBIN.items()},
        "limit": "Model ages weighted uniformly in each inclusive band. Survey weights differ.",
    }
    return {
        "scope": (
            "Cross-sectional shape checks only. One simulated trajectory is compared "
            "separately with each source stratum. Filtration indexing by body surface "
            "area differs. No model calibration or individual prediction."
        ),
        "scoring": (
            "Each series equals 100 at its own anchor. Errors are prediction minus "
            "reference in index points. MAE, bias and RMSE omit the anchor and weight "
            "the remaining ages or bands equally. Constant stays at 100. Linear passes "
            "through 100 at the anchor and the final simulated index."
        ),
        "profiles": profiles,
    }
