"""Offline, descriptive checks against human tissue staining. See spec/aging_evidence.md."""

from collections.abc import Mapping, Sequence
from math import isclose
from typing import Any, NamedTuple


class _Stain(NamedTuple):
    panel: str
    # Published fold differences relative to young donors. None means undetected.
    folds: tuple[float, float] | None = None
    # Only the middle-aged vs old bracket, never young vs old.
    p_lt: float | None = None


class _Site(NamedTuple):
    tissue: str
    organ: str | None
    middle: tuple[int, int] | None
    old: tuple[int, int] | None
    p16: _Stain
    p21: _Stain


# Idda et al. (2020), Tables 1 and 2 and Figures 1–9. The site-to-system
# associations are ours. Neither pancreatic region has its own modeled pool.
_SITES = (
    _Site(
        "Exocrine pancreas",
        None,
        (42, 50),
        (69, 76),
        _Stain("1A", (1.52, 2.41)),
        _Stain("1B", (1.45, 7.12), 0.01),
    ),
    _Site(
        "Endocrine pancreas",
        None,
        (42, 50),
        (69, 76),
        _Stain("1C", (2.03, 1.96)),
        _Stain("1D", (1.73, 0.96)),
    ),
    _Site(
        "Epidermis",
        "integumentary_sensory",
        (41, 46),
        (70, 90),
        _Stain("2A", (0.73, 21.41), 0.05),
        _Stain("2B", (3.41, 4.80)),
    ),
    _Site(
        "Dermis",
        "integumentary_sensory",
        (41, 46),
        (70, 90),
        _Stain("2C"),
        _Stain("2D", (2.47, 7.73), 0.01),
    ),
    _Site(
        "Renal cortex",
        "renal",
        (41, 50),
        (71, 79),
        _Stain("3A", (2.67, 7.21)),
        _Stain("3B", (3.89, 10.97), 0.05),
    ),
    _Site(
        "Liver",
        "metabolic_hepatic",
        (41, 54),
        (70, 84),
        _Stain("4A", (0.37, 2.16), 0.01),
        _Stain("4B", (0.19, 0.99)),
    ),
    _Site(
        "Colon",
        "gi_microbiome",
        (43, 59),
        (71, 77),
        _Stain("5A", (1.67, 1.73)),
        _Stain("5B", (1.40, 1.68)),
    ),
    _Site(
        "Spleen",
        "immune_hematopoietic",
        (41, 48),
        (70, 83),
        _Stain("6A", (0.50, 4.17), 0.05),
        _Stain("6B"),
    ),
    _Site(
        "Brain cortex",
        "neuro_brain",
        (40, 55),
        (66, 79),
        _Stain("7A", (2.81, 3.27)),
        _Stain("7B"),
    ),
    _Site(
        "Lung",
        "pulmonary",
        (51, 55),
        (74, 76),
        _Stain("8A", (1.43, 1.37)),
        _Stain("8B", (0.85, 0.98)),
    ),
    # Fig. 9 reports nondetection. Table 1 gives no muscle-specific age ranges.
    _Site("Skeletal muscle", "musculoskeletal", None, None, _Stain("9A"), _Stain("9B")),
    _Site("Cardiac muscle", "cardiovascular", None, None, _Stain("9C"), _Stain("9D")),
)


def _burden(row: Mapping[str, Any], organ: str) -> float:
    tissues = row.get("tissues")
    pools = tissues.get(organ) if isinstance(tissues, Mapping) else None
    if (
        not isinstance(pools, Mapping)
        or not {"persistent", "transient"} <= pools.keys()
    ):
        raise ValueError(f"Missing senescence fractions in {organ} at age {row['age']}")
    persistent, transient = pools["persistent"], pools["transient"]
    for value in (persistent, transient):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(
                f"Invalid senescence fraction in {organ} at age {row['age']}"
            )
    total = persistent + transient
    if total > 1:
        raise ValueError(
            f"Senescence fractions exceed one in {organ} at age {row['age']}"
        )
    return total


def _direction(rows, organ, middle, old):
    # Individual ages and weights are unknown. Require separation for *every*
    # possible pairing of annual model values inside the reported age bands.
    def values(band):
        return [_burden(rows[age], organ) for age in range(band[0], band[1] + 1)]

    earlier, later = values(middle), values(old)
    if min(later) > max(earlier) and not isclose(min(later), max(earlier)):
        return "higher"
    if max(later) < min(earlier) and not isclose(max(later), min(earlier)):
        return "lower"
    return "overlap_or_tie"


def compare(run: Mapping[str, Any]) -> dict[str, Any]:
    """Describe age-band directions in one baseline run, without fitting or scoring.

    Expects consecutive integer ages starting at 20. Short runs leave incomplete
    windows unassessed. Only mapped, annotated contrasts read model fractions.
    """
    trajectory = run.get("trajectory") if isinstance(run, Mapping) else None
    if not isinstance(trajectory, Sequence) or not trajectory:
        raise ValueError("Expected a nonempty annual trajectory starting at age 20")
    rows = {}
    for age, row in enumerate(trajectory, 20):
        if (
            not isinstance(row, Mapping)
            or type(row.get("age")) is not int
            or row["age"] != age
        ):
            raise ValueError(f"Expected an annual record at age {age}")
        rows[age] = row

    perturbed = (
        run.get("scenario", "baseline") != "baseline" or run.get("injury") is not None
    )
    comparisons = []
    for site in _SITES:
        for name, stain in (("p16", site.p16), ("p21", site.p21)):
            observed = modeled = None
            status = "not_compared"
            if stain.folds is None:
                reason = "undetected"
            elif stain.p_lt is None:
                reason = "no_pairwise_annotation"
            else:
                observed = "higher" if stain.folds[1] > stain.folds[0] else "lower"
                if site.organ is None:
                    reason = "unmapped_tissue"
                elif perturbed:
                    reason = "perturbed_run"
                elif not site.middle or not site.old or site.old[1] not in rows:
                    reason = "incomplete_model_window"
                else:
                    reason = None
                    modeled = _direction(rows, site.organ, site.middle, site.old)
                    if modeled == "overlap_or_tie":
                        status = "unresolved"
                    else:
                        status = (
                            "same_direction"
                            if modeled == observed
                            else "opposite_direction"
                        )
            comparisons.append(
                {
                    "panel": stain.panel,
                    "tissue": site.tissue,
                    "marker": name,
                    "organ_id": site.organ,
                    "middle_ages": list(site.middle) if site.middle else None,
                    "old_ages": list(site.old) if site.old else None,
                    "middle_fold_vs_young": stain.folds[0] if stain.folds else None,
                    "old_fold_vs_young": stain.folds[1] if stain.folds else None,
                    "old_vs_middle_p_less_than": stain.p_lt,
                    "observed_direction": observed,
                    "model_direction": modeled,
                    "status": status,
                    "reason": reason,
                }
            )

    return {
        "scope": "Qualitative plausibility only. No calibration, optimization or validation.",
        "source": {
            "citation": "Idda et al. (2020), Tables 1–2 and Figures 1–9",
            "url": "https://doi.org/10.18632/aging.102903",
            "measurement": "Cross-sectional percentage of cells staining positive per marker.",
            "cores_per_tissue_per_age_group": 5,
            "contrast": "Old versus middle-aged donors within each tissue.",
        },
        "model": "Direction of persistent + transient site fractions across the two age bands.",
        "limitations": [
            "Neither stain identifies a latent state, its duration or secretory activity.",
            "Tissue samples and model systems differ in cell composition and denominators.",
            "Small cross-sectional samples cannot establish longitudinal change.",
            "Missing annotations and nondetection do not establish equality.",
            "The two skin results reuse one model trajectory.",
            "All eligible markers rise. A generic increasing curve could show the same pattern.",
        ],
        "additional_context": [
            {
                "citation": "Zhang et al. (2022), Figure 7b–c",
                "url": "https://doi.org/10.1038/s43587-022-00250-8",
                "finding": "A separate human skeletal muscle study detected more p16-positive "
                "nuclei in older adults despite nondetection in Idda Figure 9A.",
            },
            {
                "citation": "Park et al. (2024), Figures 1 and 3 and Supplementary Figure 1",
                "url": "https://doi.org/10.1038/s12276-024-01354-4",
                "finding": "Overall tissue p16 staining showed no significant age difference. "
                "In colon, CDKN2A transcript differences varied by cell type.",
            },
        ],
        "comparisons": comparisons,
    }
