"""Test what the adult simulation pilot's two molecular stocks can identify."""

from statistics import fmean, median

LIN = "https://pmc.ncbi.nlm.nih.gov/articles/PMC5421624/"
ROBINSON = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8492474/"


def _balance(loss, extension, proof, repair):
    """Molecular terms from aging_program.Program.advance, with constant rates."""
    errors = 3000
    background = 0
    return {
        "annual": {
            "loss": loss,
            "extension": extension,
            "errors": errors,
            "proof": proof,
            "repair": repair,
            "background": background,
        },
        "net": {
            "telomere_bp_per_year": round(1000 * (extension - loss), 9),
            "mutations_per_year": round(
                errors * (1 - proof) * (1 - repair) + background, 9
            ),
        },
    }


def _blood(control):
    """Lin et al., Figure 1B and corresponding Results, first follow-up only."""
    pbmc = -28
    subsets = {"T": (193, -25), "B": (143, -52), "monocyte": (153, -28)}
    rates = [rate for _, rate in subsets.values()]
    # The median minimizes absolute error over any one shared rate.
    best = median(rates)
    return {
        "source": LIN + "#F1",
        "design": "BLSA, approximately five years. Signed mean change in bp/year. Samples overlap and subset counts differ.",
        "pbmc": {"n": 201, "observed": pbmc, "simple_minus_observed": control - pbmc},
        "subsets": {
            name: {
                "n": n,
                "observed": rate,
                "simple_minus_observed": control - rate,
                "pbmc_minus_observed": pbmc - rate,
            }
            for name, (n, rate) in subsets.items()
        },
        "B_minus_T": {
            "observed": subsets["B"][1] - subsets["T"][1],
            "single_blood_rate": 0,
        },
        "equal_subset_weight": {
            "simple_mae": fmean(abs(control - r) for r in rates),
            "best_shared_rate": best,
            "minimum_shared_mae": fmean(abs(best - r) for r in rates),
            "minimum_shared_max_error": (max(rates) - min(rates)) / 2,
        },
        "telomerase_activity": {
            "source": LIN + "#T1",
            "target": "T-cell telomere length association with telomerase activity, model 2 adjusted for age and sex",
            "visit_samples": 320,
            "reported_beta": 0.16,
            "reported_sd": 0.04,
            "prediction": None,
            "reason": "The driver has no activity assay or within-cohort distribution. Effective extension in kb/year cannot predict this regression coefficient.",
        },
    }


def _crypts():
    """Robinson et al., Figure 1 and Results. Preserve published rate intervals."""
    reference_sbs, reference_indels = 49, 1
    # Group, donors, SBS rate and CI, indel rate and CI. Last group pooled.
    groups = (
        ("POLE L424V", 7, 331, [259, 403], 13, [10, 16]),
        ("POLD1 S478N", 4, 152, [128, 176], 44, [35, 53]),
        ("POLD1 D316N or L474P", 2, 58, [51, 65], 12, [9, 16]),
    )
    rows = {}
    errors = []
    for group, donors, sbs, sbs_ci, indels, indel_ci in groups:
        # Let each group match its own substitution rate exactly. Can the
        # same factor also account for its small insertions and deletions?
        factor = sbs / reference_sbs
        transfer = factor * reference_indels
        errors.append(abs(transfer - indels))
        rows[group] = {
            "donors": donors,
            "sbs_per_year": sbs,
            "sbs_ci95": sbs_ci,
            "indels_per_year": indels,
            "indels_ci95": indel_ci,
            "excess_sbs_per_year": sbs - reference_sbs,
            "excess_indels_per_year": indels - reference_indels,
            "sbs_fold": round(factor, 6),
            "indels_fold": round(indels / reference_indels, 6),
            "indels_from_sbs_fold": round(transfer, 6),
            "transfer_minus_observed": round(transfer - indels, 6),
        }
    return {
        "source": ROBINSON + "#Fig1",
        "design": "Annual rates fitted across ages in 109 histologically normal intestinal crypts from 13 carriers. The reference comes from a separate study.",
        "reference": {
            "sbs_per_year": reference_sbs,
            "sbs_ci95": [46, 52],
            "indels_per_year": reference_indels,
            "indels_ci95": None,
        },
        "groups": rows,
        "fixed_program": {
            "burden_contrast_at_identical_inputs": 0,
            "sbs_prediction": None,
            "indel_prediction": None,
            "reason": "No genotype input and only a total mutation stock.",
        },
        "equal_group_weight": {
            "reference_indel_mae": fmean(
                abs(row["excess_indels_per_year"]) for row in rows.values()
            ),
            "transferred_indel_mae": round(fmean(errors), 6),
        },
        "transfer_assumption": "Multiply both reference rates by each group's substitution ratio. This extra assumption tests a fixed mutation spectrum.",
    }


def validate():
    """Reproduce the balance counterexample and compare published group contrasts."""
    simple = _balance(0.04, 0.01, 0.9, 0.9)
    alternative = _balance(0.06, 0.03, 0.8, 0.95)
    return {
        "scope": "Adult simulation pilot 1. Retrospective group summaries and descriptive controls only. No enzyme estimates, clinical inference or leaderboard points.",
        "balances": {
            "simple": simple,
            "alternative": alternative,
            "same_net_to_9_decimals": simple["net"] == alternative["net"],
        },
        "blood": _blood(simple["net"]["telomere_bp_per_year"]),
        "crypts": _crypts(),
    }
