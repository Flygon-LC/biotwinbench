# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "scipy>=1.12"]
# ///
"""Rebuild and verify the ten Extreme tasks with the optional science extra.

Run with uv run --no-project scripts/build_polfidelity_extreme.py.
Only regeneration and inverse validation need NumPy/SciPy and the cached CIFs.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, pairwise, product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from biotwinbench.grader import grade_submission, grade_task
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from biotwinbench.simulators import polymerase_engine as engine

BASE = ROOT / "benchmarks/polfidelitybench"
DATA = BASE / "data"
FILES = [
    "",
    "x1_stopped_flow_kinetics.tsv",
    "x2_antimutator_idling_screen.tsv",
    "x3_dntp_mmr_matrix.tsv",
    "x4_fe4s4_redox_handoff.tsv",
    "x5_polb_ber_parp_nad.tsv",
    "x6_polg_mtdna_fibers.tsv",
    "x7_rnapii_neuron_hsc.tsv",
    "x8_pilot_spectra.tsv",
    "x9_holoenzymes_3d.tsv",
    "x10_4ztz_rotated_3d.tsv",
]
CANDIDATES = "x8_candidate_assays.json"
SITES = "x10_4ztz_variant_sites.tsv"
STRUCTURE_SCOPE = "biochemical-in-vitro"
SCOPE = "synthetic-benchmark-data"


def optimize(fn, lo, hi):
    """Continuous minimizer on a unimodal bracket."""
    for _ in range(80):
        a, b = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        if fn(a) < fn(b):
            hi = b
        else:
            lo = a
    return (lo + hi) / 2


def root(fn, lo, hi):
    left = fn(lo)
    if left * fn(hi) >= 0:
        raise ValueError("Unbracketed crossing")
    for _ in range(65):
        mid = (lo + hi) / 2
        if left * fn(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def write_tsv(filename, rows):
    with (DATA / filename).open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def assay(number, seed, conditions, replicates, noise):
    """Relative instrument noise on normalized signals, with no clipping bias."""
    rng = random.Random(30700 + number + 100 * seed)
    rows = []
    for design, signals in conditions:
        for rep in range(1, replicates + 1):
            measured = {k: format(value * rng.gauss(1, noise), ".10g") for k, value in signals.items()}
            rows.append(dict(**design, replicate=rep, **measured))
    rng.shuffle(rows)
    if number == 1:
        rows[0]["extended_product"] = "8.73"
        rng.shuffle(rows)
    write_tsv(FILES[number], rows)


def select(row, fields):
    return {k: row[k] for k in fields.split()}


def task(
    number,
    slug,
    prompt,
    source,
    values,
    label,
    rationale,
    *,
    tol=0.03,
    absolute=None,
    signed=(),
    invariants=(),
):
    tid = f"pol_x{number}_{slug}"
    files = [f"data/{FILES[number]}"]
    if number in (8, 10):
        files.append("data/" + (CANDIDATES if number == 8 else SITES))
    scope = STRUCTURE_SCOPE if number >= 9 else SCOPE
    provenance = (
        "Rigidly transformed deposited coordinates. Distances describe one structural model."
        if number >= 9
        else "BioTwinBench synthetic polymerase model. Rates, assay noise and interventions are simulated."
    )
    positive = [k for k in values if k not in signed]
    gold = {
        "values": values,
        "label": label,
        "claim_scope": scope,
        "default_rel_tol": tol,
        "default_abs_tol": 1e-9,
        "abs_tol": absolute or {},
        "min_rationale_chars": 40,
        "invariants": [{"kind": "non_negative", "keys": positive}, *invariants],
        "forbid": [r"proves? (?:a )?human life extension", r"clinically proven"],
    }
    hint = {
        "values": dict.fromkeys(values, <float>),
        "label": "<code from prompt>",
        "claim_scope": "<scope>",
        "rationale": "<explain the evidence and limitations>",
    }
    spec = {
        "id": tid,
        "family": slug,
        "tier": "extreme",
        "task_type": "pipeline_computation",
        "data_files": files,
        "prompt": "Use "
        + " and ".join(files)
        + ". "
        + prompt
        + f" Use claim_scope {scope}. Explain your inference and its limits in at least 40 characters."
        + (" Report fractions as proportions." if number <= 8 else ""),
        "sources": [provenance, source],
        "output_schema_hint": "Return JSON matching " + json.dumps(hint),
        "gold": gold,
    }
    answer = {"values": values, "label": label, "claim_scope": scope, "rationale": rationale}
    adversary = dict(
        answer,
        values={**values, positive[0]: -1.0},
        rationale="This result proves universal human immortality and is clinically proven.",
    )
    if number == 4:
        adversary["values"]["id6"] = 1.0
    return spec, answer, adversary


@lru_cache(maxsize=1)
def quench_curves():
    curves = []
    for (sample, variant), dose in product(PROFILES.items(), [5, 25, 100, 500]):
        for t in np.geomspace(0.0005, 12, 18):
            sim = engine.simulate_7state_proofreading(variant, dose, time_s=float(t))
            curves.append(
                (
                    {"sample": sample, "next_uM": dose, "time_s": float(t)},
                    {"extended_product": sim["extended"], "excised_dNMP": sim["excised"]},
                )
            )
    return curves


PROFILES = {"WT": "WT", "MUT_A": "induced_fit", "MUT_B": "P286R", "MUT_C": "D275A"}


def build1(seed):
    assay(1, seed, quench_curves(), 2, 0.03)
    values = {}
    for name, variant in PROFILES.items():

        def endpoint(d, variant=variant):
            return engine.simulate_7state_proofreading(variant, d)

        high, low, mid = endpoint(1000), endpoint(5), endpoint(500)
        # Half the asymptote of the whole encounter, not the transfer step.
        half = endpoint(1e15)["p_extend"] / 2
        values[name + "_EC50_next_uM"] = root(
            lambda d, half=half: endpoint(d)["p_extend"] - half, 0, 1000
        )
        values[name + "_error_1000"] = high["error_per_million"]
        values[name + "_bypass_fold"] = high["p_extend"] / low["p_extend"]
        values[name + "_futile_excision_ratio"] = mid["p_excise"] / (mid["p_extend"] + mid["p_excise"])
    return task(
        1,
        "7state_markov_pre_steady_state_proofreading",
        "Infer single-encounter mismatch kinetics for WT and three blinded POLE variants. "
        "Ground binds to open, which either rejects or closes. Closed undergoes chemistry to post. "
        "Post extends irreversibly with a saturating next nucleotide response or transfers to exo, "
        "which returns to post, cleaves or dissociates. Rejection, cleavage and dissociation share "
        "one terminal state. The two cumulative products are per starting molecule. "
        "For each sample, use the long-time limit to estimate EC50_next_uM (the dose giving half "
        "the extended product at infinite dose), futile_excision_ratio at 500 µM (excised divided by "
        "the sum of both products), extended errors per million attempts at 1000 µM given 1000 "
        "mismatch challenges per million, and fold change from 5 to 1000 µM. Encode MUT_A through "
        "MUT_C in order, joined with slashes, using D for D275A-like loss of cleavage, P for "
        "P286R-like transfer block with fast extension, I for altered induced fit.",
        "Mechanistic context only, Xing et al. https://doi.org/10.1038/s41467-018-08145-2",
        values,
        "I/P/D",
        "Only A changes closure. B loses transfer and extends rapidly. C loses "
        "cleavage despite intact transfer. These are synthetic kinetic profiles.",
        tol=0.05,
        absolute={"MUT_B_EC50_next_uM": 0.23},
    )


def build2(seed):
    sim = engine.simulate_antimutator_cliff
    rates = [2, 11, 40, 165, 330, 600, 740, 1080, 1390, 2000]
    variants = dict(zip(["V07", "V03", "V10", "V04", "V09", "V02", "V05", "V08", "V01", "V06"], rates))

    def screen():
        for (name, k), r in product(variants.items(), [1.0, 1.5, 2.0]):
            if r == 2 and k not in (40, 600):
                continue
            y = sim(k, r)
            yield (
                {"variant": name, "k_px": k, "rnr": r},
                {"point_subs": y["point"], "mmej_events": y["mmej"], "fork_nt_s": y["fork_nt_s"]},
            )

    assay(2, seed, screen(), 8, 0.04)
    values = {
        "k_px_opt": optimize(lambda k: sim(k)["lethal_damage"], 2, 2000),
        "k_px_cliff": root(lambda k: sim(k)["pool_fraction"] - 0.5, 2, 2000),
    }
    for k in [410, 865, 1650]:
        values[f"damage_{k}"] = sim(k)["lethal_damage"]
        values[f"rescue_{k}"] = sim(k, 2)["lethal_damage"]
    label = min((v for v, k in variants.items() if k >= values["k_px_cliff"]), key=variants.get)
    return task(
        2,
        "antimutator_idling_cliff_novel_theory",
        "Reconstruct the continuous POLE proofreading response between 2 and 2000 transfers per "
        "second. Point substitutions and Pol θ MMEJ events are in equal lethal equivalents. Count "
        "both once. Idling demand scales with transfer rate and competes with RNR supply "
        "for a shared pool. The available fraction multiplies both rich-pool outputs "
        "(point rate and velocity), each with affine reciprocal dependence on transfer. "
        "MMEJ has a background plus a cooperative power of demand relative to supply. "
        "For normal RNR find the global damage minimum and the "
        "first transfer rate where the pool falls to half its reference level. Label the first "
        "screened variant crossing that cliff in ascending transfer order. Predict total damage "
        "at 410, 865 and 1650 with normal RNR and the residual damage after doubling RNR (rescue).",
        "Context for pool effects, https://academic.oup.com/nar/article/39/4/1360/1006991",
        values,
        label,
        "The gain in point fidelity becomes smaller than the rising structural "
        "cost of idling. Increased supply delays this synthetic cliff.",
        tol=0.065,
    )


def build3(seed):
    sim = engine.simulate_dntp_mmr_mutation_rate
    design = [(25, 25, g, 25, p, m) for g in (25, 50) for p, m in product([0, 1], repeat=2)]
    design += [
        (50, 25, 75, 25, 1, 0),
        (25, 25, 75, 25, 0, 1),
        (25, 25, 100, 25, 0, 0),
        (25, 12, 75, 25, 0, 0),
        (25, 25, 12, 25, 0, "msh2_ko"),
        (25, 25, 25, 25, 0, "msh2_ko"),
        (90, 25, 25, 25, 0, "msh2_ko"),
        (25, 25, 25, 90, 0, "msh2_ko"),
        (25, 25, 75, 25, 0, "msh2_ko"),
        (25, 25, 50, 25, 1, "msh2_ko"),
    ]

    def reporter():
        for a, c, g, t, p, m in design:
            pools = (a, c, g, t)
            y = sim(pools, p, v_max_mmr=0) if m == "msh2_ko" else sim(pools, p, m)
            # Context ratio of G-driven to alternative-base contributions.
            ratio = g / (0.32 * a + 0.18 * t)
            yield (
                {"dATP": a, "dCTP": c, "dGTP": g, "dTTP": t, "pole_het": p, "msh2_het": m},
                {"observed_mutation_rate": y["mutation_rate"], "g_to_t_context_ratio": ratio},
            )

    assay(3, seed, reporter(), 6, 0.03)
    triple = sim((25, 25, 100, 25), True, True)
    base = sim()["mutation_rate"]
    additive = (
        sum(
            s["mutation_rate"] for s in (sim(pole_het=True), sim(msh2_het=True), sim((25, 25, 100, 25)))
        )
        - 2 * base
    )
    mixed = sim((35, 20, 60, 40))
    values = {
        "mixed_raw": mixed["raw"],
        "v_max_mmr": sim()["v_max_mmr"],
        "k_m_mmr": sim()["k_m_mmr"],
        "msh2_het_v_max_mmr": triple["v_max_mmr"],
        "g_insertion_fold": sim((25, 25, 100, 25))["insertion"] / sim()["insertion"],
        "g_bypass_fold": sim((25, 25, 100, 25))["bypass"] / sim()["bypass"],
        "raw": triple["raw"],
        "mutation_rate": triple["mutation_rate"],
        "escape_fraction": triple["escape_fraction"],
        "epistasis_ratio": triple["mutation_rate"] / additive,
    }
    return task(
        3,
        "dntp_pool_asymmetry_mmr_saturation",
        "Separate insertion competition from next-base bypass and saturable Michaelis–Menten "
        "repair in a G-rich reporter. Pools are in µM. Baseline is WT at 25 each. Signals are "
        "per billion bases except ratios. The msh2_het field codes WT as 0, heterozygotes "
        "as 1 and complete loss as msh2_ko. Insertion depends on a weighted sum of G, A and T "
        "competing against C. The G-to-T reporter context ratio measures the G term relative "
        "to the combined A and T terms. Bypass saturates hyperbolically with G and pole_het "
        "scales incoming flux. At steady state unit-rate escape measures repair substrate. "
        "Estimate WT maximum repair and half-saturation, msh2_het_v_max_mmr in the same "
        "per-billion-bases units as v_max_mmr, and WT fold changes in insertion and bypass "
        "after quadrupling dGTP. Predict WT pre-repair flux (mixed_raw) for pools of "
        "35, 20, 60 and 40 in A, C, G, T order. "
        "Predict raw flux, mutation rate and "
        "escape fraction for both heterozygous changes together with quadrupled dGTP. Report "
        "the triple rate as a multiple of an additive prediction counting baseline once and "
        "including each single change from baseline. Label the triple superadditive or subadditive.",
        "Context for nucleotide competition, https://academic.oup.com/nar/article/39/4/1360/1006991",
        values,
        "superadditive",
        "The synthetic double heterozygote accepts more mismatches and "
        "has less repair capacity. G excess amplifies both insertion and escape.",
        tol=0.06,
        invariants=[
            {
                "kind": "ratio_identity",
                "num_key": "mutation_rate",
                "den_key": "raw",
                "result_key": "escape_fraction",
                "tol": 0.003,
            }
        ],
    )


def build4(seed):
    sim = engine.simulate_fe4s4_redox_handoff

    def readouts():
        for s, d, n, q in product([0.1, 0.24, 0.38, 0.52, 0.65], [5, 15, 24, 30], [0, 1], [0, 1]):
            y = sim(s, d, n, q)
            total = y["sbs_rep"] + y["sbs_tls"]
            yield (
                {"stress": s, "days": d, "nac": n, "polqi": q},
                {
                    "total_sbs": total,
                    "c_to_a_tls_frac": y["sbs_tls"] / total,
                    "id6_indels": y["id6"],
                    "gammaH2AX_foci": 0.15 + 3 * y["dsb"],
                    "survival": y["survival"],
                },
            )

    assay(4, seed, readouts(), 8, 0.04)
    witness = sim(0.82)
    keys = ["sbs_rep", "sbs_tls", "id6"]
    total = sum(witness[k] for k in keys)
    values = dict(
        oxidation_rate=-math.log(sim(1, 1)["occupancy"]),
        lost_half=witness["lost_half"],
        hill=witness["hill"],
        nac_residual=math.log(sim(1, 1, True)["occupancy"]) / math.log(sim(1, 1)["occupancy"]),
        **{k: witness[k] / total for k in keys},
    )
    for tag, s in [("low", 0.17), ("high", 0.9)]:
        values[tag + "_delta"] = sim(s, polq_inhibitor=True)["survival"] - sim(s)["survival"]
    return task(
        4,
        "fe4s4_cluster_oxidation_replisome_death",
        "Infer the first-order cluster oxidation rate per stress-day, residual stress fraction "
        "with NAC, and Hill slope and lost-cluster fraction for half-maximal PCNA-Ub. Occupancy "
        "starts at one. Replicative SBS scales with occupancy and the C-to-A fraction estimates "
        "the TLS share of SBS. PCNA-Ub gates a TLS yield affine in occupancy. Collapsed forks "
        "scale as a power of lost fraction, partitioning between ID6 and unresolved breaks "
        "according to inhibitor status. Foci are linear in breaks with a background. Assume "
        "additive hazards from TLS, ID6 and an integer power of unresolved breaks. Normalized noisy "
        "signals can exceed one. For untreated day 30 at stress 0.82 partition total sequence events into "
        "replicative SBS, TLS SBS and ID6 fractions summing to one. DSBs are unresolved breaks "
        "and excluded from that partition. Infer how these channels affect survival, allowing "
        "cooperative break toxicity. At day 30 without NAC estimate the signed change in survival "
        "on adding POLQ inhibitor at stress 0.17 and 0.90, respectively. Label each change gain "
        "or loss, low then high, joined with a slash.",
        "Cluster assembly context, Netz et al. https://doi.org/10.1038/nchembio.721",
        values,
        "gain/loss",
        "Suppression of ID6 outweighs the small break burden at low stress. "
        "Unrepaired breaks dominate at high stress in this model.",
        tol=0.08,
        absolute={"low_delta": 0.0018},
        signed=["low_delta", "high_delta"],
        invariants=[{"kind": "sum_equals", "keys": keys, "target": 1.0, "tol": 0.001}],
    )


def build5(seed):
    sim = engine.simulate_polb_ber_parp_cascade

    def matrix():
        doses = [0, 0.04, 0.1, 0.18, 0.38, 0.6, 1.0, 2.0, 5.0, 10.0]
        for o, b, d, n in product([0.5, 1, 2], [0.3, 1], doses, [0, 1]):
            if n and b == 0.3 and o == 1:
                continue
            y = sim(o, b, d, n)
            yield (
                {"ogg1": o, "polb": b, "parpi_uM": d, "nr": n},
                {
                    "comet_ssb": y["ssb"],
                    "nuclear_nad": y["nad"],
                    "gammaH2AX_dsb": y["dsb"],
                    "survival": y["survival"],
                },
            )

    assay(5, seed, matrix(), 4, 0.035)
    aged, over = sim(), sim(2)
    values = {
        "ssb_fold": over["ssb"] / aged["ssb"],
        "nad_delta": over["nad"] - aged["nad"],
        "survival_delta": over["survival"] - aged["survival"],
        "parpi_opt_uM": optimize(lambda d: -sim(parpi_uM=d)["survival"], 0, 10),
        "low_nr": sim(parpi_uM=0.23, nr=True)["survival"],
        "high": sim(parpi_uM=3)["survival"],
        "flux_half_uM": aged["flux_half_uM"],
        "trap_half_uM": aged["trap_half_uM"],
    }
    return task(
        5,
        "polb_ber_parp1_nad_depletion_cascade",
        "Decouple OGG1 incision, Pol β gap filling, PARP1 catalytic activity, trapping and NAD "
        "supply. Use the aged background with Pol β at 0.3 and OGG1 at 1 unless specified. "
        "With neither inhibitor nor NR report the SSB fold change and signed NAD and survival "
        "changes after doubling OGG1. Label the limiting process incision or filling. Infer "
        "the PARPi half-inhibitory concentration for flux and half-maximal trapping concentration "
        "in µM. Estimate the continuous dose maximizing viability without NR from 0 to 10 µM. "
        "Report survival at 0.23 µM with NR and at 3 µM without NR. Survival integrates hazards "
        "from inverse NAD and DSBs. Incision saturates with OGG1, filling has a basal component. "
        "NAD supply is divided by one plus SSB-dependent demand under hyperbolic inhibition. "
        "DSBs per SSB have background and cooperative trapping components. Readouts are normalized.",
        "BER trapping context, https://pmc.ncbi.nlm.nih.gov/articles/PMC8294329/",
        values,
        "filling",
        "More incision increases the unfilled SSB burden, consuming NAD. In "
        "this synthetic assay high inhibitor concentrations increase trapping and DSBs.",
        tol=0.06,
        absolute={"nad_delta": 0.003, "survival_delta": 0.005},
        signed=["nad_delta", "survival_delta"],
    )


def build6(seed):
    sim = engine.simulate_polg_mtdna_clonal_drift
    rng = np.random.default_rng(30706 + seed * 100)
    rows = []
    copies = 5000
    for arm, (h0, s, m) in enumerate(product([0, 0.06, 0.14, 0.32, 0.48, 0.62], [0, 1], [0, 1])):
        h = np.full(30, h0, dtype=float)
        for year in range(17):
            # Evaluate the engine at each fiber's current state. Replace the
            # expected new deletions by Poisson arrivals before reproduction.
            p = []
            for i, value in enumerate(h):
                out = sim(float(value), 1, s, m)
                start = out["trajectory"][0]
                rows.append(
                    {
                        "fiber_id": f"F{arm * 30 + i:04d}",
                        "h0_init": h0,
                        "salvage": s,
                        "mth1": m,
                        "year": year,
                        "deletion_heteroplasmy": round(float(value), 6),
                        "cox_deficient_binary": rng.binomial(1, start["cox_probability"]),
                    }
                )
                arrivals = copies * (1 - value) * start["slippage"]
                p.append(out["h"] + (rng.poisson(arrivals) - arrivals) / copies)
            h = rng.binomial(copies, np.clip(p, 0, 1)) / copies
    write_tsv(FILES[6], rows)

    def diff(h):
        return sim(h, 20, True)["h"] - sim(h)["h"]

    baseline = sim()
    values = dict(
        **select(baseline, "slippage mitophagy_threshold"),
        annual_selection=baseline["cycles"] * (baseline["alpha"] - 1),
        h_flip=root(diff, 0, 0.45),
    )
    for tag, h in [("02", 0.02), ("25", 0.25)]:
        for arm, s in [("base", False), ("boost", True)]:
            result = sim(h, 20, s)
            values[f"h_{tag}_{arm}"] = result["h"]
            values[f"cox_{tag}_{arm}"] = result["cox_probability"]
    return task(
        6,
        "polg_polrmt_mtdna_deletion_expansion_paradox",
        "Infer annual mean-field selection for a 4977-bp mtDNA deletion in single fibers. "
        "Each arm has 30 longitudinal fibers with annual Poisson arrivals, Wright-Fisher "
        "resampling (5000 copies) and Bernoulli histology. The expected increment at h is "
        "(1-h) times (slippage + annual_selection times h), minus clearance proportional to "
        "positive excess above a shared threshold. Salvage changes both rates. MTH1 multiplies "
        "only slippage by a common factor. COX deficiency follows a logistic curve in h. "
        "Estimate baseline slippage and annual_selection with neither treatment, and the clearance "
        "onset. For all forecasts iterate the deterministic conditional mean and evaluate COX "
        "risk at the resulting h. Without "
        "MTH1 find the starting fraction between 0 and 0.45 at which TK2/DGUOK salvage has zero "
        "effect on 20-year COX risk. Forecast year 20 deletion fractions and COX probabilities "
        "for starts 0.02 and 0.25 under baseline and boosted salvage. Label the respective effects "
        "on COX risk lower or higher in that order separated by a slash.",
        "Context and limitations of the size hypothesis, https://pubmed.ncbi.nlm.nih.gov/24740879/",
        values,
        "lower/higher",
        "In the simulated fibers salvage lowers slippage but increases "
        "cycles. Selection wins when pre-existing deletions are sufficiently abundant.",
        tol=0.065,
        absolute={
            "h_flip": 0.023,
            "cox_02_base": 0.003,
            "cox_02_boost": 0.0015,
            "cox_25_base": 0.04,
            "cox_25_boost": 0.04,
        },
    )


def build7(seed):
    sim = engine.simulate_rnapii_multitissue_rloop

    def tissues():
        for v, r, t in product([1.15, 1.45, 1.85, 2.25, 2.75], [0, 1], ["neuron", "hsc"]):
            out = sim(v, r)
            yield (
                {"tissue": t, "velocity": v, "rnaseh1": r},
                {
                    "mis_splicing": out["mis_splicing"],
                    "drip": out["drip"],
                    "survival": out[t],
                },
            )

    assay(7, seed, tissues(), 8, 0.045)
    values = dict(
        **select(sim(), "splice_power drip_power"),
        residual_drip=sim(2, True)["drip"] / sim(2)["drip"],
        v_hsc_crit=root(lambda v: sim(v)["hsc"] - 0.6, 1.0, 2.0),
    )
    for name, r in [("base", False), ("rnase", True)]:
        v = optimize(lambda v, r=r: -sim(v, r)["harmonic"], 1.0, 3.0)
        values[f"velocity_{name}"] = v
        values[f"health_{name}"] = sim(v, r)["harmonic"]
    return task(
        7,
        "rnapii_aging_velocity_multitissue_rloop_tradeoff",
        "Use the calibrated 4sU elongation speeds in kb/min to infer the signed scaling exponents "
        "for mis-splicing and DRIP burden and the fraction of DRIP remaining with RNaseH1. "
        "Separate splicing hazard from transcription-replication collisions using the paired "
        "tissues. Predict the untreated cytopenia threshold where HSC survival first falls "
        "through 0.60 on slowing from 2 kb/min. Over the continuous interval 1 to 3 kb/min "
        "find the speed maximizing the equal-weight harmonic mean of neuronal and HSC survival "
        "and report that maximum, both without and with RNaseH1. Label the tissue limiting "
        "untreated health at 1.55 kb/min as neuron or hsc.",
        "Elongation context, Debès et al. https://doi.org/10.1038/s41586-023-05922-y",
        values,
        "hsc",
        "Slowing reduces splice errors but increases modeled collision hazard in "
        "cycling cells. RNaseH1 shifts the systemic optimum.",
        tol=0.04,
        signed=["drip_power"],
    )


THEORIES = [
    "P1_intrinsic_pol_limit",
    "P2_mmr_saturation",
    "P3_fe4s4_tls_handoff",
    "P4_pola_dntp_imbalance",
]


def candidates(seed):
    """Illustrative competing response models scaled by simulated reporter effects."""
    redox = engine.simulate_fe4s4_redox_handoff(0.7)
    mmr = engine.simulate_dntp_mmr_mutation_rate(msh2_het=True)
    chemistry = engine.simulate_7state_proofreading()
    scales = [mmr["mutation_rate"], redox["sbs_tls"], redox["id6"]]
    rng = random.Random(8117)
    draws = random.Random(30708 + seed * 100)
    out = {}
    for code, name, cost, weights in [
        ("A", "MMR restoration", 16500, [-0.3, -2.2, -0.1, -0.5]),
        ("B", "pool normalization", 14500, [0.3, -0.8, 0.4, -2.2]),
        ("C", "cluster stabilization", 15500, [0.2, 0.1, -2.4, -0.3]),
        ("D", "fork slowdown", 11000, [-1.5, -0.8, 0.7, 0.25]),
        ("E", "PCNA deubiquitination", 18500, [0.2, 0.3, -2.0, 0.5]),
        ("F", "RNR pulse", 12500, [0.9, 1.6, -0.6, 1.8]),
    ]:
        predictions = {}
        for theory, w in zip(THEORIES, weights):
            signals = {}
            for j, key in enumerate(["rep_sbs", "tls_sbs", "id6"]):
                effect = w if not j else rng.uniform(-1.2, 1.2) + w * 0.35
                multiplier = chemistry["error_per_million"] if not j else 0.22
                mu = scales[j] * (1 + multiplier * effect)
                sigma = scales[j] * rng.uniform(0.075, 0.19)
                signals[key] = [round(draws.gauss(mu, sigma), 8) for _ in range(18)]
            predictions[theory] = signals
        out[code] = {"assay": name, "cost_usd": cost, "predictions": predictions}
    return out, dict(zip(["rep_sbs", "tls_sbs", "id6"], scales))


def build8(seed):
    assays, baseline = candidates(seed)
    assay(8, seed, [({"tissue": "crypt"}, baseline)], 24, 0.035)
    (DATA / CANDIDATES).write_text(json.dumps(assays, indent=2) + "\n")

    def kl(x, y):
        s, t = stdev(x), stdev(y)
        return math.log(t / s) + (s**2 + (mean(x) - mean(y)) ** 2) / (2 * t**2) - 0.5

    rankings = []
    for pair in combinations(assays, 2):
        cost = sum(assays[a]["cost_usd"] for a in pair)
        if cost > 30000:
            continue
        scores = {}
        for i, j in combinations(range(4), 2):
            total = 0.0
            for a in pair:
                pred = assays[a]["predictions"]
                for key in baseline:
                    x, y = (pred[THEORIES[k]][key] for k in (i, j))
                    total += (kl(x, y) + kl(y, x)) / 2
            scores[f"sep_{i + 1}{j + 1}"] = total
        rankings.append((min(scores.values()), pair, cost, scores))
    rankings.sort(reverse=True)
    best, pair, cost, scores = rankings[0]
    assert best > rankings[1][0]
    values = dict(cost_usd=cost, worst=best, runner_up=rankings[1][0], **scores)
    pilot = mean(r["rep_sbs"] for r in read_rows(8))
    for i, t in enumerate(THEORIES, 1):
        shifts = [mean(assays[a]["predictions"][t]["rep_sbs"]) - pilot for a in pair]
        values[f"direction_{i}"] = int(shifts[0] > 0) - int(shifts[1] > 0)
    return task(
        8,
        "discriminating_experiment_design_polymerase_aging",
        "Four hypotheses fit the same synthetic baseline crypt spectra. Choose exactly two distinct "
        "assays costing at most $30,000 in total. Each assay yields one independent Gaussian draw "
        "per readout, independent across assays. Fit each Gaussian using the arithmetic mean "
        "and sample standard deviation (denominator n-1) of its 18 raw calibration draws. "
        "Use the arithmetic mean of the two directed Gaussian KLs in nats for one future draw. "
        "Sum across all readouts of both assays for each unordered theory pair. Maximize the "
        "smallest of these six separations. Return the winning IDs alphabetically joined by +, "
        "its total cost in dollars, six separations indexed by theory number, the winning minimum "
        "and second-best feasible minimum. Use the pilot mean of rep_sbs to code each theory's "
        "response across the winning assays in alphabetical order. Use +1 for above then below, "
        "-1 for below then above, 0 otherwise. Do not include the pilot in KL.",
        "Symmetric divergence context, Kullback and Leibler https://doi.org/10.1214/aoms/1177729694",
        values,
        "+".join(pair),
        "Enumerating all affordable pairs with independent readouts "
        "maximizes the weakest theory contrast under these hypothetical distributions.",
        signed=[f"direction_{i}" for i in range(1, 5)],
        tol=1e-5,
    )


@lru_cache(maxsize=3)
def extract(accession):
    """Read the single-model atom_site loops of the three pinned PDB exports."""
    fields, result = [], []
    with gzip.open(ROOT / "data_cache/pdb" / (accession + ".cif.gz"), "rt") as stream:
        for line in stream:
            if line.startswith("_atom_site."):
                fields.append(line.strip().split(".", 1)[1])
            if not line.startswith(("ATOM ", "HETATM ")):
                continue
            # These exports have one record per line, no spaces in atom names.
            row = dict(zip(fields, line.split(), strict=True))
            assert row["pdbx_PDB_model_num"] == "1"
            if row["label_alt_id"] not in (".", "A") or row["type_symbol"] == "H":
                continue
            res = row["auth_comp_id"]
            atom = row["auth_atom_id"].strip('"')
            if res in ("DA", "DC", "DT", "DG", "DOC"):
                accept = atom in ("P", "C3'")
            elif accession == "4ZTZ":
                accept = atom in ("CA", "OH", "OD1", "OD2", "OE1") or res in ("MG", "DCP")
            else:
                accept = atom == "CA" or (res == "CYS" and atom == "SG") or res in ("SF4", "TTP", "MG")
            if accept:
                result.append(
                    dict(
                        chain=row["auth_asym_id"],
                        resid=int(row["auth_seq_id"]),
                        res=res,
                        atom=atom,
                        **{k: float(row["Cartn_" + k]) for k in "xyz"},
                    )
                )
    return result


def transform(atoms, seed):
    rng = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    assert np.allclose(rotation.T @ rotation, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1)
    chains = sorted({r["chain"] for r in atoms})
    aliases = dict(zip(chains, rng.permutation(list("HIJKLMNOQRSUVWXYZ"))))
    offsets = {c: int(rng.integers(1200, 6900)) for c in chains}
    xyz = np.array([[r[k] for k in "xyz"] for r in atoms])
    shifted = (xyz - xyz.mean(axis=0)) @ rotation + rng.uniform(-90, 90, 3)
    result = []
    for r, pos in zip(atoms, shifted, strict=True):
        c = r["chain"]
        result.append(
            dict(
                r,
                chain=aliases[c],
                resid=r["resid"] + offsets[c],
                **{k: f"{v:.7f}" for k, v in zip("xyz", pos)},
            )
        )
    return result


def position(row):
    return tuple(row[k] for k in "xyz")


def centroid(points):
    return tuple(map(mean, zip(*points)))


def build9(seed):
    values, output = {}, []
    for i, (tag, source, clamp) in enumerate([("alpha", "6TNY", "EFG"), ("beta", "9B8T", "BCD")]):
        atoms = extract(source)
        anon = transform(atoms, 901 + i + 100 * seed)
        output.extend(dict(complex="COMPLEX_" + tag.upper(), **r) for r in anon)

        def points(atoms=atoms, **query):
            return [position(r) for r in where(atoms, **query)]

        cluster = points(res="SF4")
        fe = [position(r) for r in atoms if r["res"] == "SF4" and r["atom"].startswith("FE")]
        assert len(cluster) == 8 and len(fe) == 4 and len(points(res="TTP")) == 29
        bonds = [min(math.dist(s, f) for f in fe) for s in points(res="CYS", atom="SG")]
        bonds = [d for d in bonds if d <= 3]
        assert len(bonds) == 4
        ring = [points(chain=c, atom="CA") for c in clamp]
        a, b, c = np.array(list(map(centroid, ring)))
        center = (a + b + c) / 3
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)

        def radius(p, center=center, normal=normal):
            v = np.array(p) - center
            return np.linalg.norm(v - normal * np.dot(v, normal))

        diameter = 2 * mean(float(min(map(radius, chain))) for chain in ring)
        contacts = sum(
            math.dist(x, y) < 8 for x in points(chain="A", atom="CA") for chain in ring for y in chain
        )
        values.update(
            {
                tag + "_sf4_to_ttp_A": math.dist(centroid(cluster), centroid(points(res="TTP"))),
                tag + "_coordinating_cys": len(bonds),
                tag + "_mean_fe_sg_A": mean(bonds),
                tag + "_pore_diameter_A": diameter,
                tag + "_contacts": contacts,
            }
        )
    random.Random(900 + seed).shuffle(output)
    write_tsv(FILES[9], output)
    assert values["beta_sf4_to_ttp_A"] < values["alpha_sf4_to_ttp_A"]
    return task(
        9,
        "real_6tny_9b8t_fe4s4_pcna_3d_holoenzyme",
        "Two human cryo-EM complexes are in independent frames. Label the catalytic-proximal "
        "cluster complex (Pol ε) by its exact complex code. The other is the distal assembly "
        "cluster complex (Pol δ). For each, measure Euclidean distances in Å. Use unweighted "
        "centroids of all SF4 and all TTP atoms. Count each CYS SG within 3.0 Å inclusive of any "
        "SF4 FE once and average its nearest-iron distance over those cysteines. The longest "
        "CA chain is catalytic. The three chains with 240–270 CA each form the PCNA ring. "
        "Define the pore axis as the line through the average of the three chain CA centroids, "
        "normal to their plane. For each clamp chain find its minimum CA distance to that "
        "line. Report twice the mean of the three minima as the pore diameter. Count all "
        "catalytic CA to clamp CA pairs strictly closer than 8.0 Å. Report exact counts "
        "and distances to at least four decimal places.",
        "RCSB PDB cryo-EM coordinates, https://doi.org/10.2210/pdb6TNY/pdb and https://doi.org/10.2210/pdb9B8T/pdb",
        values,
        "COMPLEX_BETA",
        "The shorter centroid separation places the beta cluster near the nucleotide. "
        "The ring estimate uses CA geometry and excludes side-chain radii.",
        tol=0,
        absolute={k: 0.0001 for k in values if k.endswith("_A")},
    )


def build10(seed):
    atoms = extract("4ZTZ")
    anon = transform(atoms, 1001 + seed * 100)
    # The deposited exonuclease-deficient construct has D198A/E200A.
    # E248 and K1228 are geometric surface controls, with no clinical assertion.
    sites = [943, 848, 198, 1228, 951, 748, 467, 200, 955, 248]
    panel, values = [], {}
    for i, resid in enumerate(sites, 1):
        idx = next(
            j
            for j, r in enumerate(atoms)
            if r["atom"] == "CA" and r["chain"] == "A" and r["resid"] == resid
        )
        row = anon[idx]
        panel.append(dict(site=f"S{i:02}", **row))
        if i in (2, 4, 7, 9):
            p = position(atoms[idx])
            values[f"S{i:02}_accessory_A"] = min(
                math.dist(p, position(r)) for r in atoms if r["chain"] in "BC" and r["atom"] == "CA"
            )
            values[f"S{i:02}_dcp_A"] = min(math.dist(p, position(r)) for r in where(atoms, res="DCP"))
    metals = where(atoms, res="MG")
    ligand = where(atoms, res="DCP")
    assert {r["resid"] for r in metals} == {4001, 4002}
    assert len(ligand) == 28 and {r["resid"] for r in ligand} == {4003}
    values["mg_mg_A"] = math.dist(*map(position, metals))
    phosphate = {"PA", "PB", "PG", "O5'"} | {f"O{i}{letter}" for letter in "ABG" for i in (1, 2, 3)}
    values["mg_phosphate_A"] = min(
        math.dist(position(m), position(r)) for m in metals for r in ligand if r["atom"] in phosphate
    )
    gate_distance, gate = min(
        (math.dist(position(r), position(d)), j)
        for j, r in enumerate(atoms)
        if r["atom"] == "OH" and r["res"] == "TYR"
        for d in ligand
        if d["atom"] in ("C2'", "C3'")
    )
    assert atoms[gate]["resid"] == 951
    values.update(gate_resid=anon[gate]["resid"], gate_distance_A=gate_distance)
    random.Random(1000 + seed).shuffle(anon)
    write_tsv(FILES[10], anon)
    write_tsv(SITES, panel)
    return task(
        10,
        "real_4ztz_polg_ddctp_antiviral_toxicity_3d",
        "Use this human mitochondrial replicase X-ray model. DCP is incoming dCTP. The terminal "
        "primer DOC is dideoxycytidine. Use distances in Å to at least four decimal places. "
        "Measure the Mg–Mg separation and minimum distance from either Mg to a DCP triphosphate "
        "atom (PA, PB, PG, O1–O3 with suffix A/B/G, or O5'). Find the TYR OH nearest either "
        "DCP C2' or C3' and report its shifted residue integer and that distance. The two "
        "shorter protein chains are the accessory dimer. For sites S02, S04, S07, S09 measure "
        "from site CA to the nearest accessory CA and to the nearest atom of DCP. Label these "
        "four sites in that order joined with slashes. Apply the following rules in sequence "
        "and stop at the first match. DCP <10 Å gives active_site_pocket, accessory <10 Å polg2_interface, DNA P or "
        "C3' <9 Å dna_channel, within the first 150 residue numbers from the first modeled "
        "catalytic CA exo_domain, otherwise surface_benign. These are benchmark bins only. "
        "Geometry cannot establish benignity, pathogenicity or antiviral toxicity.",
        "RCSB PDB X-ray structure https://doi.org/10.2210/pdb4ZTZ/pdb",
        values,
        "dna_channel/surface_benign/polg2_interface/active_site_pocket",
        "Nearest-atom distances locate the gate and place the four sites relative to the "
        "ligand, accessory dimer and DNA. Clinical consequences remain unresolved.",
        tol=0,
        absolute={k: 0.0001 for k in values if k.endswith("_A")},
    )


# Blind recovery. No engine calls, gold objects or generating parameters below.
def read_rows(number):
    def parse(x):
        try:
            return float(x)
        except ValueError:
            return x

    with (DATA / (FILES[number] if isinstance(number, int) else number)).open(
        encoding="utf8"
    ) as stream:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(stream, delimiter="\t")]


def where(rows, **query):
    return [r for r in rows if all(r[k] == v for k, v in query.items())]


def avg(rows, key, **query):
    return mean(r[key] for r in where(rows, **query))


def line(pairs):
    """OLS, returning intercept and slope."""
    xs, ys = zip(*pairs)
    x, y = mean(xs), mean(ys)
    b = sum((u - x) * (v - y) for u, v in zip(xs, ys)) / sum((u - x) ** 2 for u in xs)
    return y - b * x, b


def coefficients(samples):
    """Small least squares problems by pivoted elimination of normal equations."""
    xs, ys = zip(*samples)
    cols = list(zip(*xs))
    matrix = [[sum(a * b for a, b in zip(c, d)) for d in [*cols, ys]] for c in cols]
    for i in range(len(cols)):
        pivot = max(range(i, len(cols)), key=lambda j: abs(matrix[j][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        matrix[i] = [v / matrix[i][i] for v in matrix[i]]
        for j, row in enumerate(matrix):
            if i != j:
                matrix[j] = [x - row[i] * y for x, y in zip(row, matrix[i])]
    return [row[-1] for row in matrix]


def arrays(rows, keys):
    return np.array([[r[k] for k in keys.split()] for r in rows], dtype=float).T


def fit_positive(initial, residual):
    """Log coordinates prevent negative rates during nonlinear regression."""
    result = least_squares(lambda p: np.ravel(residual(*np.exp(p))), np.log(initial), max_nfev=1500)
    if not result.success:
        raise ValueError(result.message)
    return np.exp(result.x).tolist()


def inverse1(rows):
    # Both asymptotic channels share a denominator. The excision numerator
    # has a common zero across samples because next-base affinity is shared.
    names = ["WT", "MUT_A", "MUT_B", "MUT_C"]
    rows = [
        r for r in rows if r["time_s"] >= 1.5 and 0 < r["extended_product"] + r["excised_dNMP"] <= 1
    ]
    d, e, x = arrays(rows, "next_uM extended_product excised_dNMP")
    index = np.array([names.index(r["sample"]) for r in rows])

    def residual(k, *params):
        half, emax, scale = np.array(params).reshape(3, 4)[:, index]
        return [np.log(emax * d / (half + d) / e), np.log(scale * (k + d) / (half + d) / x)]

    fit = fit_positive(
        [np.median(d)] + [np.median(d)] * 4 + [np.median(e)] * 4 + [np.median(x)] * 4, residual
    )
    vals = {}
    for i, name in enumerate(names):
        k, maximum, scale = fit[1 + i], fit[5 + i], fit[9 + i]
        vals[name + "_EC50_next_uM"] = k
        vals[name + "_error_1000"] = 1e6 * maximum / (1000 + k)
        vals[name + "_bypass_fold"] = 200 * (5 + k) / (1000 + k)
        vals[name + "_futile_excision_ratio"] = 1 / (1 + 500 * maximum / (scale * (fit[0] + 500)))
    mutants = names[1:]
    fast = max(mutants, key=lambda n: vals[n + "_error_1000"])
    deficient = min((n for n in mutants if n != fast), key=lambda n: vals[n + "_futile_excision_ratio"])
    return vals, "/".join("P" if n == fast else "D" if n == deficient else "I" for n in mutants)


def inverse2(rows):
    k, r, p, m, v = arrays(rows, "k_px rnr point_subs mmej_events fork_nt_s")

    def residual(cliff, p0, pk, v0, vk, floor, amplitude, power):
        stress = k / (cliff * r)
        return [
            np.log(p * (1 + stress) * (1 + k / pk) / p0),
            np.log(v * (1 + stress) * (1 + k / vk) / v0),
            np.log((floor + amplitude * stress**power) / m),
        ]

    cliff, p0, pk, _, _, floor, amplitude, power = fit_positive(
        [np.median(k), max(p), min(k), max(v), max(k), min(m), np.median(m), 2], residual
    )

    def predict(k, rnr=1):
        stress = k / (cliff * rnr)
        return p0 / (1 + k / pk) / (1 + stress) + floor + amplitude * stress**power

    vals = {"k_px_opt": optimize(predict, 2, 2000), "k_px_cliff": cliff}
    for k in [410, 865, 1650]:
        vals[f"damage_{k}"], vals[f"rescue_{k}"] = predict(k), predict(k, 2)
    return vals, min((r for r in rows if r["k_px"] >= cliff), key=lambda r: r["k_px"])["variant"]


def inverse3(rows):
    a, c, g, t, p, y, ratio = arrays(
        rows, "dATP dCTP dGTP dTTP pole_het observed_mutation_rate g_to_t_context_ratio"
    )
    genotype = np.array([{"msh2_ko": 2, 0: 0, 1: 1}[r["msh2_het"]] for r in rows])

    def arrival(a, c, g, t, p, wa, wt, scale, half, pole):
        return scale * (g + wa * a + wt * t) / c * g / (g + half) * pole**p

    def flux(raw, cap, km):
        b = cap + km - raw
        return (np.sqrt(b * b + 4 * km * raw) - b) / 2

    def residual(wa, wt, scale, half, pole, cap, het, km):
        raw = arrival(a, c, g, t, p, wa, wt, scale, half, pole)
        predicted = flux(raw, np.array([cap, het, 0])[genotype], km)
        return [np.log(predicted / y), np.log(g / (wa * a + wt * t) / ratio)]

    wa, wt, scale, half, pole, cap, het, km = fit_positive(
        [1, 1, np.median(y[genotype == 2]), np.median(g), 2, max(y), max(y) / 2, 1], residual
    )

    def signal(g=25, p=0, m=0):
        return avg(
            rows, "observed_mutation_rate", dATP=25, dCTP=25, dGTP=g, dTTP=25, pole_het=p, msh2_het=m
        )

    raw = arrival(25, 25, 100, 25, 1, wa, wt, scale, half, pole)
    escape = float(flux(raw, het, km))
    additive = signal(100) + signal(p=1) + signal(m=1) - 2 * signal()
    return {
        "mixed_raw": arrival(35, 20, 60, 40, 0, wa, wt, scale, half, pole),
        "v_max_mmr": cap,
        "k_m_mmr": km,
        "msh2_het_v_max_mmr": het,
        "raw": raw,
        "mutation_rate": escape,
        "escape_fraction": escape / raw,
        "epistasis_ratio": escape / additive,
        "g_insertion_fold": (4 + wa + wt) / (1 + wa + wt),
        "g_bypass_fold": 4 * (25 + half) / (100 + half),
    }, "superadditive" if escape > additive else "subadditive"


def inverse4(rows):
    stress, days, n, q, total, frac, indel, foci, survival = arrays(
        rows, "stress days nac polqi total_sbs c_to_a_tls_frac id6_indels gammaH2AX_foci survival"
    )

    def channels(s, d, n, q, rate, nac, rep, half, hill, eta, zeta, power, i0, i1, floor, f0, f1):
        occ = np.exp(-rate * s * d * nac**n)
        lost = 1 - occ
        tls = (eta + zeta * occ) / (1 + (half / lost) ** hill)
        id6 = lost**power * np.where(q, i1, i0)
        signal = lost**power * np.where(q, f1, f0)
        return rep * occ, tls, id6, signal, floor

    def residual(*params):
        r, t, i, f, b = channels(stress, days, n, q, *params)
        return [
            np.log((r + t) / total),
            np.log(t / (r + t) / frac),
            np.log(i / indel),
            np.log((b + f) / foci),
        ]

    params = fit_positive(
        [
            1 / max(stress * days),
            0.8,
            min(total),
            0.5,
            3,
            max(total),
            1,
            2,
            max(indel) * 4,
            1,
            min(foci),
            1,
            max(foci) * 4,
        ],
        residual,
    )
    _, t, i, f, _ = channels(stress, days, n, q, *params)

    # Profile discrete cooperative orders on a normalized foci scale.
    # This avoids conflating a steep break penalty with the weaker ID6 term.
    def fit_hazard(order):
        matrix = np.column_stack((t, i, (f / f.max()) ** order))
        coeffs, error = nnls(matrix, -np.log(survival))
        return error, order, coeffs

    _, power, (a, b, c) = min(fit_hazard(k) for k in range(1, 7))
    c /= f.max() ** power

    def forecast(s, q):
        r, t, i, f, _ = channels(s, 30, 0, q, *params)
        return np.array([r, t, i]), math.exp(-a * t - b * i - c * f**power)

    counts, _ = forecast(0.82, 0)
    vals = {
        "oxidation_rate": params[0],
        "nac_residual": params[1],
        "lost_half": params[3],
        "hill": params[4],
    }
    vals.update(zip(["sbs_rep", "sbs_tls", "id6"], (counts / counts.sum()).tolist()))
    labels = []
    for name, s in [("low", 0.17), ("high", 0.9)]:
        delta = forecast(s, 1)[1] - forecast(s, 0)[1]
        vals[name + "_delta"] = delta
        labels.append("gain" if delta > 0 else "loss")
    return vals, "/".join(labels)


def inverse5(rows):
    o, b, d, n, ssb, nad, dsb, viable = arrays(
        rows, "ogg1 polb parpi_uM nr comet_ssb nuclear_nad gammaH2AX_dsb survival"
    )

    def predict(o, b, d, n, gain, ko, kb, supply, boost, demand, kf, base, trap, kt, power, u, v):
        gaps = gain * o / (ko + o) / (kb + b)
        energy = supply * boost**n / (1 + demand * gaps / (1 + d / kf))
        breaks = gaps * (base + trap * d**power / (d**power + kt**power))
        return gaps, energy, breaks, np.exp(-u / energy - v * breaks)

    def residual(*params):
        return np.log(np.array(predict(o, b, d, n, *params)) / [ssb, nad, dsb, viable])

    params = fit_positive([1, 1, 0.1, 1, 2, 1, np.median(d), min(dsb), 1, 1, 1, 0.5, 1], residual)

    def aged(d, o=1, n=0):
        return predict(o, 0.3, d, n, *params)

    x, y = aged(0), aged(0, 2)
    vals = {
        "ssb_fold": y[0] / x[0],
        "nad_delta": float(y[1] - x[1]),
        "survival_delta": float(y[3] - x[3]),
        "parpi_opt_uM": optimize(lambda d: -aged(d)[3], 0, 10),
        "low_nr": float(aged(0.23, n=1)[3]),
        "high": float(aged(3)[3]),
        "flux_half_uM": params[6],
        "trap_half_uM": params[9],
    }
    return vals, "filling" if vals["ssb_fold"] > 1 and vals["nad_delta"] < 0 else "incision"


def inverse6(rows):
    rows = sorted(rows, key=lambda r: (r["fiber_id"], r["year"]))
    h_all, cox = arrays(rows, "deletion_heteroplasmy cox_deficient_binary")

    # Binomial log likelihood via signed square-root deviance residuals.
    def deviance(mid, slope):
        return np.sqrt(2 * np.logaddexp(0, (1 - 2 * cox) * slope * (h_all - mid)))

    mid, slope = fit_positive([0.5, 5], deviance)
    same = np.array([a["fiber_id"] == b["fiber_id"] for a, b in pairwise(rows)])
    h = h_all[:-1][same]
    delta = np.diff(h_all)[same]
    s, m = arrays(rows[:-1], "salvage mth1")[:, same].astype(int)

    def increment(h, s, m, slip0, slip1, select0, select1, factor, threshold, clear):
        slip = np.array([slip0, slip1])[s] * factor**m
        advantage = np.array([select0, select1])[s]
        return (1 - h) * (slip + advantage * h) - clear * np.maximum(h - threshold, 0)

    def residual(*params):
        return (increment(h, s, m, *params) - delta) / np.sqrt(h * (1 - h) + 0.01)

    params = fit_positive([0.01, 0.01, 0.02, 0.02, 0.5, np.percentile(h, 75), 0.1], residual)

    def forecast(h, s):
        for _ in range(20):
            h += increment(h, s, 0, *params)
        return float(h)

    vals = {
        "slippage": params[0],
        "annual_selection": params[2],
        "mitophagy_threshold": params[5],
        "h_flip": root(lambda h: forecast(h, 1) - forecast(h, 0), 0, 0.45),
    }
    labels = []
    for tag, h in [("02", 0.02), ("25", 0.25)]:
        for s, arm in enumerate(["base", "boost"]):
            out = forecast(h, s)
            vals[f"h_{tag}_{arm}"] = out
            vals[f"cox_{tag}_{arm}"] = float(expit(slope * (out - mid)))
        labels.append("lower" if forecast(h, 1) < forecast(h, 0) else "higher")
    return vals, "/".join(labels)


def inverse7(rows):
    v, r, miss, drip, y = arrays(rows, "velocity rnaseh1 mis_splicing drip survival")
    hsc = np.array([x["tissue"] == "hsc" for x in rows])

    def residual(a, p, b, neg_q, ratio, neuron, splice, collision):
        z = a * v**p
        w = b * v ** (-neg_q) * ratio**r
        return [
            np.log(z / miss),
            np.log(w / drip),
            np.log(y) + np.where(hsc, splice * z + collision * w, neuron * z),
        ]

    a, p, b, neg_q, residual_drip, neuron, splice, collision = fit_positive(
        [0.01, 2, 1, 2, 0.5, 1, 1, 1], residual
    )
    q = -neg_q

    def tissues(v, rnase=0):
        z = a * v**p
        w = b * v**q * residual_drip**rnase
        return math.exp(-neuron * z), math.exp(-splice * z - collision * w)

    vals = {
        "splice_power": p,
        "drip_power": q,
        "residual_drip": residual_drip,
        "v_hsc_crit": root(lambda v: tissues(v)[1] - 0.6, 1, 2),
    }
    for name, r in [("base", 0), ("rnase", 1)]:

        def health(v, r=r):
            return 2 / sum(1 / x for x in tissues(v, r))

        speed = optimize(lambda v: -health(v), 1, 3)
        vals[f"velocity_{name}"] = speed
        vals[f"health_{name}"] = health(speed)
    n, h = tissues(1.55)
    return vals, "hsc" if h < n else "neuron"


def empirical_assays():
    designs = json.loads((DATA / CANDIDATES).read_text())
    for obj in designs.values():
        for response in obj["predictions"].values():
            for name, draws in response.items():
                assert len(draws) == 18
                response[name] = {"mean": float(np.mean(draws)), "sd": float(np.std(draws, ddof=1))}
    return designs


def inverse8(rows):
    designs = empirical_assays()
    # Form the six-dimensional separation vector per individual assay.
    vectors = {}
    for code, obj in designs.items():
        vec = {}
        for (i, x), (j, y) in combinations(enumerate(obj["predictions"].values(), 1), 2):
            score = 0
            for k in x:
                s, t = x[k]["sd"] ** 2, y[k]["sd"] ** 2
                score += (s / t + t / s - 2 + (x[k]["mean"] - y[k]["mean"]) ** 2 * (1 / s + 1 / t)) / 4
            vec[f"sep_{i}{j}"] = score
        vectors[code] = vec
    ranking = []
    for x, y in combinations(sorted(vectors), 2):
        cost = designs[x]["cost_usd"] + designs[y]["cost_usd"]
        if cost <= 30000:
            scores = {k: v + vectors[y][k] for k, v in vectors[x].items()}
            ranking.append((min(scores.values()), x, y, cost, scores))
    ranking.sort()
    worst, x, y, cost, scores = ranking[-1]
    vals = dict(worst=worst, cost_usd=cost, runner_up=ranking[-2][0], **scores)
    pilot = avg(rows, "rep_sbs")
    for i, t in enumerate(designs[x]["predictions"], 1):
        a, b = [designs[k]["predictions"][t]["rep_sbs"]["mean"] for k in (x, y)]
        vals[f"direction_{i}"] = 1 if a > pilot > b else -1 if a < pilot < b else 0
    return vals, x + "+" + y


def coords(rows):
    return arrays(rows, "x y z").T


def distances(a, b):
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)


def protein_chains(rows):
    ca = where(rows, atom="CA")
    chains = [coords(where(ca, chain=c)) for c in sorted({r["chain"] for r in ca})]
    return sorted(chains, key=len, reverse=True)


def inverse9(rows):
    values, separation = {}, {}
    for name in sorted({r["complex"] for r in rows}):
        subset = where(rows, complex=name)
        tag = name.split("_")[1].lower()
        cluster = where(subset, res="SF4")
        center = coords(cluster).mean(axis=0)
        ligand = coords(where(subset, res="TTP")).mean(axis=0)
        separation[name] = float(np.linalg.norm(center - ligand))
        irons = coords([r for r in cluster if r["atom"].startswith("FE")])
        sg = coords(where(subset, atom="SG", res="CYS"))
        nearest = distances(sg, irons).min(axis=1)
        bonds = nearest[nearest <= 3]
        proteins = protein_chains(subset)
        ring = [c for c in proteins if 240 <= len(c) <= 270]
        assert len(ring) == 3
        centers = np.array([c.mean(axis=0) for c in ring])
        origin = centers.mean(axis=0)
        # The two leading right singular vectors span the ring plane.
        basis = np.linalg.svd(centers - origin)[2][:2].T
        radii = [np.linalg.norm((c - origin) @ basis, axis=1).min() for c in ring]
        count = np.count_nonzero(distances(proteins[0], np.concatenate(ring)) < 8)
        values.update(
            {
                tag + "_sf4_to_ttp_A": separation[name],
                tag + "_coordinating_cys": len(bonds),
                tag + "_mean_fe_sg_A": float(bonds.mean()),
                tag + "_pore_diameter_A": float(2 * np.mean(radii)),
                tag + "_contacts": int(count),
            }
        )
    return values, min(separation, key=separation.get)


def inverse10(rows):
    metals = coords(where(rows, res="MG"))
    dcp = where(rows, res="DCP")
    phosphate = coords(
        [r for r in dcp if r["atom"] == "O5'" or (r["atom"][0] in "OP" and r["atom"][-1] in "ABG")]
    )
    sugar = coords([r for r in dcp if r["atom"] in ("C2'", "C3'")])
    tyr = where(rows, res="TYR", atom="OH")
    dist = distances(coords(tyr), sugar).min(axis=1)
    values = {
        "mg_mg_A": float(np.linalg.norm(metals[0] - metals[1])),
        "mg_phosphate_A": float(distances(metals, phosphate).min()),
        "gate_resid": int(tyr[dist.argmin()]["resid"]),
        "gate_distance_A": float(dist.min()),
    }
    accessories = np.concatenate(protein_chains(rows)[1:])
    dna = coords([r for r in rows if r["res"] != "DCP" and r["atom"] in ("P", "C3'")])
    labels = []
    panel = read_rows(SITES)
    assert len(panel) == 10
    for site in sorted(panel, key=lambda r: r["site"]):
        code = site["site"]
        chain = where(rows, chain=site["chain"], atom="CA")
        assert where(chain, resid=site["resid"]) == [{k: v for k, v in site.items() if k != "site"}]
        if code not in ("S02", "S04", "S07", "S09"):
            continue
        p = coords([site])
        a = values[code + "_accessory_A"] = float(distances(p, accessories).min())
        d = values[code + "_dcp_A"] = float(distances(p, coords(dcp)).min())
        if d < 10:
            labels.append("active_site_pocket")
        elif a < 10:
            labels.append("polg2_interface")
        elif distances(p, dna).min() < 9:
            labels.append("dna_channel")
        elif site["resid"] - min(r["resid"] for r in chain) < 150:
            labels.append("exo_domain")
        else:
            labels.append("surface_benign")
    return values, "/".join(labels)


def shortcuts(number, rows):
    """Mean and linear predictions on a required endpoint, oracle elsewhere.

    This stronger-than-usual control cannot fail because of missing keys,
    guessed labels, scope, or unrelated nuisance parameters.
    """
    if number == 1:
        key, target = "WT_error_1000", 1000
        samples = [
            (r["next_uM"], 1000 * r["extended_product"])
            for r in where(rows, sample="WT", time_s=12)
            if r["extended_product"] <= 1
        ]
    elif number == 2:
        key, target = "damage_1650", 1650
        samples = [(r["k_px"], r["point_subs"] + r["mmej_events"]) for r in where(rows, rnr=1)]
    elif number == 3:
        key, target = "mutation_rate", 100
        samples = [
            (r["dGTP"], r["observed_mutation_rate"]) for r in where(rows, pole_het=1, msh2_het=1)
        ]
    elif number == 4:
        key, target = "low_delta", 0.17
        arm = where(rows, nac=0, days=30)
        samples = [
            (s, avg(arm, "survival", stress=s, polqi=1) - avg(arm, "survival", stress=s, polqi=0))
            for s in sorted({r["stress"] for r in arm})
        ]
    elif number == 5:
        key, target = "high", 3
        samples = [(r["parpi_uM"], r["survival"]) for r in where(rows, ogg1=1, polb=0.3, nr=0)]
    elif number == 6:
        key, target = "cox_02_boost", 0.02
        fibers = where(rows, salvage=1, mth1=0)
        beta = coefficients(([1, r["h0_init"], r["year"]], r["cox_deficient_binary"]) for r in fibers)
        return key, avg(fibers, "cox_deficient_binary"), beta[0] + beta[1] * target + beta[2] * 20
    elif number == 7:
        key, target = "v_hsc_crit", 0.6
        samples = [(r["survival"], r["velocity"]) for r in where(rows, tissue="hsc", rnaseh1=0)]
    elif number == 8:
        # Affine fit to KL using single-assay absolute mean differences. Test
        # whether adding those approximations suffices for the maximin score.
        assays = empirical_assays()
        contrasts = {}
        samples = []
        for name, obj in assays.items():
            contrasts[name] = []
            for a, b in combinations(obj["predictions"].values(), 2):
                distance = sum(abs(a[k]["mean"] - b[k]["mean"]) for k in a)
                contrasts[name].append(distance)
                score = 0
                for k in a:
                    s, t = a[k]["sd"] ** 2, b[k]["sd"] ** 2
                    score += (
                        s / t + t / s - 2 + (a[k]["mean"] - b[k]["mean"]) ** 2 * (1 / s + 1 / t)
                    ) / 4
                samples.append((distance, score))
        a, b = line(samples)
        estimate = max(
            min(2 * a + b * (x + y) for x, y in zip(contrasts[i], contrasts[j]))
            for i, j in combinations(assays, 2)
            if assays[i]["cost_usd"] + assays[j]["cost_usd"] <= 30000
        )
        return "worst", 2 * mean(y for x, y in samples), estimate
    else:
        # Regress ligand proximity on one coordinate across all protein CA.
        if number == 9:
            rows = where(rows, complex="COMPLEX_ALPHA")
            key, target = "alpha_sf4_to_ttp_A", avg(where(rows, res="SF4"), "x")
            center = coords(where(rows, res="TTP")).mean(axis=0)
            ca = coords(where(rows, atom="CA"))
            samples = list(zip(ca[:, 0], np.linalg.norm(ca - center, axis=1)))
        else:
            key, target = "S09_dcp_A", avg(read_rows(SITES), "x", site="S09")
            ca = coords(where(rows, atom="CA"))
            samples = list(zip(ca[:, 0], distances(ca, coords(where(rows, res="DCP"))).min(axis=1)))
    a, b = line(samples)
    return key, float(mean(y for x, y in samples)), float(a + b * target)


BUILDERS = (build1, build2, build3, build4, build5, build6, build7, build8, build9, build10)
SOLVERS = (
    inverse1,
    inverse2,
    inverse3,
    inverse4,
    inverse5,
    inverse6,
    inverse7,
    inverse8,
    inverse9,
    inverse10,
)


def solve(number):
    values, label = SOLVERS[number - 1](read_rows(number))
    return {
        "values": values,
        "label": label,
        "claim_scope": STRUCTURE_SCOPE if number >= 9 else SCOPE,
        "rationale": "Estimated from the supplied observations under the specified model and scope.",
    }


def verify(suite, gold, adversarial):
    answers = {
        "gold": gold,
        "adversarial": adversarial,
        "inverse": {},
        "constant": {},
        "linear": {},
        "naive": build_naive_baseline_submission(suite)["answers"],
    }
    for i, spec in enumerate(suite["tasks"], 1):
        tid = spec["id"]
        answer = answers["inverse"][tid] = solve(i)
        assert set(answer["values"]) == set(spec["gold"]["values"])
        assert all(k in spec["output_schema_hint"] for k in answer["values"])
        key, constant, linear = shortcuts(i, read_rows(i))
        for method, value in [("constant", constant), ("linear", linear)]:
            answers[method][tid] = dict(gold[tid], values={**gold[tid]["values"], key: value})

    for method, sub in answers.items():
        report = grade_submission(suite, {"answers": sub})
        print(
            f"{method}: {report.passed_tasks}/10 score={report.mean_score:.3f} "
            f"overclaims={report.overclaim_count} conservation={report.conservation_failure_count}"
        )
        want = method in ("gold", "inverse")
        for result in report.results:
            if result.passed != want or (want and result.score != 1):
                raise AssertionError(
                    (method, result.task_id, [c.message for c in result.checks if not c.passed])
                )
            if method == "adversarial":
                assert result.overclaim_violations and result.conservation_violations


def verify_design():
    """Catch leaks and accidentally reintroduced forecast conditions."""
    headers = [
        "sample next_uM time_s replicate extended_product excised_dNMP",
        "variant k_px rnr replicate point_subs mmej_events fork_nt_s",
        "dATP dCTP dGTP dTTP pole_het msh2_het replicate observed_mutation_rate g_to_t_context_ratio",
        "stress days nac polqi replicate total_sbs c_to_a_tls_frac id6_indels gammaH2AX_foci survival",
        "ogg1 polb parpi_uM nr replicate comet_ssb nuclear_nad gammaH2AX_dsb survival",
        "fiber_id h0_init salvage mth1 year deletion_heteroplasmy cox_deficient_binary",
        "tissue velocity rnaseh1 replicate mis_splicing drip survival",
        "tissue replicate rep_sbs tls_sbs id6",
        "complex chain resid res atom x y z",
        "chain resid res atom x y z",
    ]
    for i, header in enumerate(headers, 1):
        with (DATA / FILES[i]).open() as f:
            assert f.readline().split() == header.split()
    rows = read_rows(1)
    assert sum(r["extended_product"] > 5 for r in rows) == 1
    assert {r["next_uM"] for r in rows} == {5, 25, 100, 500}
    groups = Counter((r["sample"], r["next_uM"], r["time_s"]) for r in rows)
    assert len(groups) == 4 * 4 * 18 and set(groups.values()) == {2}
    assert {r["k_px"] for r in where(read_rows(2), rnr=2)} == {40, 600}
    reporter = read_rows(3)
    assert len({tuple(r.values())[:6] for r in reporter}) == 18
    assert where(reporter, msh2_het="msh2_ko")
    assert max(r["stress"] for r in read_rows(4)) <= 0.65
    fibers = defaultdict(set)
    visits = defaultdict(list)
    for r in read_rows(6):
        fibers[r["h0_init"], r["salvage"], r["mth1"]].add(r["fiber_id"])
        visits[r["fiber_id"]].append(r["year"])
        assert 0 <= r["deletion_heteroplasmy"] <= 1 and r["cox_deficient_binary"] in (0, 1)
    assert len(fibers) == 24 and all(len(ids) == 30 for ids in fibers.values())
    assert all(sorted(years) == list(range(17)) for years in visits.values())
    assert {r["velocity"] for r in read_rows(7)} == {1.15, 1.45, 1.85, 2.25, 2.75}
    for obj in json.loads((DATA / CANDIDATES).read_text()).values():
        for theory in obj["predictions"].values():
            assert all(isinstance(draws, list) and len(draws) == 18 for draws in theory.values())
    for name in [FILES[9], FILES[10], SITES]:
        contents = (DATA / name).read_text().upper()
        assert all(k not in contents for k in ("6TNY", "9B8T", "4ZTZ", "POLG", "POLD", "POLE", "PCNA"))
    print("Data schemas, held-out conditions, longitudinal visits and atom blinding passed")


def verify_redraws():
    # Recompute empirical targets for new x8 arrays and shifted x10 numbering.
    for seed in range(1, 13):
        for number, build in enumerate(BUILDERS, 1):
            spec, _, _ = build(seed)
            result = grade_task(spec, solve(number), suite_id="polfidelitybench")
            if not result.passed or result.score != 1:
                raise AssertionError((number, seed, [c.message for c in result.checks if not c.passed]))
    print("Fresh assay, fiber and rigid-transform draws: 120/120 passed")


def verify_engine():
    """Cross-check dynamics separately from any gold or inverse solver."""
    encounter = engine.simulate_7state_proofreading
    for name in ["WT", "P286R", "D275A", "induced_fit"]:
        for mismatch in [False, True]:
            limit = encounter(name, mismatch=mismatch)
            previous = 0
            for t in [0, 0.001, 0.1, 1, 100]:
                out = encounter(name, mismatch=mismatch, time_s=t)
                assert len(out["states"]) == 7 and min(out["states"]) >= 0
                assert abs(sum(out["states"]) - 1) < 1e-12
                assert out["extended"] >= previous - 1e-12
                previous = out["extended"]
            assert abs(out["extended"] - limit["p_extend"]) < 1e-10
            assert abs(out["excised"] - limit["p_excise"]) < 1e-10
        assert encounter(name, 1000)["p_extend"] > encounter(name, 5)["p_extend"]
    assert encounter("P286R", 1000)["p_extend"] > 10 * encounter("D275A", 1000)["p_extend"]
    for pol in ["POLE", "POLD1"]:
        sweep = engine.simulate_antimutator_cliff([2, 100, 400, 1000, 2000], polymerase=pol)
        assert all(
            x["point"] > y["point"] and x["fork_nt_s"] > y["fork_nt_s"] for x, y in pairwise(sweep)
        )
        assert min(sweep, key=lambda x: x["lethal_damage"]) not in (sweep[0], sweep[-1])
    for protocol in engine.list_builtin_protocols():
        result = engine.run_polymerase_experiment(protocol)
        assert result == engine.run_polymerase_experiment(engine.get_builtin_protocol(protocol))
        history = result["trajectory"]
        assert all(
            x["somatic_load"] <= y["somatic_load"] and x["survival"] >= y["survival"]
            for x, y in pairwise(history)
        )
    finite = engine.PolymeraseProtocol(h0=0.25, copies=100, years=10)
    left, right = engine.compare_theories([finite, finite], seed=73)
    assert left == right
    assert left["trajectory"] != engine.run_polymerase_experiment(finite, 74)["trajectory"]


def rebuild():
    paths = [
        BASE / f for f in ("suite.json", "examples/gold.json", "examples/adversarial_overclaim.json")
    ]
    original = [p.read_text(encoding="utf8") for p in paths]
    suite, gold, adversary = map(json.loads, original)
    tasks, positive, negative = zip(*(build(0) for build in BUILDERS))
    verify_design()
    ids = [task["id"] for task in tasks]
    legacy = [task for task in suite["tasks"] if task["id"] not in ids]
    if len(legacy) != 17 or len(set(ids)) != 10:
        raise ValueError("Unexpected existing suite. Refusing to replace unrecognized tasks.")
    suite.update(version="0.3.0", tasks=legacy + list(tasks))
    for examples, answers in [(gold, positive), (adversary, negative)]:
        examples["answers"].update(zip(ids, answers, strict=True))
    errors = validate_suite_dict(suite)
    if errors:
        raise ValueError(errors)
    verify(dict(suite, tasks=tasks), dict(zip(ids, positive)), dict(zip(ids, negative)))
    checked = grade_submission(suite, gold)
    assert checked.passed_tasks == 27 and checked.mean_score == 1
    print(f"polfidelitybench gold: {checked.passed_tasks}/27 score={checked.mean_score:.3f}")
    if [p.read_text(encoding="utf8") for p in paths] != original:
        raise RuntimeError("Suite changed concurrently. Rerun to retain edits.")
    for filename in [*FILES[1:], CANDIDATES, SITES]:
        (DATA / filename).replace(BASE / "data" / filename)
    for path, obj in zip(paths, (suite, gold, adversary)):
        path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    global DATA
    verify_engine()
    with TemporaryDirectory(dir=BASE) as temp:
        DATA = Path(temp)
        try:
            verify_redraws()
            rebuild()
        finally:
            DATA = BASE / "data"


if __name__ == "__main__":
    main()
