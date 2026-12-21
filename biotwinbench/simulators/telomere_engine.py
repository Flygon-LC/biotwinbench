"""Full-lifecycle human telomere / telomerase simulator (pure Python stdlib).

Deterministic-seed mechanistic engine covering:
transcriptional origin -> RNP biogenesis -> single-molecule RAP catalysis ->
92-chromosome-end stochastic erosion -> M1 senescence / M2 BFB crisis / ALT-BIR ->
nucleo-mitochondrial TERT(Y707) shuttle -> tissue survival and oncogenic hazard.

No NumPy/SciPy. All RNGs are ``random.Random`` instances seeded by the caller.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

N_CHROMOSOME_ENDS = 92
L_CRIT_KB = 3.0
HEXAMER_KB = 0.006  # 6 bp


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _stdev(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def _percentile(xs: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile; p in [0, 100]."""
    if not xs:
        return 0.0
    ys = sorted(xs)
    if len(ys) == 1:
        return ys[0]
    rank = (p / 100.0) * (len(ys) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ys[lo]
    w = rank - lo
    return ys[lo] * (1.0 - w) + ys[hi] * w


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0.0:
        return 0
    if lam > 30.0:
        # Normal approximation for large lambda, still deterministic given rng
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


def _expovariate(rng: random.Random, mean: float) -> float:
    u = max(1e-12, rng.random())
    return -mean * math.log(u)


def _multinomial(rng: random.Random, n: int, probs: Sequence[float]) -> list[int]:
    counts = [0] * len(probs)
    remaining = n
    mass = sum(probs)
    if mass <= 0.0 or n <= 0:
        return counts
    norm = [p / mass for p in probs]
    for i, p in enumerate(norm[:-1]):
        if remaining <= 0:
            break
        # Binomial via sequential Bernoulli is slow; use inverse CDF on remaining
        # Exact binomial:
        c = 0
        for _ in range(remaining):
            if rng.random() < p / max(1e-15, sum(norm[i:])):
                c += 1
        counts[i] = c
        remaining -= c
    counts[-1] = remaining
    return counts


def gaussian_kl(m1: float, s1: float, m2: float, s2: float) -> float:
    """KL(N(m1,s1^2) || N(m2,s2^2))."""
    s1 = max(s1, 1e-9)
    s2 = max(s2, 1e-9)
    return math.log(s2 / s1) + (s1 * s1 + (m1 - m2) ** 2) / (2.0 * s2 * s2) - 0.5


def symmetric_gaussian_kl(m1: float, s1: float, m2: float, s2: float) -> float:
    return 0.5 * (gaussian_kl(m1, s1, m2, s2) + gaussian_kl(m2, s2, m1, s1))


def gaussian_js(m1: float, s1: float, m2: float, s2: float) -> float:
    """Jensen-Shannon divergence of two Gaussians via a 2-component mixture approximation.

    Uses the closed-form symmetric KL as the primary discriminability (exact);
    JS is reported as 0.5 * (KL(P||M) + KL(Q||M)) with M the moment-matched
    Gaussian of the equal mixture (approximate but deterministic).
    """
    m = 0.5 * (m1 + m2)
    v = 0.5 * (s1 * s1 + m1 * m1 + s2 * s2 + m2 * m2) - m * m
    s = math.sqrt(max(v, 1e-12))
    return 0.5 * (gaussian_kl(m1, s1, m, s) + gaussian_kl(m2, s2, m, s))


# ---------------------------------------------------------------------------
# Chromosome-arm initial length offsets (kb), Karimian-style arm specificity
# ---------------------------------------------------------------------------

def chromosome_arm_offsets_kb() -> list[float]:
    """92 diploid ends. Indices 32/33 ~ 17p homologs; 40/41 ~ 21q homologs."""
    rng = random.Random(17021)
    offsets = []
    for i in range(N_CHROMOSOME_ENDS):
        base = 9.4 + 1.6 * math.sin(0.37 * i) + 0.50 * math.cos(0.91 * i)
        offsets.append(base + rng.uniform(-0.22, 0.22))
    # Chronically short arms
    offsets[32] = 6.35  # 17p maternal
    offsets[33] = 6.48  # 17p paternal
    offsets[40] = 6.22  # 21q maternal
    offsets[41] = 6.40  # 21q paternal
    return offsets


ARM_OFFSETS_KB = chromosome_arm_offsets_kb()


# ---------------------------------------------------------------------------
# Protocol dataclass + builtins
# ---------------------------------------------------------------------------

@dataclass
class TelomereProtocol:
    """Open perturbation protocol for the interactive telomere lab."""

    name: str
    module: str
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def _builtin_protocols() -> dict[str, TelomereProtocol]:
    return {
        "wildtype_aging": TelomereProtocol(
            name="wildtype_aging",
            module="cohort",
            params={
                "n_cells": 80,
                "n_divisions": 25,
                "ros": 1.0,
                "rtel1": 1.0,
                "telomerase": 0.18,
                "gating_steepness": 1.6,
                "tert_mode": "wildtype",
            },
            notes="Basal stem-cell aging with wild-type telomerase gating.",
        ),
        "pulsed_modrna_tert": TelomereProtocol(
            name="pulsed_modrna_tert",
            module="stc",
            params={"arm": "Pulsed_modRNA", "shock_kb": 0.8},
            notes="Transient modRNA TERT pulses; preserves length dispersion.",
        ),
        "continuous_tert_oncogenic": TelomereProtocol(
            name="continuous_tert_oncogenic",
            module="stc",
            params={"arm": "Continuous_TERT", "shock_kb": 0.8},
            notes="Continuous TERT raises mean length and oncogenic hazard.",
        ),
        "papd5i_plus_splice_aso": TelomereProtocol(
            name="papd5i_plus_splice_aso",
            module="biogenesis",
            params={"genotype_id": "G_PAPD5_HIGH", "drug": "combo"},
            notes="PAPD5 inhibitor plus minus-beta splice ASO.",
        ),
        "shortest_end_gated_stc": TelomereProtocol(
            name="shortest_end_gated_stc",
            module="stc",
            params={"arm": "Clamped_ShortestEnd_TERT", "shock_kb": 1.45},
            notes="Novel theory: variance-crushing shortest-end clamp + acute shock.",
        ),
        "tert_y707_shuttle_stress": TelomereProtocol(
            name="tert_y707_shuttle_stress",
            module="shuttle",
            params={"stress": 1.6, "src_inhibitor": True, "mitoq": False},
            notes="Novel theory: nucleo-mitochondrial TERT(Y707) shuttle tipping.",
        ),
        "cst_pola_deceptive_senescence": TelomereProtocol(
            name="cst_pola_deceptive_senescence",
            module="cst",
            params={"cst_activity": 0.22, "pola_activity": 0.25, "tert_oe": True},
            notes="CST/Pol-alpha fill-in failure with long G-strand and ATR senescence.",
        ),
        "alt_pold3_crisis_escape": TelomereProtocol(
            name="alt_pold3_crisis_escape",
            module="m2",
            params={
                "p53_rb_deficient": True,
                "atrx_loss": True,
                "tert_promoter": 0.05,
                "terti": True,
                "pold3_kd": False,
            },
            notes="ATRX-null M2 crisis with TERTi driving ALT-switch resistance.",
        ),
        "germline_meiosis_2c_reset": TelomereProtocol(
            name="germline_meiosis_2c_reset",
            module="germline",
            params={
                "paternal_age": 46.0,
                "maternal_age": 42.0,
                "zscan4": 1.0,
                "terb1": 1.0,
                "n_embryos": 80,
            },
            notes="Meiotic bouquet pairing, 2C/ZSCAN4 embryonic reset, and parental-age telomere effects.",
        ),
        "terra_rloop_sirt6_chromatin": TelomereProtocol(
            name="terra_rloop_sirt6_chromatin",
            module="terra",
            params={
                "dnmt3b": 0.15,
                "sirt6": 1.0,
                "rnaseh1": 1.8,
                "tert_pos": True,
                "atrx_loss": False,
                "s_phase_frac": 0.32,
            },
            notes="TERRA/R-loop bifurcation across TERT+ versus ATRX-null ALT backgrounds.",
        ),
        "tpe_old_looping": TelomereProtocol(
            name="tpe_old_looping",
            module="tpe_old",
            params={"mean_tl_kb": 7.4, "n_ends": 92},
            notes="Pre-senescent TPE-OLD 3D loop uncoupling before M1 DNA-damage signalling.",
        ),
        "end_processing_nhej_fusions": TelomereProtocol(
            name="end_processing_nhej_fusions",
            module="nhej",
            params={
                "trf2": 0.18,
                "pot1": 1.0,
                "apollo": 1.0,
                "exo1": 1.0,
                "p53bp1": 1.0,
                "lig4": 1.0,
                "polq": 1.0,
                "n_metaphases": 40,
            },
            notes="Leading/lagging end processing versus TRF2 c-NHEJ and POT1 alt-NHEJ fusions.",
        ),
        "tzap_trimming_cgas_sting": TelomereProtocol(
            name="tzap_trimming_cgas_sting",
            module="tzap",
            params={"tert_dose": 4.0, "tzap": 1.0, "n_cells": 80},
            notes="TZAP/ZBTB48 trimming, t-circle flux, and the cGAS-STING inflammatory cliff.",
        ),
        "lmna_progerin_percolation": TelomereProtocol(
            name="lmna_progerin_percolation",
            module="progerin",
            params={
                "progerin_frac": 0.42,
                "tert_pulse": "late",
                "lonafarnib": False,
                "n_cells": 80,
            },
            notes="LMNA/progerin 3D telomere-cluster percolation and late TERT rescue failure.",
        ),
    }


def list_builtin_protocols() -> list[str]:
    return list(_builtin_protocols().keys())


def get_builtin_protocol(name: str) -> TelomereProtocol:
    protos = _builtin_protocols()
    if name not in protos:
        raise KeyError(f"Unknown telomere protocol '{name}'. Available: {list(protos)}")
    return protos[name]


# ---------------------------------------------------------------------------
# 1. Origin & RNP biogenesis
# ---------------------------------------------------------------------------

# Canonical genotype library used by the engine and the extreme builder.
BIOGENESIS_GENOTYPES: dict[str, dict[str, float]] = {
    # Training panel (6)
    "G01_WT": {
        "promoter": 0.0,  # 0=WT, 1=C228T/C250T
        "f_abp": 0.62,
        "f_mb": 0.28,
        "f_ma": 0.10,
        "terc_tx": 1.00,
        "parn": 1.00,
        "papd5": 1.00,
        "dkc1": 1.00,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "G02_C228T": {
        "promoter": 1.0,
        "f_abp": 0.60,
        "f_mb": 0.30,
        "f_ma": 0.10,
        "terc_tx": 1.00,
        "parn": 1.00,
        "papd5": 1.05,
        "dkc1": 1.00,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "G03_PAPD5_HIGH": {
        "promoter": 0.0,
        "f_abp": 0.58,
        "f_mb": 0.32,
        "f_ma": 0.10,
        "terc_tx": 0.95,
        "parn": 0.72,
        "papd5": 1.85,
        "dkc1": 1.00,
        "tcab1": 0.95,
        "hsp90": 1.00,
    },
    "G04_MINUS_BETA_HIGH": {
        "promoter": 0.0,
        "f_abp": 0.38,
        "f_mb": 0.52,
        "f_ma": 0.10,
        "terc_tx": 1.05,
        "parn": 1.00,
        "papd5": 1.00,
        "dkc1": 1.00,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "G05_MINUS_ALPHA_DN": {
        "promoter": 0.0,
        "f_abp": 0.36,
        "f_mb": 0.16,
        "f_ma": 0.48,
        "terc_tx": 0.88,
        "parn": 1.00,
        "papd5": 0.95,
        "dkc1": 1.00,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "G06_DKC1_LOW": {
        "promoter": 1.0,
        "f_abp": 0.70,
        "f_mb": 0.20,
        "f_ma": 0.10,
        "terc_tx": 1.25,
        "parn": 1.20,
        "papd5": 0.70,
        "dkc1": 0.16,
        "tcab1": 0.90,
        "hsp90": 0.95,
    },
    # Held-out test genotypes (4)
    "T01_COMBO_SYNERGY": {
        # PAPD5-high AND minus-beta-high: combo is super-additive
        "promoter": 0.0,
        "f_abp": 0.36,
        "f_mb": 0.54,
        "f_ma": 0.10,
        "terc_tx": 0.92,
        "parn": 0.70,
        "papd5": 1.90,
        "dkc1": 1.00,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "T02_MINUS_ALPHA_CAP": {
        # Dominant-negative minus-alpha caps rescue even with combo
        "promoter": 1.0,
        "f_abp": 0.40,
        "f_mb": 0.16,
        "f_ma": 0.44,
        "terc_tx": 1.55,
        "parn": 1.05,
        "papd5": 1.05,
        "dkc1": 1.00,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "T03_C250T_PAPD5": {
        "promoter": 1.0,
        "f_abp": 0.55,
        "f_mb": 0.34,
        "f_ma": 0.11,
        "terc_tx": 0.98,
        "parn": 0.78,
        "papd5": 1.70,
        "dkc1": 0.92,
        "tcab1": 1.00,
        "hsp90": 1.00,
    },
    "T04_TCAB1_PARTIAL": {
        "promoter": 0.0,
        "f_abp": 0.60,
        "f_mb": 0.30,
        "f_ma": 0.10,
        "terc_tx": 1.02,
        "parn": 1.00,
        "papd5": 1.10,
        "dkc1": 0.90,
        "tcab1": 0.20,
        "hsp90": 0.95,
    },
}

BIOGENESIS_DRUGS = ("vehicle", "PAPD5i", "minus_beta_ASO", "combo")

# Biogenesis kinetic constants (molecules / relative units)
_TX_BASAL = 95.0
_PROMOTER_GAIN = 2.35
_ASO_KD = 0.82
_PAPD5I_RESIDUAL = 0.18
_PAPD5_WEIGHT = 1.15
_SEQ_K = 0.78  # minus-alpha TERC sequestration
_RNP_CAP = 300.0
_ELONG_PER_RNP = 0.085  # nt/s per active RNP, scaled later


def _splice_after_drug(f_abp: float, f_mb: float, f_ma: float, drug: str) -> tuple[float, float, float]:
    if drug in {"minus_beta_ASO", "combo"}:
        knocked = f_mb * _ASO_KD
        f_mb = f_mb - knocked
        # ASO redirects minus-beta toward full-length; a minority leaks to minus-alpha
        leak = 0.18 * (f_ma / max(1e-9, f_abp + f_ma))
        f_abp += knocked * (1.0 - leak)
        f_ma += knocked * leak
    total = f_abp + f_mb + f_ma
    return f_abp / total, f_mb / total, f_ma / total


def simulate_biogenesis(
    genotype: Mapping[str, float] | str,
    drug: str = "vehicle",
    seed: int = 42,
    noise: float = 0.0,
) -> dict[str, float]:
    """TERT transcription x splicing x TERC maturation x H/ACA assembly.

    Returns molecule counts and elongation rate. ``minus-alpha`` is a
    competitive dominant-negative that binds TERC without catalysis.
    """
    rng = random.Random(seed)
    g = BIOGENESIS_GENOTYPES[genotype] if isinstance(genotype, str) else dict(genotype)
    drug = str(drug)

    tx = _TX_BASAL * (_PROMOTER_GAIN if g.get("promoter", 0.0) >= 0.5 else 1.0)
    f_abp, f_mb, f_ma = _splice_after_drug(g["f_abp"], g["f_mb"], g["f_ma"], drug)

    active_tert = tx * f_abp
    sink_tert = tx * f_mb
    dn_tert = tx * f_ma

    papd5_eff = g["papd5"] * (_PAPD5I_RESIDUAL if drug in {"PAPD5i", "combo"} else 1.0)
    terc_mature = (
        118.0
        * g["terc_tx"]
        * g["parn"]
        / (g["parn"] + _PAPD5_WEIGHT * papd5_eff)
    )

    terc_free = max(0.0, terc_mature - _SEQ_K * dn_tert)
    dkc1_cap = 210.0 * g["dkc1"]
    tcab1_cap = 195.0 * g["tcab1"]
    hsp90_cap = 240.0 * g["hsp90"]

    assembled = min(active_tert, terc_free, dkc1_cap, tcab1_cap, hsp90_cap)
    rnp = _clamp(assembled * 0.92, 0.0, _RNP_CAP)
    elong = rnp * _ELONG_PER_RNP

    if noise > 0.0:
        rnp = max(0.0, rnp + rng.gauss(0.0, noise * max(4.0, rnp)))
        terc_mature = max(0.0, terc_mature + rng.gauss(0.0, noise * max(3.0, terc_mature)))
        tx_obs = max(0.0, tx + rng.gauss(0.0, noise * tx))
        elong = max(0.0, elong + rng.gauss(0.0, noise * max(0.2, elong)))
        f_mb_obs = _clamp(f_mb + rng.gauss(0.0, noise * 0.15), 0.0, 1.0)
    else:
        tx_obs = tx
        f_mb_obs = f_mb

    # Limiting mechanism (stoichiometric argmin, with DN flag)
    caps = {
        "tert_active": active_tert,
        "terc_free": terc_free,
        "dkc1": dkc1_cap,
        "tcab1": tcab1_cap,
        "hsp90": hsp90_cap,
    }
    limiting = min(caps, key=caps.get)
    if f_ma >= 0.32 and terc_free < active_tert * 0.85:
        limiting_label = "minus_alpha_dominant_negative"
    elif limiting == "terc_free" and papd5_eff > 1.25:
        limiting_label = "papd5_terc_decay"
    elif limiting == "tert_active" and f_mb >= 0.40:
        limiting_label = "minus_beta_splice_sink"
    elif limiting in {"dkc1", "tcab1", "hsp90"}:
        limiting_label = "haca_assembly_bottleneck"
    elif g.get("promoter", 0.0) >= 0.5 and limiting == "tert_active":
        limiting_label = "tert_transcription_limited"
    else:
        limiting_label = {
            "tert_active": "tert_splice_or_transcription",
            "terc_free": "terc_availability",
            "dkc1": "haca_assembly_bottleneck",
            "tcab1": "haca_assembly_bottleneck",
            "hsp90": "haca_assembly_bottleneck",
        }[limiting]

    return {
        "tert_mrna": tx_obs,
        "f_abp": f_abp,
        "f_mb": f_mb_obs,
        "f_ma": f_ma,
        "active_tert": active_tert,
        "sink_tert": sink_tert,
        "dn_tert": dn_tert,
        "terc_mature": terc_mature,
        "terc_free": terc_free,
        "dkc1_cap": dkc1_cap,
        "tcab1_cap": tcab1_cap,
        "active_rnp": rnp,
        "elongation_rate": elong,
        "limiting_label": limiting_label,
        "papd5_eff": papd5_eff,
    }


# ---------------------------------------------------------------------------
# 2. Single-molecule repeat-addition processivity
# ---------------------------------------------------------------------------

RAP_CONDITIONS: dict[str, dict[str, float]] = {
    "bare_TERT": {
        "pot1_tpp1": 0.0,
        "cst": 0.0,
        "oxo": 0.0,
        "mth1": 1.0,
    },
    "POT1_TPP1": {
        "pot1_tpp1": 1.0,
        "cst": 0.0,
        "oxo": 0.0,
        "mth1": 1.0,
    },
    "POT1_TPP1_CST": {
        "pot1_tpp1": 1.0,
        "cst": 1.0,
        "oxo": 0.0,
        "mth1": 1.0,
    },
    "oxo_1x": {
        "pot1_tpp1": 0.0,
        "cst": 0.0,
        "oxo": 1.0,
        "mth1": 0.15,
    },
    "oxo_MTH1": {
        "pot1_tpp1": 0.0,
        "cst": 0.0,
        "oxo": 1.0,
        "mth1": 1.0,
    },
    # OOD combo (not in training histograms)
    "OOD_combo": {
        "pot1_tpp1": 1.0,
        "cst": 1.0,
        "oxo": 2.0,
        "mth1": 0.45,
    },
}

_K_TRANS_BASAL = 1.18
_K_OFF_BASAL = 0.30
_POT1_KOFF = 0.34
_POT1_KTRANS = 1.42
_CST_N = 9.0
_CST_STEEP = 2.05
_CST_AMP = 1.55
_K_OXO = 0.38


def _rap_hazards(n: int, cond: Mapping[str, float]) -> tuple[float, float, float, float]:
    k_trans = _K_TRANS_BASAL * (1.0 + (_POT1_KTRANS - 1.0) * cond["pot1_tpp1"])
    k_off = _K_OFF_BASAL * (1.0 - (1.0 - _POT1_KOFF) * cond["pot1_tpp1"])
    h_cst = 0.0
    if cond["cst"] > 0.0:
        h_cst = cond["cst"] * _CST_AMP * _sigmoid(_CST_STEEP * (n - _CST_N))
    sanit = _clamp(cond["mth1"], 0.0, 1.0)
    h_oxo = cond["oxo"] * _K_OXO * (1.0 - 0.82 * sanit)
    return k_trans, k_off, h_cst, h_oxo


def rap_repeat_distribution(cond: Mapping[str, float] | str, n_max: int = 25) -> list[float]:
    """Exact Markov RAP distribution over n = 0..n_max added hexamers."""
    c = RAP_CONDITIONS[cond] if isinstance(cond, str) else dict(cond)
    p_reach = 1.0
    dist = [0.0] * (n_max + 1)
    for n in range(n_max + 1):
        k_trans, k_off, h_cst, h_oxo = _rap_hazards(n, c)
        denom = k_trans + k_off + h_cst + h_oxo
        p_ext = k_trans / denom if denom > 0.0 else 0.0
        if n == n_max:
            dist[n] = p_reach
            break
        dist[n] = p_reach * (1.0 - p_ext)
        p_reach *= p_ext
    mass = sum(dist)
    return [p / mass for p in dist]


def simulate_single_molecule_rap(
    condition: Mapping[str, float] | str = "bare_TERT",
    n_molecules: int = 4000,
    seed: int = 42,
    n_max: int = 25,
) -> dict[str, Any]:
    """Exact RAP distribution plus a multinomial single-molecule histogram."""
    rng = random.Random(seed)
    dist = rap_repeat_distribution(condition, n_max=n_max)
    counts = _multinomial(rng, n_molecules, dist)
    ns = list(range(n_max + 1))
    mean_n = sum(n * p for n, p in zip(ns, dist))
    # p90 from exact CDF
    cdf = 0.0
    p90 = float(n_max)
    for n, p in zip(ns, dist):
        cdf += p
        if cdf >= 0.90:
            p90 = float(n)
            break
    stall_le3 = sum(dist[:4])
    return {
        "distribution": dist,
        "counts": counts,
        "n_molecules": n_molecules,
        "mean_repeats": mean_n,
        "p90_repeats": p90,
        "frac_stall_le3": stall_le3,
        "condition": condition if isinstance(condition, str) else dict(condition),
    }


# ---------------------------------------------------------------------------
# 3. 92-end stochastic cohort
# ---------------------------------------------------------------------------

def _init_cell_ends(rng: random.Random, mean_shift: float = 0.0, clamp: bool = False) -> list[float]:
    ends = []
    for off in ARM_OFFSETS_KB:
        if clamp:
            # Variance-crushing shortest-end clamp around 4.8-5.5 kb
            L = 4.82 + rng.uniform(-0.14, 0.14)
        else:
            L = off + mean_shift + rng.gauss(0.0, 0.22)
        ends.append(max(2.4, L))
    return ends


def _extension_prob(length_kb: float, telomerase: float, gating_steepness: float, l_gate: float = 6.4) -> float:
    if telomerase <= 0.0:
        return 0.0
    # Shelterin protein-counting: shorter ends more likely to be extended
    return _clamp(telomerase * _sigmoid(gating_steepness * (l_gate - length_kb)), 0.0, 0.95)


def _divide_cell(
    ends: list[float],
    rng: random.Random,
    *,
    ros: float,
    rtel1: float,
    telomerase: float,
    gating_steepness: float,
    extension_kb: float,
    det_loss_kb: float,
) -> list[float]:
    new = []
    # Deterministic C-strand / end-replication loss
    for L in ends:
        new.append(L - det_loss_kb)
    # Compound Poisson-exponential sudden deletion bursts
    rtel1_def = max(0.0, 1.15 - rtel1)
    lam = 0.018 * ros + 0.11 * rtel1_def * (0.50 + 0.50 * ros)
    n_bursts = _poisson(rng, lam)
    burst_mean = 0.14 + 0.09 * ros + 0.16 * rtel1_def
    for _ in range(n_bursts):
        # Preferentially hit already-short or random ends (8-oxo-G / T-loop excision)
        if rng.random() < 0.55:
            idx = min(range(N_CHROMOSOME_ENDS), key=lambda i: new[i] + rng.random() * 0.15)
        else:
            idx = rng.randrange(N_CHROMOSOME_ENDS)
        new[idx] -= _expovariate(rng, burst_mean)
    # Telomerase extension
    for i, L in enumerate(new):
        if rng.random() < _extension_prob(L, telomerase, gating_steepness):
            new[i] = L + extension_kb * (0.75 + 0.5 * rng.random())
        new[i] = max(0.4, new[i])
    return new


def simulate_92end_cohort(
    n_cells: int = 200,
    n_divisions: int = 15,
    seed: int = 42,
    ros: float = 1.0,
    rtel1: float = 1.0,
    telomerase: float = 0.22,
    gating_steepness: float = 1.6,
    extension_kb: float = 0.11,
    det_loss_kb: float = 0.046,
    acute_shock_kb: float = 0.0,
    clamp_ends: bool = False,
    record_every: int | None = None,
    l_crit: float = L_CRIT_KB,
) -> dict[str, Any]:
    """Diploid 92-end cohort. M1 uses min(92 ends) < L_crit, not the mean."""
    rng = random.Random(seed)
    cells = [_init_cell_ends(rng, clamp=clamp_ends) for _ in range(n_cells)]
    history: list[dict[str, Any]] = []

    def snapshot(pd: int) -> dict[str, Any]:
        means = [_mean(c) for c in cells]
        mins = [min(c) for c in cells]
        p05s = [_percentile(c, 5.0) for c in cells]
        m1 = sum(1 for m in mins if m < l_crit) / n_cells
        return {
            "pd": pd,
            "bulk_mean_kb": _mean(means),
            "mean_min_kb": _mean(mins),
            "p05_shortest_arm_kb": _percentile(mins, 5.0),
            "mean_p05_kb": _mean(p05s),
            "sd_mean_kb": _stdev(means),
            "m1_fraction": m1,
            "cell_means": means,
            "cell_mins": mins,
            "ends": [list(c) for c in cells],
        }

    history.append(snapshot(0))
    for d in range(1, n_divisions + 1):
        cells = [
            _divide_cell(
                c,
                rng,
                ros=ros,
                rtel1=rtel1,
                telomerase=telomerase,
                gating_steepness=gating_steepness,
                extension_kb=extension_kb,
                det_loss_kb=det_loss_kb,
            )
            for c in cells
        ]
        if acute_shock_kb > 0.0 and d == n_divisions:
            cells = [[max(0.4, L - acute_shock_kb) for L in c] for c in cells]
        if record_every and (d % record_every == 0 or d == n_divisions):
            history.append(snapshot(d))
    final = snapshot(n_divisions) if (not record_every or history[-1]["pd"] != n_divisions) else history[-1]
    # Mean-LTL naive senescence: cells whose MEAN < l_crit
    naive_m1 = sum(1 for m in final["cell_means"] if m < l_crit) / n_cells
    underest = (naive_m1 + 1e-6) / (final["m1_fraction"] + 1e-6)
    return {
        "n_cells": n_cells,
        "n_divisions": n_divisions,
        "final": {k: v for k, v in final.items() if k != "ends"},
        "history": [{k: v for k, v in h.items() if k != "ends"} for h in history],
        "ends_final": final["ends"],
        "ends_history_pd": history,
        "naive_mean_m1_fraction": naive_m1,
        "mean_ltl_underestimation_ratio": underest,
        "l_crit": l_crit,
    }


# ---------------------------------------------------------------------------
# 4. STC / tissue survival under acute shock
# ---------------------------------------------------------------------------

STC_ARMS = ("Control", "Continuous_TERT", "Pulsed_modRNA", "Clamped_ShortestEnd_TERT")


def _arm_telomerase_profile(arm: str) -> dict[str, float]:
    if arm == "Control":
        return {"telomerase": 0.28, "gating": 1.7, "ext": 0.10, "clamp": 0.0, "onco": 0.04, "pulse": 0.0}
    if arm == "Continuous_TERT":
        return {"telomerase": 0.78, "gating": 0.65, "ext": 0.15, "clamp": 0.0, "onco": 0.28, "pulse": 0.0}
    if arm == "Pulsed_modRNA":
        return {"telomerase": 0.42, "gating": 2.0, "ext": 0.12, "clamp": 0.0, "onco": 0.07, "pulse": 1.0}
    if arm == "Clamped_ShortestEnd_TERT":
        return {"telomerase": 0.90, "gating": 7.0, "ext": 0.07, "clamp": 1.0, "onco": 0.11, "pulse": 0.0}
    raise KeyError(arm)


def simulate_stc_tissue(
    arm: str = "Control",
    shock_kb: float = 0.0,
    n_cells: int = 120,
    n_divisions: int = 18,
    seed: int = 42,
    ros: float = 1.05,
) -> dict[str, Any]:
    """Tissue survival after homeostasis divisions + optional acute inflammatory shock."""
    prof = _arm_telomerase_profile(arm)
    arm_salt = {"Control": 11, "Continuous_TERT": 29, "Pulsed_modRNA": 47, "Clamped_ShortestEnd_TERT": 83}.get(arm, 13)
    rng_seed = seed + arm_salt
    cohort = simulate_92end_cohort(
        n_cells=n_cells,
        n_divisions=n_divisions,
        seed=rng_seed,
        ros=ros,
        rtel1=1.0,
        telomerase=prof["telomerase"],
        gating_steepness=prof["gating"],
        extension_kb=prof["ext"],
        det_loss_kb=0.044,
        acute_shock_kb=0.0,
        clamp_ends=bool(prof["clamp"]),
        record_every=None,
    )
    ends = cohort["ends_final"]
    # Pulsed modRNA: partial restoration of short ends without crushing variance
    if prof["pulse"] > 0.0:
        restored = []
        rng = random.Random(rng_seed + 99)
        for cell in ends:
            new = []
            for L in cell:
                if L < 6.2 and rng.random() < 0.55:
                    new.append(L + 0.35)
                else:
                    new.append(L)
            restored.append(new)
        ends = restored
    # Clamp maintenance: pull ends toward 5.15 after homeostasis
    if prof["clamp"] > 0.0:
        clamped = []
        rng = random.Random(rng_seed + 7)
        for cell in ends:
            clamped.append([4.82 + rng.uniform(-0.12, 0.12) for _ in cell])
        ends = clamped

    if shock_kb > 0.0:
        ends = [[max(0.35, L - shock_kb) for L in cell] for cell in ends]

    mins = [min(c) for c in ends]
    means = [_mean(c) for c in ends]
    sds = [_stdev(c) for c in ends]
    survival = sum(1 for m in mins if m >= L_CRIT_KB) / n_cells
    disp = _mean(sds)
    onco = prof["onco"]
    healthy_years = 40.0 * survival * (1.0 - onco)
    return {
        "arm": arm,
        "shock_kb": shock_kb,
        "survival": survival,
        "m1_fraction": 1.0 - survival,
        "bulk_mean_kb": _mean(means),
        "mean_min_kb": _mean(mins),
        "length_dispersion_kb": disp,
        "oncogenic_hazard": onco,
        "healthy_tissue_years": healthy_years,
        "n_cells": n_cells,
    }


def stc_survival_curve(
    arm: str,
    shocks: Sequence[float],
    seed: int = 42,
    n_cells: int = 120,
) -> list[dict[str, float]]:
    rows = []
    for s in shocks:
        out = simulate_stc_tissue(arm=arm, shock_kb=float(s), n_cells=n_cells, seed=seed)
        rows.append(
            {
                "shock_kb": float(s),
                "survival": out["survival"],
                "healthy_tissue_years": out["healthy_tissue_years"],
                "dispersion_kb": out["length_dispersion_kb"],
                "oncogenic_hazard": out["oncogenic_hazard"],
            }
        )
    return rows


def infer_stc_cliff(arm: str = "Clamped_ShortestEnd_TERT", seed: int = 42) -> float:
    """Smallest shock (kb) at which clamped-arm survival drops below 0.50."""
    grid = [i * 0.05 for i in range(0, 45)]
    prev = 1.0
    for s in grid:
        surv = simulate_stc_tissue(arm=arm, shock_kb=s, seed=seed, n_cells=100)["survival"]
        if prev >= 0.50 > surv or surv < 0.50:
            return round(s, 2)
        prev = surv
    return 2.20


# ---------------------------------------------------------------------------
# 5. Nucleo-mitochondrial TERT(Y707) shuttle
# ---------------------------------------------------------------------------

def _frac_mito(stress: float, src_inhibitor: bool) -> float:
    if src_inhibitor:
        return 0.03
    # Hill export under oxidative stress; high S starves the nuclear pool
    return 0.05 + 0.88 * (stress ** 2.6) / (1.00 ** 2.6 + stress ** 2.6)


def simulate_tert_shuttle(
    stress: float = 1.0,
    src_inhibitor: bool = False,
    mitoq: bool = False,
    seed: int = 42,
    noise: float = 0.0,
    n_steps: int = 24,
) -> dict[str, Any]:
    """Two-compartment TERT shuttle with p53-PGC-1a-mtROS feedback.

    Src inhibition is harmful at moderate stress (unbuffered mtROS) and
    protective above S_flip (prevents nuclear TERT starvation).
    """
    rng = random.Random(seed)
    total_tert = 180.0
    shortest = 5.6
    mtros = 0.35 + 0.25 * stress
    traj = []
    for t in range(n_steps):
        fm = _frac_mito(stress, src_inhibitor)
        mito = total_tert * fm
        nuclear = total_tert * (1.0 - fm)
        # mito TERT suppresses mtROS; suppression saturates
        suppress = 1.0 / (1.0 + 0.045 * mito)
        p53 = _sigmoid(2.8 * (4.6 - shortest))
        pgc = 1.0 / (1.0 + 1.2 * p53)
        feedback = 1.0 + 0.70 * (1.0 - pgc)
        mtros = (0.18 + 0.48 * stress) * suppress * feedback
        if mitoq:
            mtros *= 0.55
        oxo_breaks = mtros * (0.85 + 0.12 * stress)
        # Nuclear maintenance collapses when export starves the nuclear pool.
        # 8-oxo shatter saturates, so unbuffered mtROS hurts most at moderate S.
        nf = nuclear / total_tert
        repair = 0.072 * (1.0 - math.exp(-5.2 * nf))
        shatter = 0.115 * oxo_breaks / (0.32 + oxo_breaks)
        crisis = 0.0
        if nf < 0.30:
            crisis = 0.055 * (0.30 - nf) / 0.30
        shortest = shortest + repair - shatter - crisis - 0.006
        shortest = _clamp(shortest, 2.2, 8.5)
        traj.append(
            {
                "t": t,
                "nuclear_tert": nuclear,
                "mito_tert": mito,
                "mtros": mtros,
                "oxo_breaks": oxo_breaks,
                "shortest_kb": shortest,
            }
        )

    last = traj[-1]
    retention = last["shortest_kb"]
    if noise > 0.0:
        last = dict(last)
        last["nuclear_tert"] = max(0.0, last["nuclear_tert"] + rng.gauss(0.0, noise * 8.0))
        last["mito_tert"] = max(0.0, last["mito_tert"] + rng.gauss(0.0, noise * 6.0))
        last["mtros"] = max(0.0, last["mtros"] + rng.gauss(0.0, noise * 0.08))
        last["oxo_breaks"] = max(0.0, last["oxo_breaks"] + rng.gauss(0.0, noise * 0.06))
        retention = max(2.0, retention + rng.gauss(0.0, noise * 0.12))

    return {
        "stress": stress,
        "src_inhibitor": src_inhibitor,
        "mitoq": mitoq,
        "frac_mito": _frac_mito(stress, src_inhibitor),
        "nuclear_tert": last["nuclear_tert"],
        "mito_tert": last["mito_tert"],
        "mtros": last["mtros"],
        "oxo_breaks": last["oxo_breaks"],
        "shortest_retention_kb": retention,
        "trajectory": traj,
    }


def shuttle_retention_delta(stress: float, seed: int = 42) -> float:
    """Src-i minus vehicle shortest-end retention (negative = Src-i harmful)."""
    veh = simulate_tert_shuttle(stress=stress, src_inhibitor=False, seed=seed)
    inh = simulate_tert_shuttle(stress=stress, src_inhibitor=True, seed=seed)
    return inh["shortest_retention_kb"] - veh["shortest_retention_kb"]


def find_s_flip(seed: int = 42, lo: float = 0.2, hi: float = 2.4) -> float:
    """Oxidative stress at which Src-inhibition retention delta crosses zero."""
    # Coarse then bisection
    grid = [lo + i * 0.05 for i in range(int((hi - lo) / 0.05) + 1)]
    prev_s, prev_d = grid[0], shuttle_retention_delta(grid[0], seed=seed)
    for s in grid[1:]:
        d = shuttle_retention_delta(s, seed=seed)
        if prev_d < 0.0 <= d or prev_d > 0.0 >= d:
            a, b = prev_s, s
            for _ in range(18):
                mid = 0.5 * (a + b)
                dm = shuttle_retention_delta(mid, seed=seed)
                if (dm >= 0.0) == (d >= 0.0):
                    b = mid
                else:
                    a = mid
            return 0.5 * (a + b)
        prev_s, prev_d = s, d
    return float("nan")


# ---------------------------------------------------------------------------
# 6. CST-Pol alpha C-strand fill-in
# ---------------------------------------------------------------------------

CST_MECHANISMS = (
    "short_end_ATM",
    "trf2_deprotection_ATM",
    "cst_pola_overhang_ATR",
    "alt_bir_escape",
    "healthy_cycling",
)

# 12 anonymized perturbations
CST_PANEL: dict[str, dict[str, Any]] = {
    "P01": {"mech": "healthy_cycling", "tert": 1.0, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P02": {"mech": "short_end_ATM", "tert": 0.15, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 1.0},
    "P03": {"mech": "trf2_deprotection_ATM", "tert": 1.0, "cst": 1.0, "pola": 1.0, "trf2": 0.12, "alt": 0.0, "short": 0.0},
    "P04": {"mech": "cst_pola_overhang_ATR", "tert": 1.0, "cst": 0.18, "pola": 0.22, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P05": {"mech": "alt_bir_escape", "tert": 0.08, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 1.0, "short": 0.2},
    "P06": {"mech": "healthy_cycling", "tert": 1.15, "cst": 1.05, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P07": {"mech": "cst_pola_overhang_ATR", "tert": 2.4, "cst": 0.16, "pola": 0.20, "trf2": 1.0, "alt": 0.0, "short": 0.0},  # TERT-OE aggravation
    "P08": {"mech": "short_end_ATM", "tert": 0.10, "cst": 0.90, "pola": 0.95, "trf2": 1.0, "alt": 0.0, "short": 1.0},
    "P09": {"mech": "cst_pola_overhang_ATR", "tert": 1.0, "cst": 0.20, "pola": 0.28, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P10": {"mech": "trf2_deprotection_ATM", "tert": 1.3, "cst": 1.0, "pola": 1.0, "trf2": 0.18, "alt": 0.0, "short": 0.0},
    "P11": {"mech": "alt_bir_escape", "tert": 0.05, "cst": 0.95, "pola": 1.0, "trf2": 0.9, "alt": 1.0, "short": 0.15},
    "P12": {"mech": "healthy_cycling", "tert": 1.0, "cst": 0.92, "pola": 0.96, "trf2": 1.0, "alt": 0.0, "short": 0.0},  # PolA/CST rescue of P04-like
}


def simulate_cst_cstrand_overhang(
    tert_activity: float = 1.0,
    cst_activity: float = 1.0,
    pola_activity: float = 1.0,
    trf2_activity: float = 1.0,
    alt_activity: float = 0.0,
    short_end_drive: float = 0.0,
    seed: int = 42,
    noise: float = 0.0,
) -> dict[str, float]:
    """Couple G-strand extension to CST/Pol-alpha C-strand fill-in."""
    rng = random.Random(seed)
    fill = _clamp(0.55 * cst_activity + 0.45 * pola_activity, 0.02, 1.2)
    g_ext = 7.4 + 1.55 * tert_activity + 0.8 * alt_activity - 2.6 * short_end_drive
    trf_g = g_ext
    stela_p05 = trf_g - 1.7 - 1.8 * short_end_drive - 0.4 * alt_activity
    # Unfilled overhang balloons when fill-in fails; TERT-OE extends it further
    overhang = 72.0 + 390.0 * (1.0 - _clamp(fill, 0.0, 1.0)) * (0.50 + 0.50 * tert_activity)
    if trf2_activity < 0.3:
        overhang += 40.0
    p_atm = 2.0 + 18.0 * short_end_drive + 16.0 * (1.0 - trf2_activity) + 1.5 * max(0.0, 3.2 - stela_p05)
    # ATR driven by overhang, not bulk length
    p_atr = 1.5 + 0.045 * max(0.0, overhang - 120.0) + 2.0 * (1.0 - fill)
    if trf2_activity < 0.3:
        p_atm += 6.0
    c_circles = 0.4 + 11.5 * alt_activity
    sa_bgal = _clamp(0.04 + 0.035 * max(p_atm, p_atr) / 4.0 + 0.12 * short_end_drive, 0.0, 0.95)

    obs = {
        "TRF_G_kb": trf_g,
        "STELA_p05_kb": stela_p05,
        "G_overhang_nt": overhang,
        "pATM_foci": p_atm,
        "pATR_foci": p_atr,
        "C_circles": c_circles,
        "SA_bgal_frac": sa_bgal,
        "PolA_activity": pola_activity,
        "TERT_activity": tert_activity,
        "CST_activity": cst_activity,
    }
    if noise > 0.0:
        obs["TRF_G_kb"] += rng.gauss(0.0, noise * 0.18)
        obs["STELA_p05_kb"] += rng.gauss(0.0, noise * 0.15)
        obs["G_overhang_nt"] += rng.gauss(0.0, noise * 12.0)
        obs["pATM_foci"] = max(0.0, obs["pATM_foci"] + rng.gauss(0.0, noise * 1.1))
        obs["pATR_foci"] = max(0.0, obs["pATR_foci"] + rng.gauss(0.0, noise * 1.0))
        obs["C_circles"] = max(0.0, obs["C_circles"] + rng.gauss(0.0, noise * 0.4))
        obs["SA_bgal_frac"] = _clamp(obs["SA_bgal_frac"] + rng.gauss(0.0, noise * 0.03), 0.0, 1.0)
        obs["PolA_activity"] = max(0.0, obs["PolA_activity"] + rng.gauss(0.0, noise * 0.04))
        obs["TERT_activity"] = max(0.0, obs["TERT_activity"] + rng.gauss(0.0, noise * 0.05))
    return obs


def classify_cst_panel_row(row: Mapping[str, float]) -> str:
    if row["C_circles"] >= 6.0:
        return "alt_bir_escape"
    if row["TRF_G_kb"] >= 8.5 and row["pATM_foci"] < 8.0 and row["G_overhang_nt"] >= 350.0 and row["pATR_foci"] >= 8.0:
        return "cst_pola_overhang_ATR"
    if row["pATM_foci"] >= 10.0 and row["TRF_G_kb"] >= 7.0 and row["G_overhang_nt"] < 220.0:
        return "trf2_deprotection_ATM"
    if row["STELA_p05_kb"] < 3.4 and row["pATM_foci"] >= 9.0:
        return "short_end_ATM"
    if row["SA_bgal_frac"] < 0.18 and row["pATM_foci"] < 7.0 and row["pATR_foci"] < 7.0:
        return "healthy_cycling"
    # fallbacks
    if row["G_overhang_nt"] >= 300.0 and row["pATR_foci"] > row["pATM_foci"]:
        return "cst_pola_overhang_ATR"
    if row["pATM_foci"] >= 9.0:
        return "short_end_ATM" if row["TRF_G_kb"] < 7.2 else "trf2_deprotection_ATM"
    return "healthy_cycling"


# ---------------------------------------------------------------------------
# 7. M2 crisis competing risks
# ---------------------------------------------------------------------------

M2_BACKGROUNDS: dict[str, dict[str, Any]] = {
    "B1_p53RB_null": {"p53_rb": True, "atrx": False, "tert_prom": 0.08, "pold3": 1.0, "rad52": 1.0, "terti": False},
    "B2_TERT_promoter": {"p53_rb": True, "atrx": False, "tert_prom": 0.85, "pold3": 1.0, "rad52": 1.0, "terti": False},
    "B3_ATRX_null": {"p53_rb": True, "atrx": True, "tert_prom": 0.06, "pold3": 1.0, "rad52": 1.0, "terti": False},
    "B4_ATRX_POLD3hi": {"p53_rb": True, "atrx": True, "tert_prom": 0.05, "pold3": 1.25, "rad52": 1.15, "terti": False},
    "B5_TERTi": {"p53_rb": True, "atrx": False, "tert_prom": 0.80, "pold3": 1.0, "rad52": 1.0, "terti": True},
    "B6_ATRX_TERTi": {"p53_rb": True, "atrx": True, "tert_prom": 0.70, "pold3": 1.0, "rad52": 1.0, "terti": True},
    "B7_POLD3_KD": {"p53_rb": True, "atrx": True, "tert_prom": 0.06, "pold3": 0.22, "rad52": 1.0, "terti": False},
    "B8_p53_intact": {"p53_rb": False, "atrx": False, "tert_prom": 0.10, "pold3": 1.0, "rad52": 1.0, "terti": False},
}

M2_HELDOUT: dict[str, dict[str, Any]] = {
    "H1_ATRX_TERTi": {"p53_rb": True, "atrx": True, "tert_prom": 0.75, "pold3": 1.05, "rad52": 1.0, "terti": True},
    "H2_ATRX_POLD3KD": {"p53_rb": True, "atrx": True, "tert_prom": 0.07, "pold3": 0.18, "rad52": 0.9, "terti": False},
    "H3_promoter_TERTi": {"p53_rb": True, "atrx": False, "tert_prom": 0.90, "pold3": 1.0, "rad52": 1.0, "terti": True},
    "H4_ATRX_RAD52_POLD3": {"p53_rb": True, "atrx": True, "tert_prom": 0.05, "pold3": 0.30, "rad52": 0.25, "terti": False},
}


def simulate_m2_crisis_competition(
    p53_rb_deficient: bool = True,
    atrx_loss: bool = False,
    tert_promoter: float = 0.08,
    pold3: float = 1.0,
    rad52: float = 1.0,
    terti: bool = False,
    seed: int = 42,
    n_clones: int = 400,
) -> dict[str, Any]:
    """Competing-risks M2: BFB death vs TERT escape vs ALT-BIR escape."""
    rng = random.Random(seed)
    if not p53_rb_deficient:
        # Intact checkpoints: crisis rarely entered; residual death dominates
        h_death, h_tert, h_alt = 0.82, 0.10, 0.08
    else:
        h_death = 1.15
        tert_drive = 0.0 if terti else tert_promoter
        h_tert = 0.12 + 1.55 * tert_drive
        alt_base = 0.08 + (1.15 if atrx_loss else 0.0)
        # TERTi in ATRX-null background drives ALT-switch
        if terti and atrx_loss:
            alt_base += 0.85
        h_alt = alt_base * pold3 * rad52
        if atrx_loss and pold3 < 0.35:
            h_alt *= 0.35
    z = h_death + h_tert + h_alt
    p_death, p_tert, p_alt = h_death / z, h_tert / z, h_alt / z

    outcomes = []
    c_circles = []
    tvr = []
    for i in range(n_clones):
        u = rng.random()
        if u < p_death:
            fate = "death"
            c_circles.append(max(0.0, rng.gauss(0.6, 0.25)))
            tvr.append(max(0.0, rng.gauss(0.04, 0.015)))
        elif u < p_death + p_tert:
            fate = "tert_escape"
            c_circles.append(max(0.0, rng.gauss(0.8, 0.3)))
            tvr.append(max(0.0, rng.gauss(0.05, 0.02)))
        else:
            fate = "alt_escape"
            c_circles.append(max(0.0, rng.gauss(9.5, 1.4)))
            tvr.append(max(0.0, rng.gauss(0.31, 0.05)))
        outcomes.append(fate)

    n = float(n_clones)
    emp_death = outcomes.count("death") / n
    emp_tert = outcomes.count("tert_escape") / n
    emp_alt = outcomes.count("alt_escape") / n
    return {
        "P_death": p_death,
        "P_tert_escape": p_tert,
        "P_alt_escape": p_alt,
        "emp_P_death": emp_death,
        "emp_P_tert_escape": emp_tert,
        "emp_P_alt_escape": emp_alt,
        "mean_c_circles": _mean(c_circles),
        "mean_tvr": _mean(tvr),
        "n_clones": n_clones,
        "fates": outcomes,
        "c_circles": c_circles,
        "tvr": tvr,
        "hazards": {"death": h_death, "tert": h_tert, "alt": h_alt},
    }


# ---------------------------------------------------------------------------
# 8. Germline meiosis, bouquet pairing, and 2C/ZSCAN4 embryonic reset
# ---------------------------------------------------------------------------

PATERNAL_ELONG_BP_PER_YEAR = 20.0
MATERNAL_SHORTEN_BP_PER_YEAR = 12.0
ZSCAN4_RESET_KB = 0.92
ANEUPLOIDY_CLIFF_AGE = 38.0


def simulate_germline_meiosis_2c_reset(
    paternal_age: float = 32.0,
    maternal_age: float = 32.0,
    zscan4: float = 1.0,
    terb1: float = 1.0,
    sun1: float = 1.0,
    n_embryos: int = 60,
    seed: int = 42,
    return_records: bool = False,
) -> dict[str, Any]:
    """Parental-age germline telomeres, TERB1/SUN1 bouquet pairing, ZSCAN4 2C reset.

    Oocyte meiotic aneuploidy is fixed before fertilization and depends on maternal
    age and TERB1/SUN1 bouquet pairing. The post-fertilization embryonic 2C ZSCAN4
    reset changes blastocyst and offspring telomere length only.
    """
    rng = random.Random(seed)
    zscan4 = _clamp(float(zscan4), 0.0, 1.5)
    terb1 = _clamp(float(terb1), 0.0, 1.5)
    sun1 = _clamp(float(sun1), 0.0, 1.5)
    bouquet = _clamp(0.18 + 0.74 * min(terb1, sun1), 0.05, 0.98)
    pat_elong_kb = (PATERNAL_ELONG_BP_PER_YEAR * (float(paternal_age) - 30.0)) / 1000.0
    mat_short_kb = (MATERNAL_SHORTEN_BP_PER_YEAR * max(0.0, float(maternal_age) - 30.0)) / 1000.0
    reset_kb = ZSCAN4_RESET_KB * zscan4
    cliff = _sigmoid(1.15 * (float(maternal_age) - ANEUPLOIDY_CLIFF_AGE))
    # Pre-fertilization oocyte endpoint: ZSCAN4 acts later in the embryonic 2C reset.
    aneuploidy_p = _clamp(
        0.035 + 0.62 * cliff + 0.28 * (1.0 - bouquet),
        0.01,
        0.96,
    )
    records = []
    aneuploid_flags = []
    shortest = []
    offspring = []
    for i in range(int(n_embryos)):
        pair_ok = rng.random() < bouquet
        z_draw = max(0.0, rng.gauss(reset_kb, 0.08 + 0.04 * (1.0 - zscan4)))
        blast = (
            7.15
            + 0.85 * pat_elong_kb
            - 0.70 * mat_short_kb
            + z_draw
            - (0.55 if not pair_ok else 0.0)
            + rng.gauss(0.0, 0.16)
        )
        child = (
            9.55
            + pat_elong_kb
            - 0.55 * mat_short_kb
            + 0.62 * z_draw
            + rng.gauss(0.0, 0.14)
        )
        aneup = 1 if rng.random() < aneuploidy_p + (0.08 if not pair_ok else 0.0) else 0
        blast = max(2.4, blast)
        child = max(4.0, child)
        aneuploid_flags.append(aneup)
        shortest.append(blast)
        offspring.append(child)
        if return_records:
            records.append(
                {
                    "embryo_index": i,
                    "oocyte_aneuploidy": aneup,
                    "blastocyst_shortest_arm_kb": blast,
                    "offspring_leukocyte_tl_kb": child,
                }
            )
    out: dict[str, Any] = {
        "bouquet_efficiency": bouquet,
        "paternal_elongation_kb": pat_elong_kb,
        "maternal_shortening_kb": mat_short_kb,
        "zscan4_reset_kb": reset_kb,
        "aneuploidy_probability": aneuploidy_p,
        "emp_aneuploidy_fraction": _mean([float(x) for x in aneuploid_flags]),
        "mean_blastocyst_shortest_arm_kb": _mean(shortest),
        "mean_offspring_leukocyte_tl_kb": _mean(offspring),
        "n_embryos": int(n_embryos),
    }
    if return_records:
        out["records"] = records
    return out


# ---------------------------------------------------------------------------
# 9. TERRA / R-loop / SIRT6 / DNMT3B chromatin bifurcation
# ---------------------------------------------------------------------------

def simulate_terra_rloop_sirt6_chromatin(
    dnmt3b: float = 1.0,
    sirt6: float = 1.0,
    rnaseh1: float = 1.0,
    tert_pos: bool = True,
    atrx_loss: bool = False,
    s_phase_frac: float = 0.28,
    wrn: float = 1.0,
    seed: int = 42,
    n_cells: int = 80,
) -> dict[str, Any]:
    """DNMT3B-gated TERRA, R-loops, TERT+ cis-inhibition versus ATRX- ALT-BIR."""
    rng = random.Random(seed)
    dnmt3b = max(0.05, float(dnmt3b))
    sirt6 = max(0.05, float(sirt6))
    rnaseh1 = max(0.05, float(rnaseh1))
    wrn = max(0.05, float(wrn))
    s_phase = _clamp(float(s_phase_frac), 0.05, 0.85)
    terra = (1.55 - 0.78 * min(dnmt3b, 1.4)) * (0.55 + 0.90 * s_phase) / (0.55 + 0.45 * rnaseh1)
    terra = max(0.08, terra + rng.gauss(0.0, 0.03))
    rloop = max(0.04, 0.72 * terra / (0.40 + 0.60 * rnaseh1) + rng.gauss(0.0, 0.02))
    if atrx_loss:
        alt_bir = _clamp(0.10 + 0.62 * rloop * (1.15 if not tert_pos else 0.85), 0.02, 0.95)
        telomere_kb = 8.4 + 2.6 * alt_bir - 0.35 * rloop
        maintenance = alt_bir
    else:
        alt_bir = _clamp(0.03 + 0.04 * rloop, 0.01, 0.20)
        tert_drive = 1.0 if tert_pos else 0.18
        maintenance = _clamp(tert_drive * (1.05 - 0.55 * rloop), 0.05, 1.20)
        telomere_kb = 6.6 + 2.1 * maintenance
    lagging = _clamp(
        0.06 + 0.48 * (1.0 / sirt6 - 0.55) + 0.22 * rloop * (1.0 / wrn) + 0.10 * s_phase,
        0.02,
        0.92,
    )
    cells = []
    for _ in range(int(n_cells)):
        cells.append(
            {
                "terra_rna": max(0.05, terra + rng.gauss(0.0, 0.08)),
                "rloop_foci": max(0.02, rloop + rng.gauss(0.0, 0.05)),
                "telomere_fish_kb": max(2.5, telomere_kb + rng.gauss(0.0, 0.22)),
                "alt_apb_frac": _clamp(alt_bir + rng.gauss(0.0, 0.04), 0.0, 1.0),
                "lagging_fragility_frac": _clamp(lagging + rng.gauss(0.0, 0.04), 0.0, 1.0),
            }
        )
    return {
        "terra_rna": terra,
        "rloop_load": rloop,
        "alt_bir_activity": alt_bir,
        "telomerase_maintenance": maintenance if not atrx_loss else 0.12,
        "mean_telomere_kb": telomere_kb,
        "lagging_fragility": lagging,
        "s_phase_frac": s_phase,
        "atrx_loss": bool(atrx_loss),
        "tert_pos": bool(tert_pos),
        "cells": cells,
        "mean_terra_obs": _mean([c["terra_rna"] for c in cells]),
        "mean_rloop_obs": _mean([c["rloop_foci"] for c in cells]),
        "mean_fish_kb": _mean([c["telomere_fish_kb"] for c in cells]),
        "mean_apb": _mean([c["alt_apb_frac"] for c in cells]),
        "mean_lagging": _mean([c["lagging_fragility_frac"] for c in cells]),
    }


# ---------------------------------------------------------------------------
# 10. TPE-OLD long-range subtelomeric looping
# ---------------------------------------------------------------------------

L50_LOOP_KB = 7.45
M1_P21_KB = 3.45


def simulate_tpe_old_looping(
    mean_tl_kb: float = 8.0,
    n_ends: int = N_CHROMOSOME_ENDS,
    batch_shift: float = 0.0,
    leukocyte_frac: float = 0.35,
    seed: int = 42,
) -> dict[str, Any]:
    """Stochastic 92-end 5p/1p loop dissociation across the TPE-OLD window."""
    rng = random.Random(seed)
    tl = float(mean_tl_kb)
    ends = [max(2.2, rng.gauss(tl, 1.15)) for _ in range(int(n_ends))]
    loop_p = []
    for length in ends:
        p = _sigmoid(2.4 * (length - L50_LOOP_KB))
        loop_p.append(p)
    contact_5p = _mean(loop_p) + rng.gauss(0.0, 0.02) + 0.04 * float(batch_shift)
    contact_1p = 0.92 * _mean(loop_p) + rng.gauss(0.0, 0.02)
    contact_5p = _clamp(contact_5p, 0.02, 0.98)
    contact_1p = _clamp(contact_1p, 0.02, 0.98)
    # 5p TERT auto-derepression: repressed at long TL, rises as loops open, falls again in deep M1.
    window = math.exp(-0.5 * ((tl - 7.6) / 1.15) ** 2)
    tert_expr = 0.18 + 1.35 * window * (1.0 - 0.35 * contact_5p) + 0.08 * float(batch_shift)
    isg15 = 0.22 + 1.10 * (1.0 - contact_5p) + 0.18 * float(leukocyte_frac)
    dsp = 0.30 + 0.95 * (1.0 - contact_1p) - 0.10 * float(leukocyte_frac)
    p21 = _sigmoid(3.2 * (M1_P21_KB - tl))
    p16 = 0.55 * p21 + 0.08 * (1.0 - contact_5p)
    return {
        "mean_tl_kb": tl,
        "loop_contact_5p": contact_5p,
        "loop_contact_1p": contact_1p,
        "tert_expr": max(0.02, tert_expr),
        "isg15_expr": max(0.02, isg15),
        "dsp_expr": max(0.02, dsp),
        "p21_frac": _clamp(p21, 0.0, 1.0),
        "p16_frac": _clamp(p16, 0.0, 1.0),
        "uncoupled_end_frac": 1.0 - _mean(loop_p),
        "l50_loop_kb": L50_LOOP_KB,
        "ends": ends,
    }


# ---------------------------------------------------------------------------
# 11. Leading/lagging end processing and NHEJ fusion spectra
# ---------------------------------------------------------------------------

NHEJ_BACKGROUNDS: dict[str, dict[str, float]] = {
    "WT": {"trf2": 1.0, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "TRF2_KD": {"trf2": 0.16, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "POT1_KD": {"trf2": 1.0, "pot1": 0.18, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "APOLLO_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 0.08, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "EXO1_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 1.0, "exo1": 0.10, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "TP53BP1_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 0.08, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "LIG4_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 0.08, "polq": 1.0, "shieldin": 1.0},
    "POLQ_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 0.08, "shieldin": 1.0},
    "SHIELDIN_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 0.10},
    "TRF2_KD_APOLLO_KO": {"trf2": 0.16, "pot1": 1.0, "apollo": 0.08, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "POT1_KD_LIG4_KO": {"trf2": 1.0, "pot1": 0.18, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 0.08, "polq": 1.0, "shieldin": 1.0},
    "TRF2_KD_POLQ_KO": {"trf2": 0.16, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 0.08, "shieldin": 1.0},
    "APOLLO_KO_EXO1_KO": {"trf2": 1.0, "pot1": 1.0, "apollo": 0.08, "exo1": 0.10, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "POT1_KD_TP53BP1_KO": {"trf2": 1.0, "pot1": 0.18, "apollo": 1.0, "exo1": 1.0, "p53bp1": 0.08, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
}


def simulate_end_processing_and_nhej_fusions(
    trf2: float = 1.0,
    pot1: float = 1.0,
    apollo: float = 1.0,
    exo1: float = 1.0,
    p53bp1: float = 1.0,
    lig4: float = 1.0,
    polq: float = 1.0,
    shieldin: float = 1.0,
    cst: float = 1.0,
    n_metaphases: int = 36,
    seed: int = 42,
    return_records: bool = False,
) -> dict[str, Any]:
    """Apollo/Exo1 leading resection versus CST lagging fill-in; TRF2 c-NHEJ vs POT1 alt-NHEJ."""
    rng = random.Random(seed)
    trf2 = max(0.04, float(trf2))
    pot1 = max(0.04, float(pot1))
    apollo = max(0.04, float(apollo))
    exo1 = max(0.04, float(exo1))
    p53bp1 = max(0.04, float(p53bp1))
    lig4 = max(0.04, float(lig4))
    polq = max(0.04, float(polq))
    shieldin = max(0.04, float(shieldin))
    cst = max(0.04, float(cst))
    lead_unprot = _clamp((1.0 / trf2 - 0.85) * 0.55 + (1.0 / apollo - 0.7) * 0.22, 0.0, 1.4)
    lag_unprot = _clamp((1.0 / pot1 - 0.85) * 0.62 + (1.0 / cst - 0.7) * 0.18, 0.0, 1.4)
    # c-NHEJ competence collapses if TRF2 is present (ends protected) or downstream factors are lost
    cnhej = _clamp((1.15 - min(trf2, 1.15)) * min(p53bp1, 1.0) * min(shieldin, 1.0) * min(lig4, 1.0), 0.0, 1.15)
    altnhej = _clamp((1.15 - min(pot1, 1.15)) * min(polq, 1.0) * 0.95, 0.0, 1.15)
    lead_lead = 0.35 + 7.8 * cnhej * (0.55 + 0.45 * lead_unprot) + 1.1 * (1.0 - min(apollo, exo1))
    lag_lag = 0.28 + 6.4 * altnhej * (0.50 + 0.50 * lag_unprot)
    lead_lag = 0.22 + 3.6 * (0.55 * cnhej + 0.70 * altnhej)
    chromatid = 0.18 + 4.2 * cnhej + 0.6 * lead_unprot
    mh_frac = _clamp(0.08 + 0.74 * altnhej / max(altnhej + cnhej, 1e-6), 0.02, 0.95)
    records = []
    totals = {"leading_leading_fusion": 0, "lagging_lagging_fusion": 0, "leading_lagging_fusion": 0, "chromatid_fusion": 0}
    mh_obs = []
    for i in range(int(n_metaphases)):
        rec = {
            "leading_leading_fusion": _poisson(rng, lead_lead),
            "lagging_lagging_fusion": _poisson(rng, lag_lag),
            "leading_lagging_fusion": _poisson(rng, lead_lag),
            "chromatid_fusion": _poisson(rng, chromatid),
            "alt_nhej_microhomology_frac": _clamp(mh_frac + rng.gauss(0.0, 0.04), 0.0, 1.0),
        }
        for k in totals:
            totals[k] += rec[k]
        mh_obs.append(rec["alt_nhej_microhomology_frac"])
        if return_records:
            rec["metaphase_index"] = i
            records.append(rec)
    n = float(max(1, n_metaphases))
    out: dict[str, Any] = {
        "mean_leading_leading_fusion": totals["leading_leading_fusion"] / n,
        "mean_lagging_lagging_fusion": totals["lagging_lagging_fusion"] / n,
        "mean_leading_lagging_fusion": totals["leading_lagging_fusion"] / n,
        "mean_chromatid_fusion": totals["chromatid_fusion"] / n,
        "mean_alt_nhej_microhomology_frac": _mean(mh_obs),
        "cnhej_drive": cnhej,
        "altnhej_drive": altnhej,
        "n_metaphases": int(n_metaphases),
    }
    if return_records:
        out["records"] = records
    return out


# ---------------------------------------------------------------------------
# 12. TZAP/ZBTB48 trimming, t-circles, cGAS-STING cliff
# ---------------------------------------------------------------------------

L_TZAP_KB = 10.6
CGAS_TCIRCLE_THRESHOLD = 7.5


def simulate_tzap_trimming_cgas_sting(
    tert_dose: float = 1.0,
    tzap: float = 1.0,
    n_cells: int = 80,
    seed: int = 42,
    return_records: bool = False,
) -> dict[str, Any]:
    """92-end TZAP competition, t-circle excision, discontinuous cGAS-STING activation."""
    rng = random.Random(seed)
    tert_dose = max(0.05, float(tert_dose))
    tzap = max(0.0, float(tzap))
    records = []
    means = []
    p95s = []
    tcircles = []
    cgas_flags = []
    for i in range(int(n_cells)):
        ends = []
        tc = 0.0
        for _ in range(N_CHROMOSOME_ENDS):
            length = max(3.2, rng.gauss(7.4 + 1.85 * (tert_dose - 1.0), 1.05))
            if tzap > 0.05 and length > L_TZAP_KB:
                excess = length - L_TZAP_KB
                trim = min(excess, rng.expovariate(1.0 / (0.55 * tzap + 0.15)))
                # heavy-tailed sudden t-circle excision on a subset of ultra-long ends
                if rng.random() < _clamp(0.18 + 0.22 * tzap, 0.0, 0.85):
                    jump = min(length - 6.5, rng.expovariate(1.0 / 1.35))
                    trim = max(trim, jump)
                length = max(5.8, length - trim)
                tc += max(0.0, trim) / 1.6
            ends.append(length)
        mean_tl = _mean(ends)
        p95 = _percentile(ends, 95.0)
        tc_count = max(0.0, tc + rng.gauss(0.0, 0.35))
        # discontinuous inflammatory cliff; rare heavy-tailed cells can cross in training
        cgas = 1 if tc_count >= CGAS_TCIRCLE_THRESHOLD and rng.random() < 0.92 else 0
        if tc_count >= CGAS_TCIRCLE_THRESHOLD + 2.5:
            cgas = 1
        means.append(mean_tl)
        p95s.append(p95)
        tcircles.append(tc_count)
        cgas_flags.append(cgas)
        if return_records:
            records.append(
                {
                    "cell_index": i,
                    "mean_tl_kb": mean_tl,
                    "p95_tl_kb": p95,
                    "t_circle_count": tc_count,
                    "cgas_sting_active": cgas,
                }
            )
    out: dict[str, Any] = {
        "tert_dose": tert_dose,
        "tzap": tzap,
        "mean_tl_kb": _mean(means),
        "p95_tl_kb": _mean(p95s),
        "mean_t_circle_count": _mean(tcircles),
        "cgas_sting_fraction": _mean([float(x) for x in cgas_flags]),
        "l_tzap_kb": L_TZAP_KB,
        "n_cells": int(n_cells),
    }
    if return_records:
        out["records"] = records
    return out


# ---------------------------------------------------------------------------
# 13. LMNA / progerin 3D telomere-cluster percolation
# ---------------------------------------------------------------------------

PROGERIN_PC = 0.355


def simulate_lmna_progerin_percolation(
    progerin_frac: float = 0.12,
    tert_pulse: str = "none",
    lonafarnib: bool = False,
    n_cells: int = 80,
    seed: int = 42,
    return_records: bool = False,
) -> dict[str, Any]:
    """Nuclear-volume telomere tethering versus progerin percolation collapse."""
    rng = random.Random(seed)
    p = _clamp(float(progerin_frac), 0.0, 0.80)
    if lonafarnib:
        p = max(0.0, p - 0.11)
    records = []
    cluster_fracs = []
    tether_fracs = []
    tl_means = []
    rescue_flags = []
    for i in range(int(n_cells)):
        # cell-level percolation is stochastic near p_c; population occupancy jumps at p_c
        p_cell = _clamp(p + rng.gauss(0.0, 0.018), 0.0, 0.90)
        percolated = p_cell >= PROGERIN_PC
        if not percolated:
            giant = _clamp(0.07 + 0.42 * (p_cell / PROGERIN_PC) ** 2 + rng.gauss(0.0, 0.025), 0.02, 0.48)
        else:
            giant = _clamp(0.80 + 0.16 * _sigmoid(18.0 * (p_cell - PROGERIN_PC)) + rng.gauss(0.0, 0.02), 0.62, 0.99)
        tether = _clamp(0.88 - 0.72 * giant + rng.gauss(0.0, 0.025), 0.05, 0.95)
        base_tl = 6.4 + rng.gauss(0.0, 0.18)
        rescued = 0
        tl = base_tl
        if tert_pulse == "early":
            gain = 1.55 * tether if not percolated else 0.10 * tether
            tl = base_tl + gain
            rescued = 1 if (not percolated and gain > 0.70) else 0
        elif tert_pulse == "late":
            if not percolated:
                gain = 1.40 * tether
                tl = base_tl + gain
                rescued = 1 if gain > 0.70 else 0
            else:
                # abrupt failure once lamina percolation has collapsed 3D access
                gain = 0.10 * tether
                tl = base_tl + gain
                rescued = 0
        cluster_fracs.append(giant)
        tether_fracs.append(tether)
        tl_means.append(tl)
        rescue_flags.append(rescued)
        if return_records:
            records.append(
                {
                    "cell_index": i,
                    "giant_cluster_frac": giant,
                    "tethered_end_frac": tether,
                    "mean_tl_kb": tl,
                    "tert_rescued": rescued,
                }
            )
    out: dict[str, Any] = {
        "progerin_frac": float(progerin_frac),
        "effective_progerin_frac": p,
        "progerin_pc": PROGERIN_PC,
        "mean_giant_cluster_frac": _mean(cluster_fracs),
        "mean_tethered_end_frac": _mean(tether_fracs),
        "mean_tl_kb": _mean(tl_means),
        "tert_rescue_fraction": _mean([float(x) for x in rescue_flags]),
        "tert_pulse": tert_pulse,
        "lonafarnib": bool(lonafarnib),
        "n_cells": int(n_cells),
        "percolated": bool(p >= PROGERIN_PC),
    }
    if return_records:
        out["records"] = records
    return out


# ---------------------------------------------------------------------------
# 8. Tissue / oncogenic wrapper already in STC
# ---------------------------------------------------------------------------

def simulate_tissue_survival_and_oncogenic_hazard(
    arm: str,
    shock_kb: float,
    seed: int = 42,
) -> dict[str, float]:
    out = simulate_stc_tissue(arm=arm, shock_kb=shock_kb, seed=seed)
    return {
        "survival": out["survival"],
        "oncogenic_hazard": out["oncogenic_hazard"],
        "healthy_tissue_years": out["healthy_tissue_years"],
    }


# ---------------------------------------------------------------------------
# Interactive lab API
# ---------------------------------------------------------------------------

def run_telomere_experiment(protocol: TelomereProtocol | str, seed: int = 42) -> dict[str, Any]:
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    p = protocol.params
    module = protocol.module
    if module == "biogenesis":
        result = simulate_biogenesis(p.get("genotype_id", "G01_WT"), p.get("drug", "vehicle"), seed=seed)
    elif module == "rap":
        result = simulate_single_molecule_rap(p.get("condition", "bare_TERT"), seed=seed)
    elif module == "cohort":
        result = simulate_92end_cohort(
            n_cells=int(p.get("n_cells", 80)),
            n_divisions=int(p.get("n_divisions", 25)),
            seed=seed,
            ros=float(p.get("ros", 1.0)),
            rtel1=float(p.get("rtel1", 1.0)),
            telomerase=float(p.get("telomerase", 0.18)),
            gating_steepness=float(p.get("gating_steepness", 1.6)),
        )
        result = {k: v for k, v in result.items() if k not in {"ends_final", "ends_history_pd"}}
    elif module == "stc":
        result = simulate_stc_tissue(
            arm=str(p.get("arm", "Control")),
            shock_kb=float(p.get("shock_kb", 0.0)),
            seed=seed,
        )
    elif module == "shuttle":
        result = simulate_tert_shuttle(
            stress=float(p.get("stress", 1.0)),
            src_inhibitor=bool(p.get("src_inhibitor", False)),
            mitoq=bool(p.get("mitoq", False)),
            seed=seed,
        )
        result = {k: v for k, v in result.items() if k != "trajectory"}
    elif module == "cst":
        result = simulate_cst_cstrand_overhang(
            tert_activity=2.4 if p.get("tert_oe") else float(p.get("tert_activity", 1.0)),
            cst_activity=float(p.get("cst_activity", 1.0)),
            pola_activity=float(p.get("pola_activity", 1.0)),
            seed=seed,
        )
    elif module == "m2":
        result = simulate_m2_crisis_competition(
            p53_rb_deficient=bool(p.get("p53_rb_deficient", True)),
            atrx_loss=bool(p.get("atrx_loss", False)),
            tert_promoter=float(p.get("tert_promoter", 0.08)),
            pold3=0.22 if p.get("pold3_kd") else float(p.get("pold3", 1.0)),
            terti=bool(p.get("terti", False)),
            seed=seed,
        )
        result = {k: v for k, v in result.items() if k not in {"fates", "c_circles", "tvr"}}
    elif module == "germline":
        result = simulate_germline_meiosis_2c_reset(
            paternal_age=float(p.get("paternal_age", 32.0)),
            maternal_age=float(p.get("maternal_age", 32.0)),
            zscan4=float(p.get("zscan4", 1.0)),
            terb1=float(p.get("terb1", 1.0)),
            sun1=float(p.get("sun1", 1.0)),
            n_embryos=int(p.get("n_embryos", 60)),
            seed=seed,
        )
    elif module == "terra":
        result = simulate_terra_rloop_sirt6_chromatin(
            dnmt3b=float(p.get("dnmt3b", 1.0)),
            sirt6=float(p.get("sirt6", 1.0)),
            rnaseh1=float(p.get("rnaseh1", 1.0)),
            tert_pos=bool(p.get("tert_pos", True)),
            atrx_loss=bool(p.get("atrx_loss", False)),
            s_phase_frac=float(p.get("s_phase_frac", 0.28)),
            wrn=float(p.get("wrn", 1.0)),
            seed=seed,
        )
        result = {k: v for k, v in result.items() if k != "cells"}
    elif module == "tpe_old":
        result = simulate_tpe_old_looping(
            mean_tl_kb=float(p.get("mean_tl_kb", 8.0)),
            n_ends=int(p.get("n_ends", N_CHROMOSOME_ENDS)),
            batch_shift=float(p.get("batch_shift", 0.0)),
            leukocyte_frac=float(p.get("leukocyte_frac", 0.35)),
            seed=seed,
        )
        result = {k: v for k, v in result.items() if k != "ends"}
    elif module == "nhej":
        result = simulate_end_processing_and_nhej_fusions(
            trf2=float(p.get("trf2", 1.0)),
            pot1=float(p.get("pot1", 1.0)),
            apollo=float(p.get("apollo", 1.0)),
            exo1=float(p.get("exo1", 1.0)),
            p53bp1=float(p.get("p53bp1", 1.0)),
            lig4=float(p.get("lig4", 1.0)),
            polq=float(p.get("polq", 1.0)),
            shieldin=float(p.get("shieldin", 1.0)),
            n_metaphases=int(p.get("n_metaphases", 36)),
            seed=seed,
        )
    elif module == "tzap":
        result = simulate_tzap_trimming_cgas_sting(
            tert_dose=float(p.get("tert_dose", 1.0)),
            tzap=float(p.get("tzap", 1.0)),
            n_cells=int(p.get("n_cells", 80)),
            seed=seed,
        )
    elif module == "progerin":
        result = simulate_lmna_progerin_percolation(
            progerin_frac=float(p.get("progerin_frac", 0.12)),
            tert_pulse=str(p.get("tert_pulse", "none")),
            lonafarnib=bool(p.get("lonafarnib", False)),
            n_cells=int(p.get("n_cells", 80)),
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown protocol module '{module}'")
    return {"protocol": protocol.name, "module": module, "seed": seed, "result": result}


def compare_theories(protocols: Sequence[TelomereProtocol | str], seed: int = 42) -> dict[str, Any]:
    runs = [run_telomere_experiment(p, seed=seed) for p in protocols]
    return {"seed": seed, "n": len(runs), "runs": runs}


# Re-export replace for protocol mutation in notebooks
__all__ = [
    "TelomereProtocol",
    "simulate_biogenesis",
    "simulate_single_molecule_rap",
    "simulate_92end_cohort",
    "simulate_tert_shuttle",
    "simulate_cst_cstrand_overhang",
    "simulate_m2_crisis_competition",
    "simulate_stc_tissue",
    "simulate_germline_meiosis_2c_reset",
    "simulate_terra_rloop_sirt6_chromatin",
    "simulate_tpe_old_looping",
    "simulate_end_processing_and_nhej_fusions",
    "simulate_tzap_trimming_cgas_sting",
    "simulate_lmna_progerin_percolation",
    "run_telomere_experiment",
    "list_builtin_protocols",
    "get_builtin_protocol",
    "compare_theories",
    "rap_repeat_distribution",
    "find_s_flip",
    "infer_stc_cliff",
    "symmetric_gaussian_kl",
    "gaussian_js",
    "BIOGENESIS_GENOTYPES",
    "RAP_CONDITIONS",
    "CST_PANEL",
    "M2_BACKGROUNDS",
    "M2_HELDOUT",
    "NHEJ_BACKGROUNDS",
    "ARM_OFFSETS_KB",
    "L_CRIT_KB",
    "L50_LOOP_KB",
    "L_TZAP_KB",
    "PROGERIN_PC",
]
