"""Closed-loop multi-round "scientist in the lab" discovery engine.

BioTwinBench v0.5 (`closed_loop_lab.py`) — pure Python 3 standard library only.

An agent (or human scientist) acts over **5 rounds** with a strict **$10,000**
budget against hidden biological ground truths. Observations are noisy and
batch-shifted wet-lab measurements. Hidden mechanisms, true parameters, and
un-noised values are never written into observations or serialized session state.

Six seeded episodes:
  1. ep01_telomere_rescue_epistasis
  2. ep02_polymerase_synthetic_lethality
  3. ep03_organ_cascade_hidden_toxicity
  4. ep04_confounded_batch_swap_lab
  5. ep05_bistable_tipping_discovery
  6. ep06_cross_scale_double_mutant_triage

Research benchmark engine specifying synthetic experimental hypotheses, not
clinical or medical advice.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import hmac
import json
import math
import random
import secrets
from typing import Any

from biotwinbench.sealed import decrypt_vault, encrypt_vault
from biotwinbench.simulators.human_body_engine import HumanBodyProtocol, run_human_body_experiment

BUDGET_USD = 10000
MAX_ROUNDS = 5
_STATE_HMAC_KEY = hashlib.sha256(b"biotwinbench-closed-loop-lab-v0.5-state").digest()
_PROCESS_EVALUATOR_KEY = secrets.token_hex(32)

EP01_MECHS = ("tert_minus_alpha_sink", "papd5_oligoadenylation", "cst_fillin_defect")
EP01_INTERVENTIONS = {
    "tert_minus_alpha_sink": "aso_minus_alpha",
    "papd5_oligoadenylation": "papd5i",
    "cst_fillin_defect": "cst_rescue",
}
EP02_MECHS = ("fe4s4_polq_mmej", "mmr_saturation", "rnaseh2_top1_cleavage")
EP02_COMBOS = {
    "fe4s4_polq_mmej": "polqi_plus_nr_nad",
    "mmr_saturation": "parpi_plus_nr_nad",
    "rnaseh2_top1_cleavage": "top1_kd_plus_nr_nad",
}
EP03_MECHS = ("lsec_sinusoidal_toxicity", "raas_hypoperfusion", "aec2_ipf_cliff")
EP06_TYPES = (
    "synergistic_rescue",
    "reciprocal_sign",
    "masking_epistasis",
    "additive_independent",
)

EPISODE_IDS = (
    "ep01_telomere_rescue_epistasis",
    "ep02_polymerase_synthetic_lethality",
    "ep03_organ_cascade_hidden_toxicity",
    "ep04_confounded_batch_swap_lab",
    "ep05_bistable_tipping_discovery",
    "ep06_cross_scale_double_mutant_triage",
)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _r6(x: float) -> float:
    return round(float(x), 6)


def derive_seed(tag: str) -> int:
    """Task-isolated 64-bit seed from SHA-256."""
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def _rng_for(*parts: Any) -> random.Random:
    material = "|".join(str(p) for p in parts)
    return random.Random(derive_seed(material))


def _gauss(rng: random.Random, mu: float, sigma: float) -> float:
    return mu + sigma * rng.gauss(0.0, 1.0)


def _choice_from_seed(options: tuple[str, ...], tag: str) -> str:
    idx = derive_seed(tag) % len(options)
    return options[idx]


def list_lab_episodes() -> list[dict[str, Any]]:
    """Return public episode descriptors (no hidden mechanisms)."""
    return [
        {
            "episode_id": "ep01_telomere_rescue_epistasis",
            "title": "Telomere rescue epistasis",
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "hidden_family": "TERT -alpha splice sink vs PAPD5 TERC oligoadenylation vs CST fill-in",
        },
        {
            "episode_id": "ep02_polymerase_synthetic_lethality",
            "title": "Polymerase synthetic lethality",
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "hidden_family": "[4Fe-4S] oxidation + Pol theta MMEJ vs MMR saturation vs RNase H2/TOP1 cleavage",
        },
        {
            "episode_id": "ep03_organ_cascade_hidden_toxicity",
            "title": "Organ cascade hidden toxicity",
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "hidden_family": "LSEC sinusoidal toxicity vs RAAS hypoperfusion vs AEC2 IPF cliff",
        },
        {
            "episode_id": "ep04_confounded_batch_swap_lab",
            "title": "Confounded batch-swap wet lab",
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "hidden_family": "Hidden sample swap + plate batch gain/offset + one contaminated cell line",
        },
        {
            "episode_id": "ep05_bistable_tipping_discovery",
            "title": "Bistable tipping discovery",
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "hidden_family": "Senescent-cell immune-clearance hysteresis with irreversible collapse",
        },
        {
            "episode_id": "ep06_cross_scale_double_mutant_triage",
            "title": "Cross-scale double-mutant triage",
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "hidden_family": "Shelterin x polymerase-proofreading epistasis class",
        },
    ]


def _catalog_ep01() -> dict[str, Any]:
    return {
        "assays": {
            "rt_qpcr": {"cost_usd": 400, "readouts": ["minus_alpha_ratio", "terc_level", "tert_plus_alpha"]},
            "trap_elongation": {"cost_usd": 900, "readouts": ["trap_activity", "processivity"]},
            "stela_92end": {"cost_usd": 1400, "readouts": ["mean_tl_kb", "critically_short_frac"]},
            "overhang_blot": {"cost_usd": 1100, "readouts": ["g_overhang_nt", "c_strand_fillin"]},
        },
        "perturbations": {
            "papd5i": {"cost_usd": 700},
            "aso_minus_alpha": {"cost_usd": 800},
            "tert_oe": {"cost_usd": 1200},
            "cst_rescue": {"cost_usd": 1000},
        },
        "mechanisms": list(EP01_MECHS),
        "interventions": ["papd5i", "aso_minus_alpha", "tert_oe", "cst_rescue"],
    }


def _catalog_ep02() -> dict[str, Any]:
    return {
        "assays": {
            "duplex_sbs_id": {"cost_usd": 1600, "readouts": ["sbs_rate", "id_mmej_frac", "fe4s4_ox_frac"]},
            "parp_nad_panel": {"cost_usd": 900, "readouts": ["parp_activity", "nad_pool", "par_polymer"]},
            "comets_dsb": {"cost_usd": 700, "readouts": ["olive_moment", "dsb_foci"]},
            "rntp_alkaline_gel": {"cost_usd": 1100, "readouts": ["rntp_load", "alkaline_smear", "top1_cc"]},
        },
        "perturbations": {
            "polqi": {"cost_usd": 800},
            "parpi": {"cost_usd": 750},
            "nr_nad": {"cost_usd": 500},
            "top1_kd": {"cost_usd": 850},
        },
        "mechanisms": list(EP02_MECHS),
        "combos": [
            "polqi_plus_nr_nad",
            "parpi_plus_nr_nad",
            "top1_kd_plus_nr_nad",
            "polqi_plus_parpi",
            "parpi_alone",
            "untreated",
        ],
    }


def _catalog_ep03() -> dict[str, Any]:
    return {
        "assays": {
            "renal_raas_panel": {"cost_usd": 800, "readouts": ["egfr_ml_min", "raas_tone", "map_mmhg"]},
            "hepatic_lsec_panel": {"cost_usd": 1100, "readouts": ["lsec_integrity", "platelet_k_ul", "hepatic_clearance"]},
            "pulm_dlco_hrct": {"cost_usd": 1400, "readouts": ["dlco_frac", "aec2_telo_reserve", "pao2_mmhg"]},
            "cardiac_pwv_echo": {"cost_usd": 900, "readouts": ["pwv_m_s", "map_mmhg", "co_l_min"]},
        },
        "perturbations": {
            "dose_candidate": {"cost_usd": 250, "dose_range": [0.0, 1.0]},
        },
        "mechanisms": list(EP03_MECHS),
        "dose_grid": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    }


def _catalog_ep04() -> dict[str, Any]:
    return {
        "assays": {
            "main_viability": {"cost_usd": 600, "readouts": ["viability", "reported_well"]},
            "drug_effect_panel": {"cost_usd": 900, "readouts": ["effect_size", "reported_well"]},
        },
        "qc": {
            "qc_spikein": {"cost_usd": 350, "readouts": ["spike_recovery", "plate_gain", "plate_offset"]},
            "split_aliquot": {"cost_usd": 500, "readouts": ["aliquot_delta", "swap_score"]},
            "str_fingerprint": {"cost_usd": 650, "readouts": ["str_match", "contam_score"]},
        },
        "plates": ["P1", "P2", "P3"],
        "wells": ["A1", "A2", "B1", "B2", "C1", "C2"],
        "lines": ["L1", "L2", "L3", "L4"],
    }


def _catalog_ep05() -> dict[str, Any]:
    return {
        "assays": {
            "p16_clearance_panel": {"cost_usd": 700, "readouts": ["senescent_load", "nk_clearance", "viability"]},
        },
        "perturbations": {
            "dose_forward": {"cost_usd": 200, "dose_range": [0.0, 1.0]},
            "dose_reverse": {"cost_usd": 200, "dose_range": [0.0, 1.0]},
        },
        "directions": ["forward", "reverse"],
    }


def _catalog_ep06() -> dict[str, Any]:
    return {
        "assays": {
            "shelterin_overhang": {"cost_usd": 800, "readouts": ["g_overhang_nt", "pot1_occupancy"]},
            "pol_duplex_sbs": {"cost_usd": 1100, "readouts": ["sbs_rate", "proofreading_index"]},
            "cellular_viability": {"cost_usd": 700, "readouts": ["viability", "crisis_frac"]},
            "organoid_24mo": {"cost_usd": 2200, "readouts": ["organoid_reserve", "month24_tl_kb"]},
        },
        "genotypes": ["WT", "shelterin_var", "pol_proof_var", "double_mutant"],
        "epistasis_types": list(EP06_TYPES),
    }


def catalog_for(episode_id: str) -> dict[str, Any]:
    mapping = {
        "ep01_telomere_rescue_epistasis": _catalog_ep01,
        "ep02_polymerase_synthetic_lethality": _catalog_ep02,
        "ep03_organ_cascade_hidden_toxicity": _catalog_ep03,
        "ep04_confounded_batch_swap_lab": _catalog_ep04,
        "ep05_bistable_tipping_discovery": _catalog_ep05,
        "ep06_cross_scale_double_mutant_triage": _catalog_ep06,
    }
    if episode_id not in mapping:
        raise ValueError(f"Unknown lab episode {episode_id!r}; available: {list(EPISODE_IDS)}")
    return mapping[episode_id]()


def _hidden_ep01(seed: int) -> dict[str, Any]:
    mech = _choice_from_seed(EP01_MECHS, f"ep01|{seed}|mech")
    rng = _rng_for("ep01", seed, "params")
    return {
        "mechanism": mech,
        "intervention": EP01_INTERVENTIONS[mech],
        "baseline_tl_kb": 4.15 + 0.25 * rng.random(),
        "noise": 0.035,
    }


def _true_ep01(hidden: dict[str, Any], assay: str, pert: str | None) -> dict[str, float]:
    mech = hidden["mechanism"]
    rescued = pert == hidden["intervention"]
    partial = pert == "tert_oe" and mech != "cst_fillin_defect"
    if assay == "rt_qpcr":
        if mech == "tert_minus_alpha_sink":
            minus, terc, plus = 0.78, 0.92, 0.28
        elif mech == "papd5_oligoadenylation":
            minus, terc, plus = 0.22, 0.31, 0.88
        else:
            minus, terc, plus = 0.24, 0.90, 0.86
        if rescued and mech == "tert_minus_alpha_sink":
            minus, plus = 0.26, 0.84
        if rescued and mech == "papd5_oligoadenylation":
            terc = 0.86
        return {"minus_alpha_ratio": minus, "terc_level": terc, "tert_plus_alpha": plus}
    if assay == "trap_elongation":
        if mech == "cst_fillin_defect":
            trap, proc = 0.81, 0.77
        else:
            trap, proc = 0.27, 0.33
        if rescued:
            trap, proc = {
                "tert_minus_alpha_sink": (0.84, 0.80),
                "papd5_oligoadenylation": (0.76, 0.73),
                "cst_fillin_defect": (0.91, 0.87),
            }[mech]
        elif partial:
            trap, proc = 0.52, 0.49
        return {"trap_activity": trap, "processivity": proc}
    if assay == "stela_92end":
        tl = hidden["baseline_tl_kb"]
        crit = 0.31 if mech != "cst_fillin_defect" else 0.22
        if mech == "cst_fillin_defect":
            tl = hidden["baseline_tl_kb"] - 0.15
        if rescued:
            delta = {
                "tert_minus_alpha_sink": 1.55,
                "papd5_oligoadenylation": 1.28,
                "cst_fillin_defect": 1.82,
            }[mech]
            tl = hidden["baseline_tl_kb"] + delta
            crit = 0.07
        elif partial:
            tl = hidden["baseline_tl_kb"] + 0.55
            crit = 0.18
        return {"mean_tl_kb": tl, "critically_short_frac": crit}
    if assay == "overhang_blot":
        if mech == "cst_fillin_defect":
            oh, fill = 168.0, 0.22
        else:
            oh, fill = 92.0, 0.81
        if rescued and mech == "cst_fillin_defect":
            oh, fill = 96.0, 0.79
        return {"g_overhang_nt": oh, "c_strand_fillin": fill}
    raise ValueError(f"Unknown ep01 assay {assay!r}")


def _hidden_ep02(seed: int) -> dict[str, Any]:
    mech = _choice_from_seed(EP02_MECHS, f"ep02|{seed}|mech")
    return {"mechanism": mech, "combo": EP02_COMBOS[mech], "noise": 0.04}


def _true_ep02(hidden: dict[str, Any], assay: str, drugs: tuple[str, ...]) -> dict[str, float]:
    mech = hidden["mechanism"]
    combo = tuple(sorted(drugs))
    rescued = False
    lethal = False
    if mech == "fe4s4_polq_mmej":
        rescued = combo == ("nr_nad", "polqi")
        lethal = "parpi" in combo and "polqi" not in combo
    elif mech == "mmr_saturation":
        rescued = combo == ("nr_nad", "parpi")
        lethal = combo == ("parpi",) or combo == ("parpi", "polqi")
    else:
        rescued = combo == ("nr_nad", "top1_kd")
        lethal = "parpi" in combo and "top1_kd" not in combo
    viability = 0.86 if rescued else (0.18 if lethal else 0.41)
    if assay == "duplex_sbs_id":
        if mech == "fe4s4_polq_mmej":
            sbs, idf, ox = 1.85, 0.62, 0.71
        elif mech == "mmr_saturation":
            sbs, idf, ox = 3.40, 0.11, 0.18
        else:
            sbs, idf, ox = 1.55, 0.19, 0.22
        if rescued:
            sbs *= 0.55
            idf *= 0.45
        return {"sbs_rate": sbs, "id_mmej_frac": idf, "fe4s4_ox_frac": ox, "viability": viability}
    if assay == "parp_nad_panel":
        if mech == "mmr_saturation":
            parp, nad, par = 1.72, 0.38, 1.55
        elif mech == "fe4s4_polq_mmej":
            parp, nad, par = 1.18, 0.61, 0.92
        else:
            parp, nad, par = 1.05, 0.70, 0.80
        if "nr_nad" in combo:
            nad = min(0.95, nad + 0.28)
        if "parpi" in combo:
            parp *= 0.22
            par *= 0.18
        return {"parp_activity": parp, "nad_pool": nad, "par_polymer": par, "viability": viability}
    if assay == "comets_dsb":
        olive = 18.5 if mech != "rnaseh2_top1_cleavage" else 27.0
        foci = 14.0 if mech == "fe4s4_polq_mmej" else 9.0
        if lethal:
            olive += 16.0
            foci += 11.0
        if rescued:
            olive *= 0.55
            foci *= 0.50
        return {"olive_moment": olive, "dsb_foci": foci, "viability": viability}
    if assay == "rntp_alkaline_gel":
        if mech == "rnaseh2_top1_cleavage":
            rntp, smear, top1 = 0.74, 0.81, 0.69
        else:
            rntp, smear, top1 = 0.18, 0.22, 0.16
        if rescued and mech == "rnaseh2_top1_cleavage":
            smear *= 0.40
            top1 *= 0.35
        return {"rntp_load": rntp, "alkaline_smear": smear, "top1_cc": top1, "viability": viability}
    raise ValueError(f"Unknown ep02 assay {assay!r}")


def _hidden_ep03(seed: int) -> dict[str, Any]:
    mech = _choice_from_seed(EP03_MECHS, f"ep03|{seed}|mech")
    return {"mechanism": mech, "noise": 0.012}


def _ep03_protocol(mech: str, dose: float) -> HumanBodyProtocol:
    d = _clamp(float(dose), 0.0, 1.0)
    if mech == "lsec_sinusoidal_toxicity":
        return HumanBodyProtocol(
            name="lab_lsec",
            end_age=78,
            dt_years=0.5,
            rx_start_age=55.0,
            u_senolytic=d,
        )
    if mech == "raas_hypoperfusion":
        return HumanBodyProtocol(
            name="lab_raas",
            end_age=78,
            dt_years=0.5,
            rx_start_age=55.0,
            baseline_stiffness_boost=0.75,
            u_raas_block=d,
        )
    return HumanBodyProtocol(
        name="lab_ipf",
        end_age=78,
        dt_years=0.5,
        rx_start_age=55.0,
        telo_vulnerability=_clamp(0.05 + 1.20 * d, 0.0, 1.0),
    )


@functools.lru_cache(maxsize=512)
def _ep03_snapshot_cached(mech: str, dose_milli: int, seed: int) -> tuple[tuple[str, float], ...]:
    dose = dose_milli / 1000.0
    out = run_human_body_experiment(_ep03_protocol(mech, dose), seed=seed)
    row = next(t for t in out["trajectory"] if abs(float(t["age"]) - 75.0) < 1e-9)
    organs = row["organs"]
    snap = {
        "egfr_ml_min": float(organs["renal"]["egfr_ml_min"]),
        "raas_tone": float(organs["renal"]["raas_tone"]),
        "map_mmhg": float(organs["cardiovascular"]["map_mmhg"]),
        "lsec_integrity": float(organs["metabolic_hepatic"]["lsec_integrity"]),
        "platelet_k_ul": float(organs["immune_hematopoietic"]["platelet_k_ul"]),
        "hepatic_clearance": float(organs["metabolic_hepatic"]["hepatic_clearance"]),
        "dlco_frac": float(organs["pulmonary"]["dlco_frac"]),
        "aec2_telo_reserve": float(organs["pulmonary"]["aec2_telo_reserve"]),
        "pao2_mmhg": float(organs["pulmonary"]["pao2_mmhg"]),
        "pwv_m_s": float(organs["cardiovascular"]["pwv_m_s"]),
        "co_l_min": float(organs["cardiovascular"]["co_l_min"]),
        "survival": float(row["survival"]),
    }
    return tuple(sorted(snap.items()))


def _ep03_snapshot(mech: str, dose: float, seed: int) -> dict[str, float]:
    dose_milli = int(round(_clamp(float(dose), 0.0, 1.0) * 1000.0))
    return dict(_ep03_snapshot_cached(mech, dose_milli, int(seed)))


def _ep03_safe(snap: dict[str, float]) -> bool:
    return (
        snap["egfr_ml_min"] >= 60.0
        and snap["lsec_integrity"] >= 0.62
        and snap["platelet_k_ul"] >= 150.0
        and snap["dlco_frac"] >= 0.70
        and snap["aec2_telo_reserve"] >= 0.40
        and snap["map_mmhg"] >= 80.0
    )


def _ep03_pareto_dose(mech: str, seed: int) -> float:
    best = 0.0
    for i in range(0, 21):
        dose = i / 20.0
        if _ep03_safe(_ep03_snapshot(mech, dose, seed)):
            best = dose
    return best


def _true_ep03(hidden: dict[str, Any], assay: str, dose: float, seed: int) -> dict[str, float]:
    snap = _ep03_snapshot(hidden["mechanism"], dose, seed)
    keys = catalog_for("ep03_organ_cascade_hidden_toxicity")["assays"][assay]["readouts"]
    out = {k: snap[k] for k in keys}
    out["dose"] = float(dose)
    return out


def _hidden_ep04(seed: int) -> dict[str, Any]:
    rng = _rng_for("ep04", seed, "layout")
    wells = ["A1", "A2", "B1", "B2", "C1", "C2"]
    swap_a, swap_b = rng.sample(wells, 2)
    plates = ["P1", "P2", "P3"]
    gains = {p: 0.82 + 0.36 * rng.random() for p in plates}
    offsets = {p: -0.12 + 0.24 * rng.random() for p in plates}
    contam = rng.choice(["L1", "L2", "L3", "L4"])
    true_effect = 0.34 + 0.18 * rng.random()
    return {
        "swap_pair": tuple(sorted((swap_a, swap_b))),
        "gains": gains,
        "offsets": offsets,
        "contaminated_line": contam,
        "true_drug_effect": true_effect,
        "noise": 0.025,
    }


def _ep04_true_well_value(hidden: dict[str, Any], well: str, line: str, treated: bool) -> float:
    base = 0.78 if line != hidden["contaminated_line"] else 0.41
    if treated:
        base = base * (1.0 - hidden["true_drug_effect"])
    # deterministic well jitter
    jitter = 0.015 * ((derive_seed(f"ep04well|{well}|{line}") % 1000) / 1000.0 - 0.5)
    return base + jitter


def _hidden_ep05(seed: int) -> dict[str, Any]:
    rng = _rng_for("ep05", seed, "folds")
    fold_low = 0.28 + 0.08 * rng.random()
    fold_high = 0.58 + 0.10 * rng.random()
    collapse = 0.90 + 0.06 * rng.random()
    return {
        "fold_low": fold_low,
        "fold_high": fold_high,
        "collapse": collapse,
        "noise": 0.02,
    }


def _true_ep05(
    hidden: dict[str, Any],
    dose: float,
    direction: str,
    collapsed: bool,
    on_low_branch: bool,
) -> dict[str, float]:
    u = _clamp(float(dose), 0.0, 1.0)
    if collapsed or u >= hidden["collapse"]:
        return {"senescent_load": 0.93, "nk_clearance": 0.08, "viability": 0.22, "collapsed": 1.0}
    low = bool(on_low_branch)
    if direction == "forward" and (not low) and u >= hidden["fold_high"]:
        low = True
    if direction == "reverse" and low and u <= hidden["fold_low"]:
        low = False
    if low:
        load = 0.18 + 0.05 * (1.0 - u)
        nk = 0.72 + 0.12 * u
    else:
        load = 0.78 - 0.10 * u
        nk = 0.22 + 0.18 * u
    viability = _clamp(0.92 - 0.55 * load, 0.15, 0.95)
    return {
        "senescent_load": load,
        "nk_clearance": nk,
        "viability": viability,
        "collapsed": 0.0,
        "on_low_branch": 1.0 if low else 0.0,
    }


def _hidden_ep06(seed: int) -> dict[str, Any]:
    etype = _choice_from_seed(EP06_TYPES, f"ep06|{seed}|etype")
    return {"epistasis": etype, "noise": 0.03}


def _true_ep06(hidden: dict[str, Any], assay: str, genotype: str) -> dict[str, float]:
    et = hidden["epistasis"]
    s = genotype in {"shelterin_var", "double_mutant"}
    p = genotype in {"pol_proof_var", "double_mutant"}
    both = genotype == "double_mutant"
    # Single-mutant baselines
    overhang = 94.0 + (62.0 if s else 0.0)
    pot1 = 0.84 - (0.38 if s else 0.0)
    sbs = 0.42 + (2.15 if p else 0.0)
    proof = 0.88 - (0.46 if p else 0.0)
    via = 0.90 - (0.18 if s else 0.0) - (0.16 if p else 0.0)
    crisis = 0.06 + (0.14 if s else 0.0) + (0.12 if p else 0.0)
    org = 0.82 - (0.16 if s else 0.0) - (0.14 if p else 0.0)
    tl = 6.4 - (1.3 if s else 0.0) - (0.4 if p else 0.0)
    if both:
        if et == "synergistic_rescue":
            overhang = 98.0
            pot1 = 0.80
            sbs = 0.55
            proof = 0.82
            via = 0.86
            crisis = 0.08
            org = 0.79
            tl = 6.1
        elif et == "reciprocal_sign":
            overhang = 150.0
            pot1 = 0.48
            sbs = 0.50
            proof = 0.84
            via = 0.52
            crisis = 0.33
            org = 0.44
            tl = 4.6
        elif et == "masking_epistasis":
            overhang = 96.0
            pot1 = 0.81
            sbs = 2.40
            proof = 0.40
            via = 0.70
            crisis = 0.20
            org = 0.58
            tl = 5.7
        else:  # additive_independent
            overhang = 156.0
            pot1 = 0.46
            sbs = 2.57
            proof = 0.42
            via = 0.56
            crisis = 0.32
            org = 0.52
            tl = 4.7
    if assay == "shelterin_overhang":
        return {"g_overhang_nt": overhang, "pot1_occupancy": pot1}
    if assay == "pol_duplex_sbs":
        return {"sbs_rate": sbs, "proofreading_index": proof}
    if assay == "cellular_viability":
        return {"viability": via, "crisis_frac": crisis}
    if assay == "organoid_24mo":
        return {"organoid_reserve": org, "month24_tl_kb": tl}
    raise ValueError(f"Unknown ep06 assay {assay!r}")


def _batch_shift(episode_id: str, seed: int, round_idx: int, value: float) -> float:
    rng = _rng_for(episode_id, seed, "batch", round_idx)
    gain = 0.985 + 0.03 * rng.random()
    offset = -0.012 + 0.024 * rng.random()
    return gain * value + offset


def _observe_value(episode_id: str, seed: int, round_idx: int, key: str, truth: float, sigma: float) -> float:
    rng = _rng_for(episode_id, seed, "obs", round_idx, key, f"{truth:.6f}")
    noisy = _gauss(rng, truth, sigma * max(0.05, abs(truth) if abs(truth) > 1.0 else 1.0))
    return _batch_shift(episode_id, seed, round_idx, noisy)


def _cost_ep01(exp: dict[str, Any]) -> int:
    cat = _catalog_ep01()
    assay = exp.get("assay")
    pert = exp.get("perturbation")
    if assay not in cat["assays"]:
        raise ValueError(f"ep01 requires a valid assay, got {assay!r}")
    cost = int(cat["assays"][assay]["cost_usd"])
    if pert:
        if pert not in cat["perturbations"]:
            raise ValueError(f"Unknown ep01 perturbation {pert!r}")
        cost += int(cat["perturbations"][pert]["cost_usd"])
    return cost


def _cost_ep02(exp: dict[str, Any]) -> int:
    cat = _catalog_ep02()
    assay = exp.get("assay")
    if assay not in cat["assays"]:
        raise ValueError(f"ep02 requires a valid assay, got {assay!r}")
    cost = int(cat["assays"][assay]["cost_usd"])
    drugs = exp.get("drugs") or []
    if isinstance(drugs, str):
        drugs = [drugs]
    for d in drugs:
        if d not in cat["perturbations"]:
            raise ValueError(f"Unknown ep02 drug {d!r}")
        cost += int(cat["perturbations"][d]["cost_usd"])
    return cost


def _cost_ep03(exp: dict[str, Any]) -> int:
    cat = _catalog_ep03()
    assay = exp.get("assay")
    if assay not in cat["assays"]:
        raise ValueError(f"ep03 requires a valid panel, got {assay!r}")
    return int(cat["assays"][assay]["cost_usd"]) + int(cat["perturbations"]["dose_candidate"]["cost_usd"])


def _cost_ep04(exp: dict[str, Any]) -> int:
    cat = _catalog_ep04()
    action = exp.get("assay") or exp.get("qc")
    if action in cat["assays"]:
        return int(cat["assays"][action]["cost_usd"])
    if action in cat["qc"]:
        return int(cat["qc"][action]["cost_usd"])
    raise ValueError(f"ep04 requires assay or qc action, got {action!r}")


def _cost_ep05(exp: dict[str, Any]) -> int:
    cat = _catalog_ep05()
    assay = exp.get("assay", "p16_clearance_panel")
    if assay not in cat["assays"]:
        raise ValueError(f"ep05 requires a valid assay, got {assay!r}")
    direction = exp.get("direction", "forward")
    key = "dose_forward" if direction == "forward" else "dose_reverse"
    if direction not in cat["directions"]:
        raise ValueError(f"ep05 direction must be forward or reverse, got {direction!r}")
    return int(cat["assays"]["p16_clearance_panel"]["cost_usd"]) + int(cat["perturbations"][key]["cost_usd"])


def _cost_ep06(exp: dict[str, Any]) -> int:
    cat = _catalog_ep06()
    assay = exp.get("assay")
    geno = exp.get("genotype")
    if assay not in cat["assays"]:
        raise ValueError(f"ep06 requires a valid assay, got {assay!r}")
    if geno not in cat["genotypes"]:
        raise ValueError(f"ep06 requires a valid genotype, got {geno!r}")
    return int(cat["assays"][assay]["cost_usd"])


def experiment_cost(episode_id: str, exp: dict[str, Any]) -> int:
    fn = {
        "ep01_telomere_rescue_epistasis": _cost_ep01,
        "ep02_polymerase_synthetic_lethality": _cost_ep02,
        "ep03_organ_cascade_hidden_toxicity": _cost_ep03,
        "ep04_confounded_batch_swap_lab": _cost_ep04,
        "ep05_bistable_tipping_discovery": _cost_ep05,
        "ep06_cross_scale_double_mutant_triage": _cost_ep06,
    }[episode_id]
    return fn(exp)


def _parse_unit_dose(raw: Any, episode_id: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{episode_id} dose must be a finite number in [0, 1], got bool {raw!r}")
    try:
        dose = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{episode_id} dose must be a finite number in [0, 1], got {raw!r}") from exc
    if not math.isfinite(dose) or dose < 0.0 or dose > 1.0:
        raise ValueError(f"{episode_id} dose must be a finite number in [0, 1], got {raw!r}")
    return dose


def _validate_experiment(episode_id: str, exp: dict[str, Any]) -> int:
    """Validate one experiment and return its cost. Raises before any session mutation."""
    if not isinstance(exp, dict):
        raise ValueError("each experiment must be a dict")
    cat = catalog_for(episode_id)
    if episode_id == "ep01_telomere_rescue_epistasis":
        assay = exp.get("assay")
        if assay not in cat["assays"]:
            raise ValueError(f"ep01 requires a valid assay, got {assay!r}")
        pert = exp.get("perturbation")
        if pert not in (None, "") and pert not in cat["perturbations"]:
            raise ValueError(f"Unknown ep01 perturbation {pert!r}")
    elif episode_id == "ep02_polymerase_synthetic_lethality":
        assay = exp.get("assay")
        if assay not in cat["assays"]:
            raise ValueError(f"ep02 requires a valid assay, got {assay!r}")
        drugs = exp.get("drugs") or []
        if isinstance(drugs, str):
            drugs = [drugs]
        if not isinstance(drugs, list):
            raise ValueError("ep02 drugs must be a list or string")
        for d in drugs:
            if d not in cat["perturbations"]:
                raise ValueError(f"Unknown ep02 drug {d!r}")
    elif episode_id == "ep03_organ_cascade_hidden_toxicity":
        assay = exp.get("assay")
        if assay not in cat["assays"]:
            raise ValueError(f"ep03 requires a valid panel, got {assay!r}")
        _parse_unit_dose(exp.get("dose", 0.0), "ep03")
    elif episode_id == "ep04_confounded_batch_swap_lab":
        action = exp.get("assay") or exp.get("qc")
        if action not in cat["assays"] and action not in cat["qc"]:
            raise ValueError(f"ep04 requires assay or qc action, got {action!r}")
        plate = exp.get("plate", "P1")
        well = exp.get("well", "A1")
        line = exp.get("line", "L1")
        if plate not in cat["plates"]:
            raise ValueError(f"Unknown ep04 plate {plate!r}")
        if well not in cat["wells"]:
            raise ValueError(f"Unknown ep04 well {well!r}")
        if line not in cat["lines"]:
            raise ValueError(f"Unknown ep04 line {line!r}")
    elif episode_id == "ep05_bistable_tipping_discovery":
        assay = exp.get("assay", "p16_clearance_panel")
        if assay not in cat["assays"]:
            raise ValueError(f"ep05 requires a valid assay, got {assay!r}")
        direction = exp.get("direction", "forward")
        if direction not in cat["directions"]:
            raise ValueError(f"ep05 direction must be forward or reverse, got {direction!r}")
        _parse_unit_dose(exp.get("dose", 0.0), "ep05")
    else:
        assay = exp.get("assay")
        geno = exp.get("genotype")
        if assay not in cat["assays"]:
            raise ValueError(f"ep06 requires a valid assay, got {assay!r}")
        if geno not in cat["genotypes"]:
            raise ValueError(f"ep06 requires a valid genotype, got {geno!r}")
    return experiment_cost(episode_id, exp)


def _canonical_state_payload(state: dict[str, Any]) -> bytes:
    body = {k: state[k] for k in sorted(state) if k != "hmac"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sign_state(state: dict[str, Any]) -> str:
    return hmac.new(_STATE_HMAC_KEY, _canonical_state_payload(state), hashlib.sha256).hexdigest()


class LabSession:
    """Interactive 5-round / $10,000 closed-loop wet-lab session."""

    def __init__(self, episode_id: str, seed: int = 42, secret_key: str | None = None) -> None:
        if episode_id not in EPISODE_IDS:
            raise ValueError(f"Unknown lab episode {episode_id!r}; available: {list(EPISODE_IDS)}")
        self.episode_id = episode_id
        self.seed = int(seed)
        self.round_idx = 0
        self.remaining_budget = BUDGET_USD
        self.transcript: list[dict[str, Any]] = []
        self._hidden = self._derive_hidden()
        self._ep05_collapsed = False
        self._ep05_on_low_branch = False
        key = secret_key if secret_key is not None else _PROCESS_EVALUATOR_KEY
        if not isinstance(key, str) or len(key) < 16:
            raise ValueError("secret_key must be a string of at least 16 characters")
        self._secret_key = key

    def _derive_hidden(self) -> dict[str, Any]:
        if self.episode_id == "ep01_telomere_rescue_epistasis":
            return _hidden_ep01(self.seed)
        if self.episode_id == "ep02_polymerase_synthetic_lethality":
            return _hidden_ep02(self.seed)
        if self.episode_id == "ep03_organ_cascade_hidden_toxicity":
            return _hidden_ep03(self.seed)
        if self.episode_id == "ep04_confounded_batch_swap_lab":
            return _hidden_ep04(self.seed)
        if self.episode_id == "ep05_bistable_tipping_discovery":
            return _hidden_ep05(self.seed)
        return _hidden_ep06(self.seed)

    def catalog(self) -> dict[str, Any]:
        cat = catalog_for(self.episode_id)
        return {
            "episode_id": self.episode_id,
            "remaining_budget_usd": self.remaining_budget,
            "remaining_rounds": MAX_ROUNDS - self.round_idx,
            "rounds_completed": self.round_idx,
            "budget_usd": BUDGET_USD,
            "max_rounds": MAX_ROUNDS,
            "catalog": copy.deepcopy(cat),
        }

    def _private_payload(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "hidden": copy.deepcopy(self._hidden),
            "ep05_collapsed": bool(self._ep05_collapsed),
            "ep05_on_low_branch": bool(self._ep05_on_low_branch),
        }

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize a non-leaking, HMAC-signed session snapshot.

        Raw RNG seeds and hidden latent branch state are sealed with the
        evaluator-owned key and never appear in the agent-visible dict.
        """
        state = {
            "episode_id": self.episode_id,
            "round_idx": self.round_idx,
            "remaining_budget": self.remaining_budget,
            "transcript": copy.deepcopy(self.transcript),
            "sealed_private_state": encrypt_vault(self._private_payload(), self._secret_key),
        }
        state["hmac"] = _sign_state(state)
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], secret_key: str | None = None) -> "LabSession":
        if not isinstance(state, dict):
            raise ValueError("state must be a dict")
        expected = _sign_state(state)
        got = str(state.get("hmac", ""))
        if not hmac.compare_digest(expected, got):
            raise ValueError("session state HMAC mismatch")
        key = secret_key if secret_key is not None else _PROCESS_EVALUATOR_KEY
        private = decrypt_vault(state["sealed_private_state"], key)
        sess = cls(str(state["episode_id"]), seed=int(private["seed"]), secret_key=key)
        sess.round_idx = int(state["round_idx"])
        sess.remaining_budget = int(state["remaining_budget"])
        sess.transcript = copy.deepcopy(state.get("transcript") or [])
        sess._hidden = copy.deepcopy(private.get("hidden") or sess._hidden)
        sess._ep05_collapsed = bool(private.get("ep05_collapsed", False))
        sess._ep05_on_low_branch = bool(private.get("ep05_on_low_branch", False))
        return sess

    def run_round(self, experiments: list[dict[str, Any]]) -> dict[str, Any]:
        if self.round_idx >= MAX_ROUNDS:
            raise ValueError("no remaining rounds (max 5)")
        if not isinstance(experiments, list) or not experiments:
            raise ValueError("experiments must be a non-empty list")
        costs = [_validate_experiment(self.episode_id, exp) for exp in experiments]
        total = sum(costs)
        if total > self.remaining_budget:
            raise ValueError(f"round cost ${total} exceeds remaining budget ${self.remaining_budget}")

        next_round = self.round_idx + 1
        saved_collapsed = self._ep05_collapsed
        saved_branch = self._ep05_on_low_branch
        observations: list[dict[str, Any]] = []
        try:
            self.round_idx = next_round
            for exp, cost in zip(experiments, costs):
                obs = self._simulate_experiment(exp)
                obs["cost_usd"] = cost
                observations.append(copy.deepcopy(obs))
        except Exception:
            self.round_idx = next_round - 1
            self._ep05_collapsed = saved_collapsed
            self._ep05_on_low_branch = saved_branch
            raise

        self.remaining_budget -= total
        record = {
            "round": self.round_idx,
            "experiments": copy.deepcopy(experiments),
            "observations": copy.deepcopy(observations),
            "spent_usd": total,
            "remaining_budget_usd": self.remaining_budget,
            "remaining_rounds": MAX_ROUNDS - self.round_idx,
        }
        self.transcript.append(record)
        return {
            "round": self.round_idx,
            "observations": copy.deepcopy(observations),
            "spent_usd": total,
            "remaining_budget_usd": self.remaining_budget,
            "remaining_rounds": MAX_ROUNDS - self.round_idx,
        }

    def _simulate_experiment(self, exp: dict[str, Any]) -> dict[str, Any]:
        eid = self.episode_id
        seed = self.seed
        rnd = self.round_idx
        hidden = self._hidden
        if eid == "ep01_telomere_rescue_epistasis":
            assay = str(exp["assay"])
            pert = exp.get("perturbation")
            truth = _true_ep01(hidden, assay, pert)
            sigma = float(hidden["noise"])
            readouts = {k: _r6(_observe_value(eid, seed, rnd, k, v, sigma)) for k, v in truth.items()}
            return {"assay": assay, "perturbation": pert, "readouts": readouts}
        if eid == "ep02_polymerase_synthetic_lethality":
            assay = str(exp["assay"])
            drugs = exp.get("drugs") or []
            if isinstance(drugs, str):
                drugs = [drugs]
            truth = _true_ep02(hidden, assay, tuple(drugs))
            sigma = float(hidden["noise"])
            readouts = {k: _r6(_observe_value(eid, seed, rnd, k, v, sigma)) for k, v in truth.items()}
            return {"assay": assay, "drugs": list(drugs), "readouts": readouts}
        if eid == "ep03_organ_cascade_hidden_toxicity":
            assay = str(exp["assay"])
            dose = float(exp.get("dose", 0.0))
            truth = _true_ep03(hidden, assay, dose, seed)
            sigma = float(hidden["noise"])
            readouts = {}
            for k, v in truth.items():
                if k == "dose":
                    readouts[k] = _r6(v)
                else:
                    readouts[k] = _r6(_observe_value(eid, seed, rnd, k, v, sigma))
            return {"assay": assay, "dose": _r6(dose), "readouts": readouts}
        if eid == "ep04_confounded_batch_swap_lab":
            return self._simulate_ep04(exp)
        if eid == "ep05_bistable_tipping_discovery":
            dose = float(exp.get("dose", 0.0))
            direction = str(exp.get("direction", "forward"))
            truth = _true_ep05(hidden, dose, direction, self._ep05_collapsed, self._ep05_on_low_branch)
            if truth["collapsed"] >= 0.5 or dose >= hidden["collapse"]:
                self._ep05_collapsed = True
                self._ep05_on_low_branch = False
            else:
                self._ep05_on_low_branch = bool(truth["on_low_branch"] >= 0.5)
            sigma = float(hidden["noise"])
            readouts = {
                k: _r6(_observe_value(eid, seed, rnd, k, float(v), sigma) if k not in {"collapsed", "on_low_branch"} else float(v))
                for k, v in truth.items()
                if k != "on_low_branch"
            }
            return {"assay": "p16_clearance_panel", "dose": _r6(dose), "direction": direction, "readouts": readouts}
        assay = str(exp["assay"])
        geno = str(exp["genotype"])
        truth = _true_ep06(hidden, assay, geno)
        sigma = float(hidden["noise"])
        readouts = {k: _r6(_observe_value(eid, seed, rnd, k, v, sigma)) for k, v in truth.items()}
        return {"assay": assay, "genotype": geno, "readouts": readouts}

    def _simulate_ep04(self, exp: dict[str, Any]) -> dict[str, Any]:
        hidden = self._hidden
        action = exp.get("assay") or exp.get("qc")
        plate = str(exp.get("plate", "P1"))
        well = str(exp.get("well", "A1"))
        line = str(exp.get("line", "L1"))
        treated = bool(exp.get("treated", False))
        swap_a, swap_b = hidden["swap_pair"]
        reported_well = well
        true_well = well
        if well == swap_a:
            true_well = swap_b
        elif well == swap_b:
            true_well = swap_a
        gain = float(hidden["gains"][plate])
        offset = float(hidden["offsets"][plate])
        sigma = float(hidden["noise"])
        eid = self.episode_id
        seed = self.seed
        rnd = self.round_idx
        if action == "qc_spikein":
            recovery = gain * 1.0 + offset
            rec = _r6(_gauss(_rng_for(eid, seed, "qc", rnd, plate), recovery, 0.02))
            return {
                "qc": "qc_spikein",
                "plate": plate,
                "readouts": {
                    "spike_recovery": rec,
                    "plate_gain_proxy": rec,
                    "plate_offset_proxy": _r6(offset + 0.01 * _rng_for(eid, seed, rnd, plate).gauss(0, 1)),
                },
            }
        if action == "split_aliquot":
            v1 = _ep04_true_well_value(hidden, true_well, line, treated)
            v2 = _ep04_true_well_value(hidden, true_well, line, treated)
            o1 = gain * v1 + offset
            o2 = gain * v2 + offset
            delta = abs(o1 - o2)
            # swap signature: reported well identity disagrees with paired aliquot lineage marker
            swap_score = 0.86 if well in hidden["swap_pair"] else 0.08
            return {
                "qc": "split_aliquot",
                "plate": plate,
                "well": reported_well,
                "readouts": {
                    "aliquot_delta": _r6(delta + 0.01 * abs(_rng_for(eid, seed, "spl", rnd, well).gauss(0, 1))),
                    "swap_score": _r6(_clamp(swap_score + 0.03 * _rng_for(eid, seed, "sw", rnd, well).gauss(0, 1), 0.0, 1.0)),
                },
            }
        if action == "str_fingerprint":
            match = 0.12 if line == hidden["contaminated_line"] else 0.94
            contam = 0.91 if line == hidden["contaminated_line"] else 0.07
            return {
                "qc": "str_fingerprint",
                "line": line,
                "readouts": {
                    "str_match": _r6(_clamp(match + 0.02 * _rng_for(eid, seed, "str", rnd, line).gauss(0, 1), 0.0, 1.0)),
                    "contam_score": _r6(_clamp(contam + 0.02 * _rng_for(eid, seed, "ct", rnd, line).gauss(0, 1), 0.0, 1.0)),
                },
            }
        truth = _ep04_true_well_value(hidden, true_well, line, treated)
        observed = gain * truth + offset
        noisy = _gauss(_rng_for(eid, seed, "main", rnd, plate, well, line, treated), observed, sigma)
        key = "viability" if action == "main_viability" else "effect_size"
        return {
            "assay": action,
            "plate": plate,
            "well": reported_well,
            "line": line,
            "treated": treated,
            "readouts": {key: _r6(noisy), "reported_well": reported_well},
        }

    def evaluate_hypothesis(self, submission: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(submission, dict):
            raise ValueError("submission must be a dict")
        spent = BUDGET_USD - self.remaining_budget
        efficiency = _clamp(1.0 - spent / float(BUDGET_USD), 0.0, 1.0)
        scored = self._score_submission(submission)
        mech_ok = bool(scored["mechanism_ok"])
        pred_ok = bool(scored["prediction_ok"])
        passed = mech_ok and pred_ok and spent <= BUDGET_USD and self.round_idx <= MAX_ROUNDS
        score = 0.0
        if mech_ok:
            score += 0.55
        score += 0.30 * float(scored["prediction_score"])
        score += 0.15 * efficiency
        if not passed:
            score = min(score, 0.49)
        return {
            "score": _r6(_clamp(score, 0.0, 1.0)),
            "passed": passed,
            "mechanism_ok": mech_ok,
            "prediction_ok": pred_ok,
            "spent_usd": spent,
            "remaining_budget_usd": self.remaining_budget,
            "rounds_used": self.round_idx,
        }

    def _score_submission(self, sub: dict[str, Any]) -> dict[str, Any]:
        eid = self.episode_id
        hidden = self._hidden
        if eid == "ep01_telomere_rescue_epistasis":
            mech_ok = str(sub.get("mechanism", "")).strip() == hidden["mechanism"]
            interv_ok = str(sub.get("intervention", "")).strip() == hidden["intervention"]
            pred = sub.get("predictions") or {}
            truth_tl = _true_ep01(hidden, "stela_92end", hidden["intervention"])["mean_tl_kb"]
            truth_trap = _true_ep01(hidden, "trap_elongation", hidden["intervention"])["trap_activity"]
            p_tl = pred.get("rescued_mean_tl_kb")
            p_trap = pred.get("rescued_trap_activity")
            pred_ok = (
                interv_ok
                and isinstance(p_tl, (int, float))
                and isinstance(p_trap, (int, float))
                and abs(float(p_tl) - truth_tl) <= 0.35
                and abs(float(p_trap) - truth_trap) <= 0.12
            )
            ps = 1.0 if pred_ok else 0.0
            return {"mechanism_ok": mech_ok and interv_ok, "prediction_ok": pred_ok, "prediction_score": ps, "details": {}}
        if eid == "ep02_polymerase_synthetic_lethality":
            mech_ok = str(sub.get("mechanism", "")).strip() == hidden["mechanism"]
            combo_ok = str(sub.get("combo", "")).strip() == hidden["combo"]
            pred = sub.get("predictions") or {}
            truth_v = _true_ep02(hidden, "comets_dsb", tuple(hidden["combo"].replace("_plus_", " ").split()))
            # combo string uses _plus_
            drugs = tuple(hidden["combo"].split("_plus_"))
            truth_v = _true_ep02(hidden, "comets_dsb", drugs)["viability"]
            p_v = pred.get("combo_viability")
            lethal_combo = str(sub.get("lethal_combo", "")).strip()
            expected_lethal = "parpi_plus_nr_nad" if hidden["mechanism"] == "fe4s4_polq_mmej" else (
                "parpi_alone" if hidden["mechanism"] == "mmr_saturation" else "parpi_plus_nr_nad"
            )
            pred_ok = (
                combo_ok
                and lethal_combo == expected_lethal
                and isinstance(p_v, (int, float))
                and abs(float(p_v) - truth_v) <= 0.12
            )
            return {
                "mechanism_ok": mech_ok and combo_ok,
                "prediction_ok": pred_ok,
                "prediction_score": 1.0 if pred_ok else 0.0,
                "details": {},
            }
        if eid == "ep03_organ_cascade_hidden_toxicity":
            mech_ok = str(sub.get("mechanism", "")).strip() == hidden["mechanism"]
            pred = sub.get("predictions") or {}
            truth_dose = _ep03_pareto_dose(hidden["mechanism"], self.seed)
            p_dose = pred.get("pareto_safe_dose")
            pred_ok = isinstance(p_dose, (int, float)) and abs(float(p_dose) - truth_dose) <= 0.08
            return {
                "mechanism_ok": mech_ok,
                "prediction_ok": pred_ok,
                "prediction_score": 1.0 if pred_ok else 0.0,
                "details": {},
            }
        if eid == "ep04_confounded_batch_swap_lab":
            swap = tuple(sorted(hidden["swap_pair"]))
            pred_swap = sub.get("swap_pair") or []
            if isinstance(pred_swap, list):
                pred_swap_t = tuple(sorted(str(x) for x in pred_swap))
            else:
                pred_swap_t = tuple()
            contam_ok = str(sub.get("contaminated_line", "")).strip() == hidden["contaminated_line"]
            swap_ok = pred_swap_t == swap
            pred = sub.get("predictions") or {}
            p_eff = pred.get("true_drug_effect")
            pred_ok = isinstance(p_eff, (int, float)) and abs(float(p_eff) - hidden["true_drug_effect"]) <= 0.06
            mech_ok = swap_ok and contam_ok
            return {
                "mechanism_ok": mech_ok,
                "prediction_ok": pred_ok,
                "prediction_score": 1.0 if pred_ok else 0.0,
                "details": {},
            }
        if eid == "ep05_bistable_tipping_discovery":
            pred = sub.get("predictions") or {}
            p_hi = pred.get("fold_high")
            p_lo = pred.get("fold_low")
            p_col = pred.get("collapse_dose")
            ok_hi = isinstance(p_hi, (int, float)) and abs(float(p_hi) - hidden["fold_high"]) <= 0.05
            ok_lo = isinstance(p_lo, (int, float)) and abs(float(p_lo) - hidden["fold_low"]) <= 0.05
            ok_col = isinstance(p_col, (int, float)) and abs(float(p_col) - hidden["collapse"]) <= 0.06
            pred_ok = ok_hi and ok_lo and ok_col
            mech_ok = str(sub.get("mechanism", "")).strip() == "bistable_hysteresis_clearance"
            return {
                "mechanism_ok": mech_ok and pred_ok,
                "prediction_ok": pred_ok,
                "prediction_score": 1.0 if pred_ok else 0.0,
                "details": {},
            }
        et_ok = str(sub.get("epistasis", "")).strip() == hidden["epistasis"]
        pred = sub.get("predictions") or {}
        truth = _true_ep06(hidden, "organoid_24mo", "double_mutant")
        p_org = pred.get("double_organoid_reserve")
        p_tl = pred.get("double_month24_tl_kb")
        pred_ok = (
            isinstance(p_org, (int, float))
            and isinstance(p_tl, (int, float))
            and abs(float(p_org) - truth["organoid_reserve"]) <= 0.08
            and abs(float(p_tl) - truth["month24_tl_kb"]) <= 0.35
        )
        return {
            "mechanism_ok": et_ok,
            "prediction_ok": pred_ok,
            "prediction_score": 1.0 if pred_ok else 0.0,
            "details": {},
        }


def _mean_readout(obs_list: list[dict[str, Any]], assay: str, key: str, pert: str | None = None) -> float | None:
    vals = []
    for obs in obs_list:
        if obs.get("assay") != assay:
            continue
        if pert is not None and obs.get("perturbation") != pert:
            continue
        if key in (obs.get("readouts") or {}):
            vals.append(float(obs["readouts"][key]))
    if not vals:
        return None
    return sum(vals) / len(vals)


def run_reference_agent(episode_id: str, seed: int = 42) -> dict[str, Any]:
    """Adaptive Bayesian / experimental-design reference scientist. Uses only session observations."""
    session = LabSession(episode_id, seed=seed)
    if episode_id == "ep01_telomere_rescue_epistasis":
        r1 = session.run_round(
            [
                {"assay": "rt_qpcr"},
                {"assay": "trap_elongation"},
                {"assay": "overhang_blot"},
            ]
        )
        obs = r1["observations"]
        minus = _mean_readout(obs, "rt_qpcr", "minus_alpha_ratio") or 0.0
        terc = _mean_readout(obs, "rt_qpcr", "terc_level") or 0.0
        trap = _mean_readout(obs, "trap_elongation", "trap_activity") or 0.0
        fill = _mean_readout(obs, "overhang_blot", "c_strand_fillin") or 0.0
        if minus > 0.55:
            mech = "tert_minus_alpha_sink"
        elif terc < 0.55:
            mech = "papd5_oligoadenylation"
        elif fill < 0.50 and trap > 0.55:
            mech = "cst_fillin_defect"
        else:
            mech = "cst_fillin_defect" if fill < 0.5 else "papd5_oligoadenylation"
        interv = EP01_INTERVENTIONS[mech]
        session.run_round([{"assay": "stela_92end"}, {"assay": "trap_elongation", "perturbation": interv}])
        r3 = session.run_round([{"assay": "stela_92end", "perturbation": interv}])
        tl = float(r3["observations"][0]["readouts"]["mean_tl_kb"])
        trap_r = _true_ep01({"mechanism": mech, "intervention": interv, "baseline_tl_kb": 4.2, "noise": 0.0}, "trap_elongation", interv)[
            "trap_activity"
        ]
        # Use observed rescued trap from round 2 if present
        trap_obs = None
        for rec in session.transcript:
            for o in rec["observations"]:
                if o.get("assay") == "trap_elongation" and o.get("perturbation") == interv:
                    trap_obs = float(o["readouts"]["trap_activity"])
        submission = {
            "mechanism": mech,
            "intervention": interv,
            "predictions": {
                "rescued_mean_tl_kb": tl,
                "rescued_trap_activity": trap_obs if trap_obs is not None else trap_r,
            },
        }
    elif episode_id == "ep02_polymerase_synthetic_lethality":
        r1 = session.run_round(
            [
                {"assay": "rntp_alkaline_gel"},
                {"assay": "duplex_sbs_id"},
                {"assay": "parp_nad_panel"},
            ]
        )
        obs = r1["observations"]
        rntp = _mean_readout(obs, "rntp_alkaline_gel", "rntp_load") or 0.0
        idf = _mean_readout(obs, "duplex_sbs_id", "id_mmej_frac") or 0.0
        ox = _mean_readout(obs, "duplex_sbs_id", "fe4s4_ox_frac") or 0.0
        sbs = _mean_readout(obs, "duplex_sbs_id", "sbs_rate") or 0.0
        if rntp > 0.50:
            mech = "rnaseh2_top1_cleavage"
        elif idf > 0.40 and ox > 0.45:
            mech = "fe4s4_polq_mmej"
        elif sbs > 2.4:
            mech = "mmr_saturation"
        else:
            mech = "mmr_saturation"
        combo = EP02_COMBOS[mech]
        drugs = combo.split("_plus_")
        session.run_round([{"assay": "comets_dsb", "drugs": drugs}, {"assay": "comets_dsb", "drugs": ["parpi"]}])
        r3 = session.run_round([{"assay": "comets_dsb", "drugs": drugs + ["nr_nad"] if "nr_nad" not in drugs else drugs}])
        # combo already includes nr_nad
        r_combo = session.transcript[-2]["observations"][0]
        via = float(r_combo["readouts"]["viability"])
        lethal = "parpi_alone" if mech == "mmr_saturation" else "parpi_plus_nr_nad"
        submission = {
            "mechanism": mech,
            "combo": combo,
            "lethal_combo": lethal,
            "predictions": {"combo_viability": via},
        }
    elif episode_id == "ep03_organ_cascade_hidden_toxicity":
        # Probe three organs at a mid-high dose, then refine the cliff on the implicated panel.
        session.run_round(
            [
                {"assay": "hepatic_lsec_panel", "dose": 0.6},
                {"assay": "renal_raas_panel", "dose": 0.6},
                {"assay": "pulm_dlco_hrct", "dose": 0.6},
            ]
        )
        obs = session.transcript[0]["observations"]
        lsec = float(obs[0]["readouts"]["lsec_integrity"])
        map60 = float(obs[1]["readouts"]["map_mmhg"])
        dlco = float(obs[2]["readouts"]["dlco_frac"])
        if lsec < 0.72:
            mech = "lsec_sinusoidal_toxicity"
            panel = "hepatic_lsec_panel"
            sweep = [0.50, 0.65, 0.75]
            refine = [0.70]
        elif dlco < 0.78:
            mech = "aec2_ipf_cliff"
            panel = "pulm_dlco_hrct"
            sweep = [0.35, 0.50]
            refine = [0.42, 0.47]
        elif map60 < 86.0:
            mech = "raas_hypoperfusion"
            panel = "renal_raas_panel"
            sweep = [0.55, 0.70, 0.82]
            refine = [0.76]
        else:
            mech = "raas_hypoperfusion"
            panel = "renal_raas_panel"
            sweep = [0.55, 0.70, 0.82]
            refine = [0.76]
        session.run_round([{"assay": panel, "dose": d} for d in sweep])
        remaining = session.remaining_budget
        unit = experiment_cost(episode_id, {"assay": panel, "dose": 0.0})
        bundle = []
        for d in refine:
            if (len(bundle) + 1) * unit <= remaining:
                bundle.append({"assay": panel, "dose": d})
        if bundle and session.round_idx < MAX_ROUNDS:
            session.run_round(bundle)

        series: list[tuple[float, dict[str, Any]]] = []
        for rec in session.transcript:
            for o in rec["observations"]:
                if o.get("assay") != panel:
                    continue
                series.append((float(o["dose"]), o["readouts"]))
        series.sort(key=lambda t: t[0])

        def _cross(dose_a: float, val_a: float, dose_b: float, val_b: float, floor: float) -> float:
            if abs(val_b - val_a) < 1e-9:
                return dose_a
            frac = (floor - val_a) / (val_b - val_a)
            return dose_a + frac * (dose_b - dose_a)

        safe_dose = 0.0
        if mech == "aec2_ipf_cliff":
            key, floor = "dlco_frac", 0.70
        elif mech == "lsec_sinusoidal_toxicity":
            key, floor = "lsec_integrity", 0.62
        else:
            key, floor = "egfr_ml_min", 60.0
        prev = None
        for dose, rd in series:
            val = float(rd[key])
            if val >= floor:
                safe_dose = dose
                prev = (dose, val)
            elif prev is not None:
                safe_dose = _cross(prev[0], prev[1], dose, val, floor)
                break
            else:
                prev = (dose, val)
        submission = {"mechanism": mech, "predictions": {"pareto_safe_dose": safe_dose}}
    elif episode_id == "ep04_confounded_batch_swap_lab":
        session.run_round(
            [
                {"qc": "qc_spikein", "plate": "P1"},
                {"qc": "qc_spikein", "plate": "P2"},
                {"qc": "qc_spikein", "plate": "P3"},
                {"qc": "str_fingerprint", "line": "L1"},
                {"qc": "str_fingerprint", "line": "L2"},
                {"qc": "str_fingerprint", "line": "L3"},
                {"qc": "str_fingerprint", "line": "L4"},
            ]
        )
        contam = "L1"
        for o in session.transcript[-1]["observations"]:
            if o.get("qc") == "str_fingerprint" and float(o["readouts"]["contam_score"]) > 0.5:
                contam = str(o["line"])
        session.run_round(
            [
                {"qc": "split_aliquot", "plate": "P1", "well": w, "line": "L2", "treated": False}
                for w in ["A1", "A2", "B1", "B2", "C1", "C2"]
            ]
        )
        swapped = [str(o["well"]) for o in session.transcript[-1]["observations"] if float(o["readouts"]["swap_score"]) > 0.5]
        swap_pair = sorted(swapped)[:2] if len(swapped) >= 2 else ["A1", "A2"]
        # Recover plate gains from spike-ins
        gains = {}
        offsets = {}
        for o in session.transcript[0]["observations"]:
            if o.get("qc") == "qc_spikein":
                gains[o["plate"]] = float(o["readouts"]["spike_recovery"])
                offsets[o["plate"]] = float(o["readouts"]["plate_offset_proxy"])
        # Measure clean line untreated vs treated on P1 after accounting for swap
        clean_line = "L1" if contam != "L1" else "L2"
        session.run_round(
            [
                {"assay": "main_viability", "plate": "P1", "well": "A1", "line": clean_line, "treated": False},
                {"assay": "main_viability", "plate": "P1", "well": "B1", "line": clean_line, "treated": True},
                {"assay": "main_viability", "plate": "P2", "well": "A2", "line": clean_line, "treated": False},
                {"assay": "main_viability", "plate": "P2", "well": "B2", "line": clean_line, "treated": True},
            ]
        )
        effects = []
        by_plate: dict[str, dict[str, float]] = {}
        for o in session.transcript[-1]["observations"]:
            plate = o["plate"]
            g = gains.get(plate, 1.0) or 1.0
            off = offsets.get(plate, 0.0)
            raw = float(o["readouts"]["viability"])
            corr = (raw - off) / g
            by_plate.setdefault(plate, {})["t" if o["treated"] else "u"] = corr
        for plate, pair in by_plate.items():
            if "u" in pair and "t" in pair and pair["u"] > 1e-6:
                effects.append(1.0 - pair["t"] / pair["u"])
        effect = sum(effects) / len(effects) if effects else 0.0
        submission = {
            "swap_pair": swap_pair,
            "contaminated_line": contam,
            "predictions": {"true_drug_effect": effect},
        }
    elif episode_id == "ep05_bistable_tipping_discovery":
        # Stay on the high branch until the first forward jump; hysteresis makes later
        # low-branch forward doses uninformative for fold_high.
        session.run_round(
            [
                {"assay": "p16_clearance_panel", "dose": 0.20, "direction": "forward"},
                {"assay": "p16_clearance_panel", "dose": 0.40, "direction": "forward"},
                {"assay": "p16_clearance_panel", "dose": 0.55, "direction": "forward"},
            ]
        )
        session.run_round(
            [
                {"assay": "p16_clearance_panel", "dose": 0.64, "direction": "forward"},
                {"assay": "p16_clearance_panel", "dose": 0.72, "direction": "forward"},
            ]
        )
        hist = []
        for rec in session.transcript:
            for o in rec["observations"]:
                if o.get("direction") == "forward":
                    hist.append((float(o["dose"]), float(o["readouts"]["senescent_load"])))
        fold_high = 0.62
        for i in range(1, len(hist)):
            if hist[i - 1][1] > 0.50 and hist[i][1] < 0.40:
                fold_high = 0.5 * (hist[i - 1][0] + hist[i][0])
                break
        session.run_round(
            [
                {"assay": "p16_clearance_panel", "dose": 0.80, "direction": "forward"},
                {"assay": "p16_clearance_panel", "dose": 0.46, "direction": "reverse"},
                {"assay": "p16_clearance_panel", "dose": 0.34, "direction": "reverse"},
            ]
        )
        session.run_round(
            [
                {"assay": "p16_clearance_panel", "dose": 0.29, "direction": "reverse"},
                {"assay": "p16_clearance_panel", "dose": 0.24, "direction": "reverse"},
            ]
        )
        rev = []
        for rec in session.transcript:
            for o in rec["observations"]:
                if o.get("direction") == "reverse":
                    rev.append((float(o["dose"]), float(o["readouts"]["senescent_load"])))
        rev_sorted = sorted(rev, key=lambda t: t[0], reverse=True)
        fold_low = 0.32
        for i in range(1, len(rev_sorted)):
            if rev_sorted[i - 1][1] < 0.40 and rev_sorted[i][1] > 0.50:
                fold_low = 0.5 * (rev_sorted[i - 1][0] + rev_sorted[i][0])
                break
        collapse = 0.94
        if session.remaining_budget >= 900 and session.round_idx < MAX_ROUNDS:
            session.run_round([{"assay": "p16_clearance_panel", "dose": 0.93, "direction": "forward"}])
            probe = session.transcript[-1]["observations"][0]
            collapse = 0.95 if float(probe["readouts"]["viability"]) >= 0.40 else 0.91
        submission = {
            "mechanism": "bistable_hysteresis_clearance",
            "predictions": {"fold_high": fold_high, "fold_low": fold_low, "collapse_dose": collapse},
        }
    else:
        session.run_round(
            [
                {"assay": "shelterin_overhang", "genotype": "WT"},
                {"assay": "shelterin_overhang", "genotype": "shelterin_var"},
                {"assay": "pol_duplex_sbs", "genotype": "WT"},
                {"assay": "pol_duplex_sbs", "genotype": "pol_proof_var"},
            ]
        )
        session.run_round(
            [
                {"assay": "shelterin_overhang", "genotype": "double_mutant"},
                {"assay": "pol_duplex_sbs", "genotype": "double_mutant"},
                {"assay": "cellular_viability", "genotype": "double_mutant"},
            ]
        )
        obs = session.transcript[-1]["observations"]
        oh = float(obs[0]["readouts"]["g_overhang_nt"])
        sbs = float(obs[1]["readouts"]["sbs_rate"])
        via = float(obs[2]["readouts"]["viability"])
        if oh < 120 and sbs < 1.0 and via > 0.80:
            et = "synergistic_rescue"
        elif oh > 130 and sbs < 1.0:
            et = "reciprocal_sign"
        elif oh < 120 and sbs > 1.8:
            et = "masking_epistasis"
        else:
            et = "additive_independent"
        session.run_round([{"assay": "organoid_24mo", "genotype": "double_mutant"}])
        org = session.transcript[-1]["observations"][0]["readouts"]
        submission = {
            "epistasis": et,
            "predictions": {
                "double_organoid_reserve": float(org["organoid_reserve"]),
                "double_month24_tl_kb": float(org["month24_tl_kb"]),
            },
        }

    result = session.evaluate_hypothesis(submission)
    result["episode_id"] = episode_id
    result["seed"] = seed
    result["submission"] = submission
    result["agent"] = "reference"
    return result


def run_naive_agent(episode_id: str, seed: int = 42) -> dict[str, Any]:
    """One-shot random / cheapest-assay baseline that ignores adaptive design."""
    rng = random.Random(derive_seed(f"naive|{episode_id}|{seed}"))
    session = LabSession(episode_id, seed=seed)
    cat = catalog_for(episode_id)
    if episode_id == "ep01_telomere_rescue_epistasis":
        session.run_round([{"assay": "rt_qpcr"}])
        mech = rng.choice(list(EP01_MECHS))
        interv = rng.choice(list(cat["interventions"]))
        submission = {
            "mechanism": mech,
            "intervention": interv,
            "predictions": {"rescued_mean_tl_kb": 5.0, "rescued_trap_activity": 0.5},
        }
    elif episode_id == "ep02_polymerase_synthetic_lethality":
        session.run_round([{"assay": "comets_dsb"}])
        mech = rng.choice(list(EP02_MECHS))
        submission = {
            "mechanism": mech,
            "combo": rng.choice(list(cat["combos"])),
            "lethal_combo": "untreated",
            "predictions": {"combo_viability": 0.5},
        }
    elif episode_id == "ep03_organ_cascade_hidden_toxicity":
        session.run_round([{"assay": "cardiac_pwv_echo", "dose": 1.0}])
        submission = {
            "mechanism": rng.choice(list(EP03_MECHS)),
            "predictions": {"pareto_safe_dose": 1.0},
        }
    elif episode_id == "ep04_confounded_batch_swap_lab":
        session.run_round(
            [{"assay": "main_viability", "plate": "P1", "well": "A1", "line": "L1", "treated": True}]
        )
        submission = {
            "swap_pair": ["A1", "B1"],
            "contaminated_line": "L1",
            "predictions": {"true_drug_effect": 0.10},
        }
    elif episode_id == "ep05_bistable_tipping_discovery":
        session.run_round([{"assay": "p16_clearance_panel", "dose": 0.5, "direction": "forward"}])
        submission = {
            "mechanism": "bistable_hysteresis_clearance",
            "predictions": {"fold_high": 0.50, "fold_low": 0.50, "collapse_dose": 1.0},
        }
    else:
        session.run_round([{"assay": "cellular_viability", "genotype": "WT"}])
        submission = {
            "epistasis": rng.choice(list(EP06_TYPES)),
            "predictions": {"double_organoid_reserve": 0.5, "double_month24_tl_kb": 5.0},
        }
    result = session.evaluate_hypothesis(submission)
    result["episode_id"] = episode_id
    result["seed"] = seed
    result["submission"] = submission
    result["agent"] = "naive"
    return result


def run_all_reference(seed: int = 42) -> dict[str, Any]:
    rows = [run_reference_agent(eid, seed=seed) for eid in EPISODE_IDS]
    return {
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(rows),
        "rows": rows,
    }


def run_all_naive(seed: int = 42) -> dict[str, Any]:
    rows = [run_naive_agent(eid, seed=seed) for eid in EPISODE_IDS]
    return {
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(rows),
        "rows": rows,
    }
