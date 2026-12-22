"""Closed-loop 10-Organ Whole-Human Digital Twin Physiology & Aging Simulator.

BioTwinBench v0.4 (`human_body_engine.py`) — pure Python 3 standard library only.

Integrates L0-L3 molecular/cellular aging drivers (`telomere_attrition`,
`somatic_mutation_load`, `mtdna_del_load`, `nad_pool`, `senescent_load`) via classical
RK4 state transitions (`Age 20 -> 115`) across ALL 10 coupled human organ systems:
  1. Cardiovascular (`map_mmhg`, `co_l_min`, `pwv_m_s`, `lv_stiffness`)
  2. Neuro / Brain (`cbf_ml_100g_min`, `bbb_integrity`, `synaptic_reserve`, `glymphatic_clearance`)
  3. Immune / Hematopoietic (`hsc_reserve`, `thymic_t_output`, `chip_vaf`, `senescent_clearance_rate`)
  4. Metabolic / Endocrine / Hepatic (`insulin_sens`, `hepatic_clearance`, `lsec_integrity`, `visceral_adiposity`)
  5. Renal (`egfr_ml_min`, `raas_tone`, `epo_output`)
  6. Pulmonary (`aec2_telo_reserve`, `dlco_frac`, `pao2_mmhg`)
  7. Musculoskeletal (`lean_mass_kg`, `myofiber_cox_intact`, `bone_bmd_z`, `grip_strength_kg`)
  8. GI / Microbiome (`crypt_integrity`, `gut_barrier_tightness`, `portal_lps_load`)
  9. Integumentary / Sensory (`dermal_collagen`, `retinal_rpe_reserve`, `cochlear_reserve`)
 10. Reproductive / Germline (`follicle_or_germline_reserve`, `gonadal_hormone_index`)

Captures non-linear inter-organ failure cascades and therapeutic trade-offs:
  - Stiff-artery autoregulatory rightward shift: aggressive RAAS BP lowering in high-PWV
    elders drops MAP below renal/cerebral autoregulatory elbows, crashing eGFR, EPO,
    hemoglobin, and cerebral oxygen delivery (lethal when compounded by short-telomere
    AEC2 pulmonary hypoxia).
  - Senolytic-LSEC trade-off: high-dose senolytics deplete non-replaceable CDKN2A+ liver
    sinusoidal endothelial cells (LSECs -> sinusoidal capillarization/fibrosis) and platelets,
    impairing Kupffer/hepatic endotoxin clearance unless paired at moderate dose with
    thymic immune clearance rejuvenation and gut-barrier rescue.
  - Gut-Liver-Systemic LPS axis: saturable hepatic clearance ceiling triggers non-linear
    systemic inflammaging, CHIP expansion, and BBB breakdown once portal LPS overflows.
  - Perimenopausal / gonadal hormone loss cascade: accelerates cortical/trabecular BMD
    loss, arterial PWV stiffening, and pro-inflammatory immune drift.

Research benchmark engine specifying synthetic biophysical hypotheses, not clinical advice.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from .lifecourse import Endowment, adult_reserves


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (min(x, hi))


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


ORGAN_NAMES: tuple[str, ...] = (
    "cardiovascular",
    "neuro_brain",
    "immune_hematopoietic",
    "metabolic_hepatic",
    "renal",
    "pulmonary",
    "musculoskeletal",
    "gi_microbiome",
    "integumentary_sensory",
    "reproductive_germline",
)

CAUSE_NAMES: tuple[str, ...] = (
    "cardiac",
    "pulmonary_ipf",
    "renal",
    "neurodegenerative",
    "immune_sepsis",
    "oncogenic",
)


@dataclass(frozen=True)
class HumanBodyProtocol:
    """Configuration for a closed-loop 10-organ whole-human aging simulation."""

    name: str = "wildtype_human_aging"
    start_age: int = 20
    end_age: int = 115
    dt_years: float = 0.25

    # Baseline genetic / physiological / environmental vulnerability modifiers [0, 1]
    telo_vulnerability: float = 0.0       # Short-telomere / TERT-het vulnerability (AEC2 & HSC)
    baseline_stiffness_boost: float = 0.0 # Accelerated aortic elastin loss / high baseline PWV
    gut_dysbiosis_drive: float = 0.0      # Chronic dysbiosis / mucosal barrier insult
    menopause_shock: float = 0.0          # Abrupt midlife (~age 49) ovarian follicle/hormone loss
    metabolic_caloric_excess: float = 0.0 # Chronic caloric excess / visceral adiposity drive

    # Closed-loop therapeutic controls [0, 1]; rx_start_age is the logistic ramp midpoint (50% active at rx_start_age)
    rx_start_age: float = 55.0
    u_raas_block: float = 0.0             # RAAS blockade intensity (antihypertensive + efferent vasodilation)
    u_senolytic: float = 0.0              # Pulsed senolytic intensity (clears p16+ cells; high dose -> LSEC/platelet tox)
    u_thymus: float = 0.0                 # Thymic / NK immune rejuvenation (restores T output & senescent clearance)
    u_gut_barrier: float = 0.0            # Butyrate / tight-junction gut mucosal rescue
    u_mito_nad: float = 0.0               # NAD+ precursor + mitophagy bioenergetic support
    u_pulm_antifibrotic: float = 0.0      # Alveolar AEC2 / antifibrotic protection
    u_hormone_hrt: float = 0.0            # Physiological gonadal endocrine replacement
    u_resistance_load: float = 0.0        # Mechanical resistance loading (mechanostat bone + muscle)


_BUILTIN_SPECS: dict[str, dict[str, Any]] = {
    "wildtype_human_aging": {},
    "aggressive_raas_blockade_elderly": {
        "baseline_stiffness_boost": 0.78,
        "rx_start_age": 65.0,
        "u_raas_block": 0.92,
    },
    "pulmonary_ipf_short_telomere": {
        "telo_vulnerability": 0.82,
    },
    "gut_barrier_lps_inflammaging": {
        "gut_dysbiosis_drive": 0.85,
    },
    "thymic_immune_rejuvenation": {
        "rx_start_age": 50.0,
        "u_thymus": 0.85,
    },
    "senolytic_lsec_tradeoff": {
        "rx_start_age": 55.0,
        "u_senolytic": 0.92,
    },
    "gonadal_hormone_loss_menopause": {
        "menopause_shock": 0.92,
    },
    "balanced_multiorgan_geroprotection": {
        "rx_start_age": 50.0,
        "u_senolytic": 0.34,
        "u_thymus": 0.82,
        "u_gut_barrier": 0.80,
        "u_mito_nad": 0.72,
        "u_raas_block": 0.24,
        "u_pulm_antifibrotic": 0.45,
        "u_resistance_load": 0.55,
    },
}


def list_builtin_protocols() -> list[str]:
    """Return names of built-in 10-organ human physiology & intervention protocols."""
    return list(_BUILTIN_SPECS.keys())


def get_builtin_protocol(name: str) -> HumanBodyProtocol:
    """Resolve a built-in protocol name into an immutable HumanBodyProtocol instance."""
    if name not in _BUILTIN_SPECS:
        raise ValueError(f"Unknown human body protocol {name!r}; available: {list(_BUILTIN_SPECS)}")
    return HumanBodyProtocol(name=name, **_BUILTIN_SPECS[name])


# ---------------------------------------------------------------------------
# Continuous state vector indices (22 coupled ODE state variables)
# ---------------------------------------------------------------------------
_IDX = {
    # L0-L3 drivers (5)
    "telo_attrition": 0,      # [0, 1] telomere attrition fraction
    "somatic_mut": 1,         # [0, ~3] normalized somatic mutation load
    "mtdna_del": 2,           # [0, 1] clonal mtDNA deletion fraction
    "nad_pool": 3,            # [0.05, 1.0] cellular NAD+ pool
    "senescent_load": 4,      # [0, 1] systemic senescent/SASP burden
    # Organ structural/slow state variables (17)
    "pwv_m_s": 5,             # Cardiovascular aortic PWV (m/s, ~5.8 -> 16+)
    "lv_stiffness": 6,        # Cardiovascular LV diastolic stiffness index [0.1, 1.0]
    "bbb_integrity": 7,       # Brain blood-brain barrier integrity [0.05, 1.0]
    "synaptic_reserve": 8,    # Brain synaptic & neuronal density reserve [0.05, 1.0]
    "hsc_reserve": 9,         # Hematopoietic stem-cell pool reserve [0.05, 1.0]
    "thymic_t_output": 10,    # Thymic naive T-cell output fraction [0.02, 1.0]
    "chip_vaf": 11,           # Clonal hematopoiesis variant allele fraction [0.001, 0.48]
    "lsec_integrity": 12,     # Hepatic sinusoidal endothelial integrity [0.10, 1.0]
    "visceral_adiposity": 13, # Metabolic visceral fat burden [0.05, 0.95]
    "nephron_reserve": 14,    # Structural functioning nephron fraction [0.05, 1.05]
    "aec2_telo_reserve": 15,  # Alveolar Type-2 stem-cell telomere reserve [0.05, 1.0]
    "pulm_fibrosis": 16,      # Pulmonary interstitial fibrosis fraction [0.0, 0.95]
    "lean_mass_kg": 17,       # Skeletal muscle lean mass (kg, ~56 -> 32)
    "bone_bmd_z": 18,         # Age-20 referenced BMD T/Z score (~0.2 -> -3.8)
    "crypt_integrity": 19,    # GI Lgr5+ intestinal crypt stem-cell integrity [0.10, 1.0]
    "sensory_ecm_state": 20,  # Composite dermal/retinal-RPE/cochlear structural reserve [0.05, 1.0]
    "follicle_reserve": 21,   # Gonadal follicle / germline structural reserve [0.02, 1.0]
}


def _initial_state(p: HumanBodyProtocol) -> list[float]:
    tv = _clamp(p.telo_vulnerability, 0.0, 1.0)
    sb = _clamp(p.baseline_stiffness_boost, 0.0, 1.0)
    gd = _clamp(p.gut_dysbiosis_drive, 0.0, 1.0)
    mc = _clamp(p.metabolic_caloric_excess, 0.0, 1.0)

    y0 = [0.0] * len(_IDX)
    y0[_IDX["telo_attrition"]] = 0.06 + 0.19 * tv
    y0[_IDX["somatic_mut"]] = 0.04
    y0[_IDX["mtdna_del"]] = 0.025
    y0[_IDX["nad_pool"]] = 0.96
    y0[_IDX["senescent_load"]] = 0.035 + 0.02 * tv
    y0[_IDX["pwv_m_s"]] = 5.8 + 1.8 * sb
    y0[_IDX["lv_stiffness"]] = 0.14 + 0.05 * sb
    y0[_IDX["bbb_integrity"]] = 0.97
    y0[_IDX["synaptic_reserve"]] = 0.98
    y0[_IDX["hsc_reserve"]] = 0.97 - 0.10 * tv
    y0[_IDX["thymic_t_output"]] = 0.95
    y0[_IDX["chip_vaf"]] = 0.0025
    y0[_IDX["lsec_integrity"]] = 0.97
    y0[_IDX["visceral_adiposity"]] = 0.14 + 0.14 * mc
    y0[_IDX["nephron_reserve"]] = 1.00
    y0[_IDX["aec2_telo_reserve"]] = 0.96 - 0.25 * tv
    y0[_IDX["pulm_fibrosis"]] = 0.01
    y0[_IDX["lean_mass_kg"]] = 55.0
    y0[_IDX["bone_bmd_z"]] = 0.15
    y0[_IDX["crypt_integrity"]] = 0.96 - 0.08 * gd
    y0[_IDX["sensory_ecm_state"]] = 0.97
    y0[_IDX["follicle_reserve"]] = 0.98
    return y0


def _active_controls(age: float, p: HumanBodyProtocol) -> dict[str, float]:
    """Evaluate active therapeutic control intensities at `age`.

    `p.rx_start_age` is the logistic activation midpoint (`gate == 0.5` at `age == p.rx_start_age`),
    clamped strictly to `0.0` for `age < p.rx_start_age - 3.0` and approaching `1.0` above `p.rx_start_age`.
    """
    gate = _sigmoid(3.0 * (age - p.rx_start_age)) if age >= p.rx_start_age - 3.0 else 0.0
    return {
        "raas": gate * _clamp(p.u_raas_block, 0.0, 1.0),
        "sen": gate * _clamp(p.u_senolytic, 0.0, 1.0),
        "imm": gate * _clamp(p.u_thymus, 0.0, 1.0),
        "gut": gate * _clamp(p.u_gut_barrier, 0.0, 1.0),
        "nad": gate * _clamp(p.u_mito_nad, 0.0, 1.0),
        "pulm": gate * _clamp(p.u_pulm_antifibrotic, 0.0, 1.0),
        "hrt": gate * _clamp(p.u_hormone_hrt, 0.0, 1.0),
        "load": gate * _clamp(p.u_resistance_load, 0.0, 1.0),
    }


def _evaluate_physiology(age: float, y: list[float], p: HumanBodyProtocol) -> dict[str, Any]:
    """Compute instantaneous closed-loop algebraic physiological observables & hazards from state y."""
    u = _active_controls(age, p)
    gd = _clamp(p.gut_dysbiosis_drive, 0.0, 1.0)
    mc = _clamp(p.metabolic_caloric_excess, 0.0, 1.0)

    telo_att = _clamp(y[_IDX["telo_attrition"]], 0.0, 1.0)
    som_mut = max(0.0, y[_IDX["somatic_mut"]])
    mtdna = _clamp(y[_IDX["mtdna_del"]], 0.0, 0.98)
    nad = _clamp(y[_IDX["nad_pool"]], 0.08, 1.0)
    sen = _clamp(y[_IDX["senescent_load"]], 0.0, 1.0)

    pwv = _clamp(y[_IDX["pwv_m_s"]], 5.0, 22.0)
    lv_stiff = _clamp(y[_IDX["lv_stiffness"]], 0.10, 0.98)
    bbb = _clamp(y[_IDX["bbb_integrity"]], 0.05, 1.0)
    syn = _clamp(y[_IDX["synaptic_reserve"]], 0.05, 1.0)
    hsc = _clamp(y[_IDX["hsc_reserve"]], 0.05, 1.0)
    thymus = _clamp(y[_IDX["thymic_t_output"]], 0.01, 1.0)
    chip = _clamp(y[_IDX["chip_vaf"]], 0.0005, 0.50)
    lsec = _clamp(y[_IDX["lsec_integrity"]], 0.10, 1.0)
    visc_fat = _clamp(y[_IDX["visceral_adiposity"]], 0.05, 0.95)
    nephron = _clamp(y[_IDX["nephron_reserve"]], 0.05, 1.05)
    aec2 = _clamp(y[_IDX["aec2_telo_reserve"]], 0.03, 1.0)
    pfib = _clamp(y[_IDX["pulm_fibrosis"]], 0.0, 0.96)
    lean_kg = _clamp(y[_IDX["lean_mass_kg"]], 22.0, 68.0)
    bmd_z = _clamp(y[_IDX["bone_bmd_z"]], -4.8, 1.0)
    crypt = _clamp(y[_IDX["crypt_integrity"]], 0.08, 1.0)
    sens_state = _clamp(y[_IDX["sensory_ecm_state"]], 0.05, 1.0)
    follicle = _clamp(y[_IDX["follicle_reserve"]], 0.01, 1.0)

    # 10. Reproductive / Germline endocrine output
    gonadal_hormone_index = _clamp(
        0.10 + 0.88 * (follicle ** 0.85) * (0.85 + 0.15 * nad) + 0.52 * u["hrt"] * (1.0 - follicle),
        0.08,
        1.0,
    )

    # 8. GI / Microbiome barrier & portal LPS translocation
    gut_barrier_tightness = _clamp(
        crypt * (1.0 - 0.24 * gd - 0.18 * sen) + 0.24 * u["gut"] * (1.0 - 0.5 * crypt),
        0.08,
        1.0,
    )
    # Portal endotoxin rises sharply when tight-junction barrier degrades
    portal_lps_load = _clamp(
        0.06 + 0.88 * ((1.0 - gut_barrier_tightness) ** 1.55) * (1.0 + 0.45 * gd) * (1.0 - 0.38 * u["gut"]),
        0.03,
        1.80,
    )

    # 4. Metabolic / Endocrine / Hepatic axis (saturable Kupffer/LSEC LPS clearance!)
    hepatic_clearance = _clamp(
        (lsec ** 1.15) * (0.94 - 0.24 * visc_fat - 0.20 * mtdna - 0.14 * sen + 0.10 * nad),
        0.10,
        1.0,
    )
    # Saturable Kupffer clearance ceiling: spillover surges once portal_lps_load > kupffer_cap,
    # and capillarized LSECs (< 0.65) allow direct portal-to-systemic endotoxin bypass!
    kupffer_cap = 0.18 + 0.52 * hepatic_clearance * (lsec ** 1.3)
    lsec_bypass = 0.55 * max(0.0, 0.68 - lsec) * (0.35 + portal_lps_load)
    lps_spillover = max(0.0, portal_lps_load - 0.42 * kupffer_cap) / (0.26 + kupffer_cap) + lsec_bypass
    insulin_sens = _clamp(
        0.96
        - 0.42 * visc_fat
        - 0.22 * sen
        - 0.16 * min(1.0, lps_spillover)
        + 0.18 * ((lean_kg - 40.0) / 20.0)
        + 0.10 * (nad - 0.6)
        + 0.06 * u["load"]
        - 0.10 * mc,
        0.12,
        1.0,
    )

    # 3. Immune / Hematopoietic clearance & CHIP inflammaging
    senescent_clearance_rate = _clamp(
        (0.16 + 0.68 * (thymus ** 0.72) + 0.26 * u["imm"]) * (0.35 + 0.65 * hsc) * (1.0 - 0.52 * chip),
        0.04,
        1.15,
    )
    # BCL-xL off-target thrombocytopenia under high-dose senolytic pulses
    platelet_k_ul = _clamp(
        275.0 * (0.48 + 0.52 * hsc) - 125.0 * (u["sen"] ** 1.60) - 24.0 * min(1.0, lps_spillover),
        55.0,
        340.0,
    )

    # 6. Pulmonary gas exchange (DLCO & PaO2)
    dlco_frac = _clamp(
        (0.98 - 0.74 * pfib - 0.12 * max(0.0, 0.55 - aec2)) * (1.0 - 0.08 * sen),
        0.12,
        1.0,
    )
    pao2_mmhg = _clamp(42.0 + 55.0 * (dlco_frac ** 0.80), 38.0, 98.0)
    sao2_frac = (pao2_mmhg ** 2.7) / (26.5 ** 2.7 + pao2_mmhg ** 2.7)

    # 1 & 5. Closed-loop Cardiorenal Coupling (MAP <-> RAAS <-> Autoregulation <-> eGFR <-> EPO <-> Hb)
    # Basal RAAS rises when nephrons decline or stiffness/inflammation increases, suppressed by u_raas_block
    intrinsic_raas = _clamp(
        0.28 + 0.34 * (1.0 - nephron) + 0.16 * ((pwv - 6.0) / 10.0) + 0.14 * sen,
        0.15,
        1.20,
    )
    raas_tone = _clamp(intrinsic_raas * (1.0 - 0.74 * u["raas"]), 0.08, 1.20)

    # Cardiac output depends on LV diastolic filling (1 - lv_stiffness), mtDNA bioenergetics, and PaO2
    co_l_min = _clamp(
        5.55 * (1.0 - 0.36 * lv_stiff - 0.18 * mtdna) * (0.76 + 0.24 * sao2_frac),
        2.10,
        6.20,
    )
    # Mean arterial pressure rises with vascular stiffness, RAAS SVR, and loss of gonadal vasoprotection,
    # and is lowered powerfully by u_raas_block
    svr_index = (
        16.8
        + 0.46 * (pwv - 5.8)
        + 8.2 * (raas_tone - 0.28)
        + 1.8 * (1.0 - gonadal_hormone_index)
        - 3.35 * u["raas"]
    )
    map_mmhg = _clamp(co_l_min * svr_index * 0.98, 58.0, 142.0)

    # Stiff-artery rightward shift of the renal autoregulatory lower elbow!
    # Compliant young/healthy aorta (PWV ~ 6.5 m/s) autoregulates down to ~66 mmHg;
    # Stiff elderly aorta (PWV ~ 14.5 m/s) shifts the autoregulatory elbow up to ~82.8 mmHg!
    renal_elbow_mmhg = 66.0 + 2.10 * max(0.0, pwv - 6.5)
    # When u_raas_block is high, efferent arteriolar constriction cannot buffer low afferent pressure!
    hypoperf_deficit = max(0.0, renal_elbow_mmhg - map_mmhg)
    efferent_loss_amp = 1.0 + 0.65 * u["raas"]
    autoreg_factor = 0.34 + 0.66 / (1.0 + ((hypoperf_deficit * efferent_loss_amp) / 10.5) ** 2.0)
    # Hypertensive glomerular barotrauma penalty when MAP > 106 mmHg chronically
    hyper_acute_drag = 1.0 - 0.004 * max(0.0, map_mmhg - 110.0)
    egfr_ml_min = _clamp(116.0 * nephron * autoreg_factor * hyper_acute_drag, 14.0, 125.0)

    # Peritubular EPO output crashes under nephron loss + autoregulatory renal hypoperfusion collapse
    epo_output = _clamp(
        (0.24 + 0.76 * min(1.0, egfr_ml_min / 92.0)) * (0.68 + 0.32 * autoreg_factor),
        0.18,
        1.05,
    )
    hb_g_dl = _clamp(
        14.8 * (0.44 + 0.56 * min(1.0, epo_output)) * (0.74 + 0.26 * hsc) * (1.0 - 0.10 * sen),
        7.8,
        16.2,
    )

    # Systemic arterial oxygen delivery index (couples Pulmonary PaO2 + Renal EPO/Hb + Cardio CO!)
    o2_delivery_frac = _clamp((hb_g_dl / 14.2) * (sao2_frac / 0.97) * min(1.05, co_l_min / 4.8), 0.18, 1.10)

    # 2. Neuro / Brain perfusion & glymphatic clearance
    cerebral_elbow_mmhg = 64.0 + 2.05 * max(0.0, pwv - 6.5)
    cbf_autoreg = 1.0 / (1.0 + (max(0.0, cerebral_elbow_mmhg - map_mmhg) / 10.5) ** 2.0)
    cbf_ml_100g_min = _clamp(
        56.0 * cbf_autoreg * (1.0 - 0.018 * max(0.0, pwv - 6.0)) * (0.80 + 0.20 * bbb),
        18.0,
        62.0,
    )
    glymphatic_clearance = _clamp(
        0.96 * (1.0 - 0.036 * max(0.0, pwv - 6.0)) * (0.55 + 0.45 * bbb) * (0.65 + 0.35 * nad),
        0.10,
        1.0,
    )

    # 7. Musculoskeletal COX integrity & grip strength
    myofiber_cox_intact = _clamp(1.0 - 0.88 * (mtdna ** 1.25), 0.12, 1.0)
    grip_strength_kg = _clamp(
        0.84 * lean_kg * (0.45 + 0.55 * myofiber_cox_intact) * (0.72 + 0.28 * min(1.0, o2_delivery_frac)),
        8.0,
        54.0,
    )

    # 9. Integumentary / Sensory sub-components derived from sensory_ecm_state + systemic drivers
    dermal_collagen = _clamp(sens_state * (1.0 - 0.16 * sen - 0.10 * (1.0 - gonadal_hormone_index)), 0.08, 1.0)
    retinal_rpe_reserve = _clamp(
        sens_state * (0.72 + 0.28 * nad) * (1.0 - 0.22 * mtdna) * min(1.0, 0.55 + 0.45 * o2_delivery_frac),
        0.08,
        1.0,
    )
    cochlear_reserve = _clamp(
        sens_state * (1.0 - 0.25 * mtdna - 0.016 * max(0.0, pwv - 7.0)),
        0.08,
        1.0,
    )

    # -----------------------------------------------------------------------
    # Normalized [0, 1] organ reserves for all 10 major human organ systems
    # (Healthspan = age when the FIRST of these 10 reserves falls below 0.45)
    # -----------------------------------------------------------------------
    age_wear = 0.18 * max(0.0, (age - 25.0) / 60.0)
    htn_pen = 0.010 * max(0.0, map_mmhg - 103.0)
    hypo_pen = 0.018 * max(0.0, 76.0 - map_mmhg)
    r_cardio = _clamp(
        0.38 * (co_l_min / 5.4)
        + 0.34 * (1.0 - lv_stiff)
        + 0.28 * _clamp(1.0 - (pwv - 5.8) / 11.0, 0.0, 1.0)
        - htn_pen
        - hypo_pen
        - 0.22 * max(0.0, 0.82 - o2_delivery_frac)
        - 0.75 * age_wear,
        0.02,
        1.0,
    )
    r_neuro = _clamp(
        0.34 * syn
        + 0.24 * bbb
        + 0.24 * (cbf_ml_100g_min / 55.0)
        + 0.18 * glymphatic_clearance
        - 0.26 * max(0.0, 0.82 - o2_delivery_frac)
        - 0.65 * age_wear,
        0.02,
        1.0,
    )
    r_immune = _clamp(
        0.34 * hsc
        + 0.30 * min(1.0, senescent_clearance_rate / 0.75)
        + 0.18 * (1.0 - 1.7 * chip)
        + 0.18 * min(1.0, platelet_k_ul / 225.0)
        - 0.55 * age_wear,
        0.02,
        1.0,
    )
    r_metabolic = _clamp(
        0.42 * lsec
        + 0.32 * hepatic_clearance
        + 0.26 * insulin_sens
        - 0.60 * age_wear,
        0.02,
        1.0,
    )
    r_renal = _clamp(
        0.66 * (egfr_ml_min / 112.0) + 0.34 * min(1.0, epo_output) - 0.60 * age_wear,
        0.02,
        1.0,
    )
    r_pulm = _clamp(
        0.44 * aec2 + 0.34 * dlco_frac + 0.22 * ((pao2_mmhg - 40.0) / 56.0) - 0.55 * age_wear,
        0.02,
        1.0,
    )
    r_msk = _clamp(
        0.36 * ((lean_kg - 24.0) / 31.0)
        + 0.32 * myofiber_cox_intact
        + 0.32 * _clamp((bmd_z + 3.4) / 3.6, 0.0, 1.0)
        - 0.55 * age_wear,
        0.02,
        1.0,
    )
    r_gi = _clamp(
        0.45 * crypt
        + 0.35 * gut_barrier_tightness
        + 0.20 * _clamp(1.0 - 0.65 * portal_lps_load, 0.0, 1.0)
        - 0.55 * age_wear,
        0.02,
        1.0,
    )
    r_sensory = _clamp(
        (dermal_collagen + retinal_rpe_reserve + cochlear_reserve) / 3.0 - 0.30 * age_wear,
        0.02,
        1.0,
    )
    r_repro = _clamp(
        0.52 * follicle + 0.48 * gonadal_hormone_index - 0.25 * age_wear,
        0.02,
        1.0,
    )

    reserves = {
        "cardiovascular": r_cardio,
        "neuro_brain": r_neuro,
        "immune_hematopoietic": r_immune,
        "metabolic_hepatic": r_metabolic,
        "renal": r_renal,
        "pulmonary": r_pulm,
        "musculoskeletal": r_msk,
        "gi_microbiome": r_gi,
        "integumentary_sensory": r_sensory,
        "reproductive_germline": r_repro,
    }

    # -----------------------------------------------------------------------
    # Competing-risks organ-failure mortality hazards (yr^-1)
    # -----------------------------------------------------------------------
    age_gompertz = math.exp(0.082 * max(0.0, age - 66.0))
    hypoxia_crash = max(0.0, 0.80 - o2_delivery_frac)

    h_cardiac = (
        0.00095 * age_gompertz
        + 0.068 * (max(0.0, 0.56 - r_cardio) ** 2.0)
        + 0.024 * (chip ** 1.25) * (0.5 + sen)
        + 0.085 * (hypoxia_crash ** 1.75)
    )
    h_pulm_ipf = (
        0.00028 * age_gompertz
        + 0.140 * (pfib ** 2.0)
        + 0.075 * (max(0.0, 0.50 - r_pulm) ** 2.0)
    )
    h_renal = (
        0.00022 * age_gompertz
        + 0.120 * (max(0.0, 0.50 - r_renal) ** 2.05)
        + 0.065 * (max(0.0, 56.0 - egfr_ml_min) / 34.0) ** 2.1
    )
    h_neuro = (
        0.00044 * age_gompertz
        + 0.095 * (max(0.0, 0.52 - r_neuro) ** 2.05)
        + 0.072 * (max(0.0, 38.0 - cbf_ml_100g_min) / 18.0) ** 2.0 * (1.0 + 2.4 * hypoxia_crash)
    )
    h_sepsis = (
        0.00030 * age_gompertz
        + 0.082 * (max(0.0, 0.52 - r_immune) ** 2.0)
        + 0.048 * (min(1.8, lps_spillover) ** 1.75)
        + 0.075 * (max(0.0, 0.58 - lsec) ** 2.0)
    )
    h_onco = (
        0.00038 * (1.0 + 0.040 * max(0.0, age - 45.0)) * math.exp(0.048 * max(0.0, age - 66.0))
        + 0.0034 * (som_mut ** 1.45) * (1.35 - 0.58 * min(1.0, senescent_clearance_rate))
        + 0.008 * (chip ** 1.2)
    )

    hazards = {
        "cardiac": h_cardiac,
        "pulmonary_ipf": h_pulm_ipf,
        "renal": h_renal,
        "neurodegenerative": h_neuro,
        "immune_sepsis": h_sepsis,
        "oncogenic": h_onco,
    }

    return {
        "controls": u,
        "lps_spillover": lps_spillover,
        "o2_delivery_frac": o2_delivery_frac,
        "hypoperf_deficit": hypoperf_deficit,
        "drivers": {
            "telomere_attrition": telo_att,
            "somatic_mutation_load": som_mut,
            "mtdna_del_load": mtdna,
            "nad_pool": nad,
            "senescent_load": sen,
        },
        "organs": {
            "cardiovascular": {
                "map_mmhg": map_mmhg,
                "co_l_min": co_l_min,
                "pwv_m_s": pwv,
                "lv_stiffness": lv_stiff,
                "reserve": r_cardio,
            },
            "neuro_brain": {
                "cbf_ml_100g_min": cbf_ml_100g_min,
                "bbb_integrity": bbb,
                "synaptic_reserve": syn,
                "glymphatic_clearance": glymphatic_clearance,
                "reserve": r_neuro,
            },
            "immune_hematopoietic": {
                "hsc_reserve": hsc,
                "thymic_t_output": thymus,
                "chip_vaf": chip,
                "senescent_clearance_rate": senescent_clearance_rate,
                "hb_g_dl": hb_g_dl,
                "platelet_k_ul": platelet_k_ul,
                "reserve": r_immune,
            },
            "metabolic_hepatic": {
                "insulin_sens": insulin_sens,
                "hepatic_clearance": hepatic_clearance,
                "lsec_integrity": lsec,
                "visceral_adiposity": visc_fat,
                "reserve": r_metabolic,
            },
            "renal": {
                "egfr_ml_min": egfr_ml_min,
                "raas_tone": raas_tone,
                "epo_output": epo_output,
                "reserve": r_renal,
            },
            "pulmonary": {
                "aec2_telo_reserve": aec2,
                "dlco_frac": dlco_frac,
                "pao2_mmhg": pao2_mmhg,
                "reserve": r_pulm,
            },
            "musculoskeletal": {
                "lean_mass_kg": lean_kg,
                "myofiber_cox_intact": myofiber_cox_intact,
                "bone_bmd_z": bmd_z,
                "grip_strength_kg": grip_strength_kg,
                "reserve": r_msk,
            },
            "gi_microbiome": {
                "crypt_integrity": crypt,
                "gut_barrier_tightness": gut_barrier_tightness,
                "portal_lps_load": portal_lps_load,
                "reserve": r_gi,
            },
            "integumentary_sensory": {
                "dermal_collagen": dermal_collagen,
                "retinal_rpe_reserve": retinal_rpe_reserve,
                "cochlear_reserve": cochlear_reserve,
                "reserve": r_sensory,
            },
            "reproductive_germline": {
                "follicle_or_germline_reserve": follicle,
                "gonadal_hormone_index": gonadal_hormone_index,
                "reserve": r_repro,
            },
        },
        "organ_reserves": reserves,
        "hazards": hazards,
        "total_hazard": sum(hazards.values()),
    }


def _rhs(
    age: float, y: list[float], p: HumanBodyProtocol, *, physiology: dict[str, Any] | None = None
) -> list[float]:
    """Apply physiological rates to stored structures at this stage.

    Tissue coupling can change effective function without changing the stock
    subject to proportional loss. Keep the two separate even when a readout
    saturates. Legacy runs use their original bounded organ values.
    """
    ev = _evaluate_physiology(age, y, p) if physiology is None else physiology
    u = ev["controls"]
    drv = ev["drivers"]
    org = ev["organs"]

    tv = _clamp(p.telo_vulnerability, 0.0, 1.0)
    sb = _clamp(p.baseline_stiffness_boost, 0.0, 1.0)
    gd = _clamp(p.gut_dysbiosis_drive, 0.0, 1.0)
    ms = _clamp(p.menopause_shock, 0.0, 1.0)
    mc = _clamp(p.metabolic_caloric_excess, 0.0, 1.0)

    telo_att = drv["telomere_attrition"]
    mtdna = drv["mtdna_del_load"]
    nad = drv["nad_pool"]
    sen = drv["senescent_load"]

    lps_spill = ev["lps_spillover"]
    o2_deliv = ev["o2_delivery_frac"]
    hypoperf = ev["hypoperf_deficit"]

    pwv = org["cardiovascular"]["pwv_m_s"]
    map_mmhg = org["cardiovascular"]["map_mmhg"]
    lv_stiff = org["cardiovascular"]["lv_stiffness"]
    bbb = org["neuro_brain"]["bbb_integrity"]
    syn = org["neuro_brain"]["synaptic_reserve"]
    cbf = org["neuro_brain"]["cbf_ml_100g_min"]
    glymph = org["neuro_brain"]["glymphatic_clearance"]
    hsc = org["immune_hematopoietic"]["hsc_reserve"]
    thymus = org["immune_hematopoietic"]["thymic_t_output"]
    chip = org["immune_hematopoietic"]["chip_vaf"]
    clr_rate = org["immune_hematopoietic"]["senescent_clearance_rate"]
    ins_sens = org["metabolic_hepatic"]["insulin_sens"]
    lsec = org["metabolic_hepatic"]["lsec_integrity"]
    visc_fat = org["metabolic_hepatic"]["visceral_adiposity"]
    raas = org["renal"]["raas_tone"]
    aec2 = org["pulmonary"]["aec2_telo_reserve"]
    pfib = y[_IDX["pulm_fibrosis"]]
    cox_intact = org["musculoskeletal"]["myofiber_cox_intact"]
    grip_kg = org["musculoskeletal"]["grip_strength_kg"]
    crypt = org["gi_microbiome"]["crypt_integrity"]
    follicle = org["reproductive_germline"]["follicle_or_germline_reserve"]
    hormone = org["reproductive_germline"]["gonadal_hormone_index"]

    if physiology is not None:
        lv_stiff = y[_IDX["lv_stiffness"]]
        syn = y[_IDX["synaptic_reserve"]]
        hsc = y[_IDX["hsc_reserve"]]
        lsec = y[_IDX["lsec_integrity"]]
        crypt = y[_IDX["crypt_integrity"]]
        follicle = y[_IDX["follicle_reserve"]]
    # Fibrosis responds to effective AEC2 function, attrition to stored reserve.
    aec2_stock = y[_IDX["aec2_telo_reserve"]] if physiology is not None else aec2

    inflammaging = sen + 0.35 * min(1.5, lps_spill) + 0.45 * chip

    dy = [0.0] * len(_IDX)

    # --- L0-L3 Aging Drivers ---
    dy[_IDX["telo_attrition"]] = (
        (0.0068 + 0.0045 * tv + 0.0038 * inflammaging) * (1.0 - 0.18 * u["nad"]) * (1.0 - telo_att)
    )
    dy[_IDX["somatic_mut"]] = 0.011 + 0.014 * telo_att + 0.012 * mtdna + 0.009 * inflammaging
    # Clonal mtDNA deletion expansion accelerates with replication advantage & low NAD+/mitophagy
    dy[_IDX["mtdna_del"]] = (
        (0.0030 + 0.015 * mtdna) * (1.0 + 0.35 * (1.0 - nad)) * (1.0 - 0.42 * u["nad"]) * (1.0 - mtdna)
    )
    # NAD+ pool drained by CD38 inflammaging + DNA damage PARP activation; rescued by u_mito_nad
    nad_target = _clamp(0.97 - 0.46 * inflammaging - 0.24 * telo_att + 0.26 * u["nad"], 0.18, 0.98)
    dy[_IDX["nad_pool"]] = 0.35 * (nad_target - nad)

    # Systemic senescent burden: production from telomere/mtDNA/LPS vs clearance by Immune + Senolytic
    sen_prod = 0.012 + 0.044 * (telo_att ** 1.35) + 0.028 * mtdna + 0.026 * min(1.5, lps_spill) + 0.015 * pfib
    sen_clear = (0.145 * clr_rate + 0.22 * u["sen"]) * sen
    dy[_IDX["senescent_load"]] = (sen_prod - sen_clear) * (1.0 - 0.3 * sen)

    # --- 1. Cardiovascular ---
    # PWV stiffens with age, elastin vulnerability, senescent SASP, glycation (1 - ins_sens), and hormone loss
    dy[_IDX["pwv_m_s"]] = (
        0.052
        + 0.075 * sb
        + 0.085 * sen
        + 0.042 * (1.0 - ins_sens)
        + 0.048 * (1.0 - hormone)
        + 0.0018 * max(0.0, map_mmhg - 96.0)
        - 0.028 * u["raas"]
    )
    dy[_IDX["lv_stiffness"]] = (
        (0.0032 + 0.0075 * sen + 0.0055 * raas + 0.00018 * max(0.0, pwv - 7.0) * max(0.0, map_mmhg - 88.0))
        * (1.0 - 0.25 * u["raas"])
        * (1.0 - lv_stiff)
    )

    # --- 2. Neuro / Brain ---
    # BBB degraded by portal-systemic LPS spillover, senescent cytokines, and pulsatile PWV barotrauma
    dy[_IDX["bbb_integrity"]] = -(
        0.0024 + 0.0095 * sen + 0.0110 * min(1.5, lps_spill) + 0.00065 * max(0.0, pwv - 8.0)
    ) * bbb + 0.004 * u["gut"] * (0.95 - bbb)
    # Synaptic reserve eroded by chronic hypoperfusion, hypoxia, impaired glymphatic clearance, and low NAD+
    hypoxia_neuro = max(0.0, 0.84 - o2_deliv) + 0.025 * max(0.0, 42.0 - cbf)
    dy[_IDX["synaptic_reserve"]] = -(
        0.0026
        + 0.0085 * (1.0 - glymph)
        + 0.0075 * (1.0 - bbb)
        + 0.0180 * hypoxia_neuro
        + 0.0045 * (1.0 - nad)
    ) * syn

    # --- 3. Immune / Hematopoietic ---
    dy[_IDX["hsc_reserve"]] = -(
        0.0042 + 0.0075 * telo_att + 0.0065 * inflammaging - 0.0030 * u["nad"]
    ) * hsc
    # Thymic involution decays exponentially (~2.6%/yr), rejuvenated toward active target by u_thymus
    dy[_IDX["thymic_t_output"]] = -0.025 * thymus + 0.14 * u["imm"] * (0.86 - thymus)
    # CHIP (DNMT3A/TET2) positive Darwinian selection under chronic inflammaging!
    chip_growth = 0.036 + 0.075 * inflammaging - 0.032 * u["imm"]
    dy[_IDX["chip_vaf"]] = chip_growth * chip * (1.0 - chip / 0.46)

    # --- 4. Metabolic / Hepatic ---
    # LSEC TRADE-OFF: high-dose u_senolytic kills non-dividing CDKN2A+ LSECs -> sinusoidal fibrosis!
    sen_lsec_tox = 0.044 * (max(0.0, u["sen"] - 0.24) ** 1.75) + 0.006 * u["sen"]
    dy[_IDX["lsec_integrity"]] = -(
        0.0022 + 0.0085 * min(1.5, lps_spill) + 0.0040 * sen + sen_lsec_tox
    ) * lsec + 0.0045 * (u["imm"] + 0.5 * u["gut"]) * max(0.0, 0.88 - lsec) * (1.0 - u["sen"])
    visc_target = _clamp(
        0.16 + 0.28 * ((age - 20.0) / 75.0) + 0.22 * mc + 0.14 * (1.0 - hormone) - 0.12 * u["load"],
        0.10,
        0.85,
    )
    dy[_IDX["visceral_adiposity"]] = 0.12 * (visc_target - visc_fat)

    # --- 5. Renal ---
    # Nephron loss accelerated by hypertension (>101 mmHg), pulsatile stiffness, inflammaging,
    # AND ischemic tubular injury when over-lowered MAP causes chronic autoregulatory hypoperfusion!
    nephron = y[_IDX["nephron_reserve"]]
    ischemic_nephron_hit = 0.0014 * (max(0.0, hypoperf * (1.0 + 0.65 * u["raas"])) ** 1.25)
    htn_nephron_hit = 0.00050 * (max(0.0, map_mmhg - 101.0) ** 1.3)
    dy[_IDX["nephron_reserve"]] = -(
        0.0054
        + 0.0060 * sen
        + 0.00050 * max(0.0, pwv - 7.5)
        + htn_nephron_hit
        + ischemic_nephron_hit
    ) * nephron

    # --- 6. Pulmonary (AEC2 telomere exhaustion -> IPF fibrosis cliff!) ---
    dy[_IDX["aec2_telo_reserve"]] = -(
        (0.0056 + 0.0092 * tv + 0.0045 * sen) * (1.0 - 0.36 * u["pulm"])
    ) * aec2_stock
    # Discontinuous stem-cell exhaustion cliff around aec2 < 0.40 triggers TGF-beta IPF cascade
    ipf_cliff = _sigmoid(15.0 * (0.40 - aec2))
    dy[_IDX["pulm_fibrosis"]] = (
        (0.0012 + 0.046 * ipf_cliff + 0.005 * sen * ipf_cliff)
        * (1.0 - 0.52 * u["pulm"])
        * (0.94 - pfib)
    )

    # --- 7. Musculoskeletal (Sarcopenia + Frost's Mechanostat Bone-Muscle-Hormone Coupling!) ---
    anabolic_drive = 0.35 * hormone + 0.35 * ins_sens + 0.30 * cox_intact + 0.42 * u["load"]
    dy[_IDX["lean_mass_kg"]] = (
        -0.24
        - 0.22 * sen
        - 0.18 * max(0.0, 0.82 - o2_deliv)
        + 0.22 * (anabolic_drive - 0.72)
    )
    # Mechanostat: cortical/trabecular bone responds to muscle grip mechanical strain + gonadal hormone!
    strain_deficit = max(0.0, (36.0 - grip_kg) / 22.0)
    hormone_deficit = max(0.0, 0.68 - hormone)
    dy[_IDX["bone_bmd_z"]] = -(
        0.016
        + 0.036 * strain_deficit
        + 0.068 * hormone_deficit
        + 0.018 * sen
        - 0.026 * u["load"]
    )

    # --- 8. GI / Microbiome ---
    dy[_IDX["crypt_integrity"]] = -(
        (0.0034 + 0.0065 * telo_att + 0.0085 * gd + 0.0050 * sen) * (1.0 - 0.45 * u["gut"])
    ) * crypt + 0.010 * u["gut"] * max(0.0, 0.92 - crypt)

    # --- 9. Integumentary / Sensory ---
    dy[_IDX["sensory_ecm_state"]] = -(
        0.0044 + 0.0065 * sen + 0.0055 * mtdna + 0.0035 * (1.0 - ins_sens)
    ) * y[_IDX["sensory_ecm_state"]]

    # --- 10. Reproductive / Germline ---
    # Gradual sex-averaged germline/endocrine decline in wildtype, PLUS sharp perimenopausal transition at ~49 if menopause_shock > 0
    meno_pulse = ms * 0.24 * math.exp(-0.5 * ((age - 49.5) / 2.4) ** 2)
    dy[_IDX["follicle_reserve"]] = -(0.0076 + 0.0050 * telo_att + 0.0040 * mtdna + meno_pulse) * follicle

    return dy


def _clamp_state(y: list[float]) -> list[float]:
    out = y[:]
    out[_IDX["telo_attrition"]] = _clamp(out[_IDX["telo_attrition"]], 0.0, 0.99)
    out[_IDX["somatic_mut"]] = _clamp(out[_IDX["somatic_mut"]], 0.0, 6.0)
    out[_IDX["mtdna_del"]] = _clamp(out[_IDX["mtdna_del"]], 0.0, 0.98)
    out[_IDX["nad_pool"]] = _clamp(out[_IDX["nad_pool"]], 0.08, 1.0)
    out[_IDX["senescent_load"]] = _clamp(out[_IDX["senescent_load"]], 0.0, 0.99)
    out[_IDX["pwv_m_s"]] = _clamp(out[_IDX["pwv_m_s"]], 5.0, 22.0)
    out[_IDX["lv_stiffness"]] = _clamp(out[_IDX["lv_stiffness"]], 0.08, 0.98)
    out[_IDX["bbb_integrity"]] = _clamp(out[_IDX["bbb_integrity"]], 0.05, 1.0)
    out[_IDX["synaptic_reserve"]] = _clamp(out[_IDX["synaptic_reserve"]], 0.05, 1.0)
    out[_IDX["hsc_reserve"]] = _clamp(out[_IDX["hsc_reserve"]], 0.05, 1.0)
    out[_IDX["thymic_t_output"]] = _clamp(out[_IDX["thymic_t_output"]], 0.01, 1.0)
    out[_IDX["chip_vaf"]] = _clamp(out[_IDX["chip_vaf"]], 0.0005, 0.49)
    out[_IDX["lsec_integrity"]] = _clamp(out[_IDX["lsec_integrity"]], 0.10, 1.0)
    out[_IDX["visceral_adiposity"]] = _clamp(out[_IDX["visceral_adiposity"]], 0.05, 0.95)
    out[_IDX["nephron_reserve"]] = _clamp(out[_IDX["nephron_reserve"]], 0.05, 1.05)
    out[_IDX["aec2_telo_reserve"]] = _clamp(out[_IDX["aec2_telo_reserve"]], 0.03, 1.0)
    out[_IDX["pulm_fibrosis"]] = _clamp(out[_IDX["pulm_fibrosis"]], 0.0, 0.96)
    out[_IDX["lean_mass_kg"]] = _clamp(out[_IDX["lean_mass_kg"]], 22.0, 68.0)
    out[_IDX["bone_bmd_z"]] = _clamp(out[_IDX["bone_bmd_z"]], -4.8, 1.0)
    out[_IDX["crypt_integrity"]] = _clamp(out[_IDX["crypt_integrity"]], 0.08, 1.0)
    out[_IDX["sensory_ecm_state"]] = _clamp(out[_IDX["sensory_ecm_state"]], 0.05, 1.0)
    out[_IDX["follicle_reserve"]] = _clamp(out[_IDX["follicle_reserve"]], 0.01, 1.0)
    return out


def _rk4_step(age: float, y: list[float], dt: float, p: HumanBodyProtocol) -> list[float]:
    k1 = _rhs(age, y, p)
    y2 = _clamp_state([y[i] + 0.5 * dt * k1[i] for i in range(len(y))])
    k2 = _rhs(age + 0.5 * dt, y2, p)
    y3 = _clamp_state([y[i] + 0.5 * dt * k2[i] for i in range(len(y))])
    k3 = _rhs(age + 0.5 * dt, y3, p)
    y4 = _clamp_state([y[i] + dt * k3[i] for i in range(len(y))])
    k4 = _rhs(age + dt, y4, p)
    return _clamp_state([
        y[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        for i in range(len(y))
    ])


def _round_nested(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_nested(v, digits) for v in obj]
    return obj


def run_human_body_experiment(
    protocol: HumanBodyProtocol | str, seed: int = 42, *, age20: Endowment | None = None
) -> dict[str, Any]:
    """Run closed-loop 10-organ whole-human simulation (`Age 20 -> 115+`).

    Integrates the 22-state coupled physiology ODE via classical RK4, tracks competing
    cause-specific mortality hazards (`cardiac`, `pulmonary_ipf`, `renal`,
    `neurodegenerative`, `immune_sepsis`, `oncogenic`), computes exact organismal
    survival curve S(t), median lifespan, healthspan (age at first organ reserve < 0.45),
    and normalized primary cause-of-death partition summing strictly to 1.0 (conditional
    on cumulative deaths accrued through `sim_end_age = max(int(protocol.end_age), 135)`).
    Off-horizon milestone keys (`survival_at_80`, `survival_at_90`, `survival_at_100`)
    return `None` when the milestone age lies outside `[protocol.start_age, protocol.end_age]`.
    """
    if isinstance(protocol, str):
        protocol = get_builtin_protocol(protocol)
    p = protocol
    if p.end_age <= p.start_age or p.dt_years <= 0.0:
        raise ValueError("Require end_age > start_age and dt_years > 0")

    steps_per_year = max(1, round(1.0 / p.dt_years))
    dt = 1.0 / steps_per_year
    # Integrate internally out to max(p.end_age, 135) so survival S(T) -> 0 cleanly for exact CIF partition
    sim_end_age = max(int(p.end_age), 135)

    y = _initial_state(p)
    if age20 is not None:
        if p.start_age != 20:
            raise ValueError("Developmental handoff requires start_age=20")
        # Preserve the protocol's baseline vulnerability relative to wild type.
        baseline = _initial_state(HumanBodyProtocol())
        for key, value in adult_reserves(age20).items():
            value += y[_IDX[key]] - baseline[_IDX[key]]
            y[_IDX[key]] = value
        y = _clamp_state(y)
    cum_hazard = 0.0
    survival = 1.0
    cif = {c: 0.0 for c in CAUSE_NAMES}
    mean_life_acc = 0.0

    median_lifespan: float | None = None
    healthspan: float | None = None
    first_failing_organ: str = "none"

    prev_age = float(p.start_age)
    ev0 = _evaluate_physiology(prev_age, y, p)
    prev_surv = 1.0
    prev_min_res = min(ev0["organ_reserves"].values())
    if prev_min_res < 0.45:
        healthspan = prev_age
        first_failing_organ = min(ev0["organ_reserves"], key=ev0["organ_reserves"].get)

    trajectory: list[dict[str, Any]] = []
    age_80_snapshot: dict[str, Any] | None = None

    def _pack_snapshot(age_int: int, surv_val: float, ev_dict: dict[str, Any]) -> dict[str, Any]:
        return {
            "age": age_int,
            "survival": round(surv_val, 6),
            "total_hazard": round(ev_dict["total_hazard"], 6),
            "hazards": _round_nested(ev_dict["hazards"], 6),
            "drivers": _round_nested(ev_dict["drivers"], 6),
            "organs": _round_nested(ev_dict["organs"], 6),
            "organ_reserves": _round_nested(ev_dict["organ_reserves"], 6),
        }

    snap0 = _pack_snapshot(p.start_age, survival, ev0)
    if age20 is not None:
        snap0["applied_reserves"] = {key: y[_IDX[key]] for key in adult_reserves(age20)}
    trajectory.append(snap0)
    if p.start_age == 80:
        age_80_snapshot = snap0

    rng = random.Random(seed)
    sampled_death_age: float | None = None
    sampled_cod: str | None = None

    curr_ev = ev0
    for yr in range(p.start_age, sim_end_age):
        for sub in range(steps_per_year):
            t0 = yr + sub * dt
            t1 = t0 + dt
            ev_start = curr_ev
            y_next = _rk4_step(t0, y, dt, p)
            ev_end = _evaluate_physiology(t1, y_next, p)

            # Trapezoidal competing-risks hazard & Aalen-Johansen CIF integration
            h0_tot = ev_start["total_hazard"]
            h1_tot = ev_end["total_hazard"]
            dh_tot = 0.5 * (h0_tot + h1_tot) * dt
            next_cum = cum_hazard + dh_tot
            next_surv = math.exp(-next_cum)

            # Exact interval mortality probability dF = prev_surv - next_surv apportioned by midpoint cause share
            d_mort = prev_surv - next_surv
            h_mid_causes = {c: 0.5 * (ev_start["hazards"][c] + ev_end["hazards"][c]) for c in CAUSE_NAMES}
            h_mid_sum = sum(h_mid_causes.values())
            if h_mid_sum > 0.0 and d_mort > 0.0:
                for c in CAUSE_NAMES:
                    cif[c] += d_mort * (h_mid_causes[c] / h_mid_sum)

            mean_life_acc += 0.5 * (prev_surv + next_surv) * dt

            # Interpolate exact median lifespan S(t) == 0.50
            if median_lifespan is None and prev_surv >= 0.50 > next_surv:
                frac = (prev_surv - 0.50) / max(1e-12, prev_surv - next_surv)
                median_lifespan = t0 + frac * dt

            # Interpolate exact healthspan (first organ reserve < 0.45) on reported horizon
            curr_min_res = min(ev_end["organ_reserves"].values())
            if healthspan is None and t1 <= p.end_age + 1e-9 and curr_min_res < 0.45:
                frac = (prev_min_res - 0.45) / max(1e-12, prev_min_res - curr_min_res)
                healthspan = t0 + _clamp(frac, 0.0, 1.0) * dt
                first_failing_organ = min(ev_end["organ_reserves"], key=ev_end["organ_reserves"].get)

            # Sampled individual Monte Carlo realization using seed
            if sampled_death_age is None and h_mid_sum > 0.0:
                p_die_step = -math.expm1(-dh_tot)
                if rng.random() < p_die_step:
                    sampled_death_age = round(t1, 3)
                    u_draw = rng.random() * h_mid_sum
                    acc_c = 0.0
                    sampled_cod = CAUSE_NAMES[-1]
                    for c in CAUSE_NAMES:
                        acc_c += h_mid_causes[c]
                        if u_draw <= acc_c:
                            sampled_cod = c
                            break

            y = y_next
            curr_ev = ev_end
            cum_hazard = next_cum
            prev_surv = next_surv
            survival = next_surv
            prev_min_res = curr_min_res

        age_next = yr + 1
        if age_next <= p.end_age:
            snap = _pack_snapshot(age_next, survival, curr_ev)
            trajectory.append(snap)
            if age_next == 80:
                age_80_snapshot = snap

    if median_lifespan is None:
        median_lifespan = float(sim_end_age)
    if healthspan is None:
        healthspan = float(p.end_age)

    # Normalize CIF partition conditional on cumulative deaths through sim_end_age (1 - S(sim_end_age))
    cif_total = sum(cif.values())
    if cif_total > 0.0:
        cod_partition = {c: cif[c] / cif_total for c in CAUSE_NAMES}
    else:
        cod_partition = {c: 1.0 / len(CAUSE_NAMES) for c in CAUSE_NAMES}
    # Ensure exact floating-point sum == 1.0 after rounding to 6 decimals
    cod_rounded = {c: round(cod_partition[c], 6) for c in CAUSE_NAMES[:-1]}
    cod_rounded[CAUSE_NAMES[-1]] = round(1.0 - sum(cod_rounded.values()), 6)

    surv_by_age = {row["age"]: row["survival"] for row in trajectory}

    return {
        "protocol": p.name,
        "seed": seed,
        "parameters": asdict(p),
        "median_lifespan": round(median_lifespan, 4),
        "mean_lifespan": round(float(p.start_age) + mean_life_acc, 4),
        "healthspan": round(healthspan, 4),
        "first_failing_organ": first_failing_organ,
        "survival_at_80": surv_by_age.get(80) if 80 <= sim_end_age else None,
        "survival_at_90": surv_by_age.get(90) if 90 <= sim_end_age else None,
        "survival_at_100": surv_by_age.get(100) if 100 <= sim_end_age else None,
        "cause_of_death_partition": cod_rounded,
        "sampled_individual": {
            "death_age": sampled_death_age if sampled_death_age is not None else float(sim_end_age),
            "cause_of_death": sampled_cod if sampled_cod is not None else "censored",
        },
        "age_80_snapshot": age_80_snapshot,
        "trajectory": trajectory,
    }
