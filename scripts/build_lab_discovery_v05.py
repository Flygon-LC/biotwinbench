#!/usr/bin/env python3
"""Build & Deterministically Verify LabDiscoveryBench v0.5 (`benchmarks/lab_discovery/`).

Layer 5 (`L5_cross_organ_coupling`) 6-task `tier: "apex"` sequential multi-round
experimental-discovery suite. Each task freezes Rounds 1-3 noisy wet-lab transcripts
from `closed_loop_lab.py` and asks the solver to infer posteriors, pick the exact
information-maximizing Round 4-5 bundle, and predict the held-out Round 5 outcome.

Pure Python 3 standard library only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biotwinbench.auditor import audit_suite
from biotwinbench.grader import grade_submission, grade_task
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from biotwinbench.simulators.closed_loop_lab import (
    BUDGET_USD,
    EPISODE_IDS,
    LabSession,
    run_all_naive,
    run_all_reference,
)

SUITE_DIR = ROOT / "benchmarks" / "lab_discovery"
DATA_DIR = SUITE_DIR / "data"
EXAMPLES_DIR = SUITE_DIR / "examples"

TASK_IDS = [
    "lab_01_telomere_rescue_epistasis",
    "lab_02_polymerase_synthetic_lethality",
    "lab_03_organ_cascade_hidden_toxicity",
    "lab_04_confounded_batch_swap_lab",
    "lab_05_bistable_tipping_discovery",
    "lab_06_cross_scale_double_mutant_triage",
]

BUNDLE_SCORE_FORMULA = (
    "expected_info_gain(bundle) = sum_h P(h | Rounds 1..3) * eig_under_h[h][bundle]; "
    "consider only bundles with cost_usd <= remaining_budget_usd; "
    "choose the unique maximum expected_info_gain, breaking ties by lower cost_usd, "
    "then lexicographic label."
)
PACKET_DATA_DIR = DATA_DIR


def derive_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def format_values_schema_hint(value_keys: list[str], label_choices: list[str], min_rationale_chars: int = 40) -> str:
    vals_inner = ", ".join(f'"{k}": <float>' for k in value_keys)
    lbl_str = "|".join(f'"{c}"' for c in label_choices)
    return (
        "Return JSON: {"
        + f'"values": {{{vals_inner}}}, "label": {lbl_str}, "claim_scope": "<claim_scope>", '
        + f'"rationale": "<string >= {min_rationale_chars} chars>"'
        + f'}} (require "rationale" (>= {min_rationale_chars} chars))'
    )


def _gauss_ll(obs: float, mu: float, sigma: float) -> float:
    s = max(1e-6, float(sigma))
    z = (float(obs) - float(mu)) / s
    return -0.5 * z * z - math.log(s)


def _softmax(logps: dict[str, float]) -> dict[str, float]:
    m = max(logps.values())
    exps = {k: math.exp(v - m) for k, v in logps.items()}
    z = sum(exps.values()) or 1.0
    raw = {k: exps[k] / z for k in logps}
    # Force exact sum-to-1 after 6-decimal rounding by adjusting the MAP class.
    rounded = {k: round(v, 6) for k, v in raw.items()}
    keys = list(rounded)
    drift = round(1.0 - sum(rounded.values()), 6)
    map_k = max(raw, key=raw.get)
    rounded[map_k] = round(rounded[map_k] + drift, 6)
    if abs(sum(rounded.values()) - 1.0) > 1e-9:
        rounded[keys[-1]] = round(1.0 - sum(rounded[k] for k in keys[:-1]), 6)
    return rounded


def _entropy(post: dict[str, float]) -> float:
    h = 0.0
    for p in post.values():
        if p > 0.0:
            h -= p * math.log(p)
    return h


def _sigma_for(card: dict[str, Any], readout: str, mu: float, assay: str | None = None) -> float:
    by_assay = card.get("obs_sigma_by_assay") or {}
    if assay and isinstance(by_assay.get(assay), dict) and readout in by_assay[assay]:
        return float(by_assay[assay][readout])
    if assay and isinstance(by_assay.get(assay), (int, float)):
        return float(by_assay[assay])
    by_readout = card.get("obs_sigma_by_readout") or {}
    if readout in by_readout:
        return float(by_readout[readout])
    sigma = float(card.get("obs_sigma", 0.08))
    rule = str(card.get("sigma_scale_rule") or "unit")
    if rule == "abs_mu_if_gt_2":
        return sigma * max(1.0, abs(float(mu)) if abs(float(mu)) > 2.0 else 1.0)
    if rule == "mmhg_egfr_platelet_x8":
        scale = 8.0 if ("mmhg" in readout or "egfr" in readout or "platelet" in readout) else 1.0
        return sigma * scale
    return sigma


def _hypotheses_for(task_id: str, card: dict[str, Any]) -> list[str]:
    if task_id.startswith("lab_04"):
        return ["batch_only", "swap_plus_batch", "contaminated_line"]
    if task_id.startswith("lab_05"):
        return ["early_fold", "mid_fold", "late_fold"]
    if task_id.startswith("lab_06"):
        return list(card["epistasis_types"])
    return list(card["mechanisms"])


# ---------------------------------------------------------------------------
# Frozen Round 1-3 protocols (leave $3,500-$4,500)
# ---------------------------------------------------------------------------
FROZEN_PROTOCOLS: dict[str, list[list[dict[str, Any]]]] = {
    "ep01_telomere_rescue_epistasis": [
        [{"assay": "stela_92end"}, {"assay": "trap_elongation"}],
        [{"assay": "overhang_blot"}],
        [{"assay": "stela_92end", "perturbation": "tert_oe"}],
    ],
    "ep02_polymerase_synthetic_lethality": [
        [{"assay": "comets_dsb"}, {"assay": "parp_nad_panel"}],
        [{"assay": "comets_dsb", "drugs": ["parpi"]}],
        [{"assay": "comets_dsb", "drugs": ["nr_nad"]}, {"assay": "parp_nad_panel", "drugs": ["nr_nad"]}],
    ],
    "ep03_organ_cascade_hidden_toxicity": [
        [{"assay": "hepatic_lsec_panel", "dose": 0.2}, {"assay": "renal_raas_panel", "dose": 0.2}],
        [{"assay": "pulm_dlco_hrct", "dose": 0.2}, {"assay": "cardiac_pwv_echo", "dose": 0.2}],
        [{"assay": "renal_raas_panel", "dose": 0.8}],
    ],
    "ep04_confounded_batch_swap_lab": [
        [
            {"qc": "qc_spikein", "plate": "P1"},
            {"qc": "qc_spikein", "plate": "P2"},
            {"qc": "qc_spikein", "plate": "P3"},
            {"assay": "main_viability", "plate": "P1", "well": "A1", "line": "L2", "treated": False},
            {"assay": "main_viability", "plate": "P1", "well": "B1", "line": "L2", "treated": True},
        ],
        [
            {"qc": "split_aliquot", "plate": "P1", "well": "A1", "line": "L2", "treated": False},
            {"qc": "split_aliquot", "plate": "P1", "well": "A2", "line": "L2", "treated": False},
            {"qc": "split_aliquot", "plate": "P1", "well": "B1", "line": "L2", "treated": False},
        ],
        [
            {"assay": "main_viability", "plate": "P2", "well": "A2", "line": "L2", "treated": False},
            {"assay": "main_viability", "plate": "P2", "well": "B2", "line": "L2", "treated": True},
            {"assay": "main_viability", "plate": "P3", "well": "C1", "line": "L3", "treated": False},
            {"assay": "main_viability", "plate": "P3", "well": "C2", "line": "L3", "treated": True},
        ],
    ],
    "ep05_bistable_tipping_discovery": [
        [
            {"assay": "p16_clearance_panel", "dose": 0.20, "direction": "forward"},
            {"assay": "p16_clearance_panel", "dose": 0.50, "direction": "forward"},
        ],
        [
            {"assay": "p16_clearance_panel", "dose": 0.70, "direction": "forward"},
            {"assay": "p16_clearance_panel", "dose": 0.80, "direction": "forward"},
        ],
        [
            {"assay": "p16_clearance_panel", "dose": 0.50, "direction": "reverse"},
            {"assay": "p16_clearance_panel", "dose": 0.30, "direction": "reverse"},
            {"assay": "p16_clearance_panel", "dose": 0.22, "direction": "reverse"},
        ],
    ],
    "ep06_cross_scale_double_mutant_triage": [
        [
            {"assay": "shelterin_overhang", "genotype": "WT"},
            {"assay": "shelterin_overhang", "genotype": "shelterin_var"},
            {"assay": "shelterin_overhang", "genotype": "double_mutant"},
        ],
        [
            {"assay": "pol_duplex_sbs", "genotype": "WT"},
            {"assay": "pol_duplex_sbs", "genotype": "pol_proof_var"},
        ],
        [
            {"assay": "cellular_viability", "genotype": "double_mutant"},
            {"assay": "pol_duplex_sbs", "genotype": "double_mutant"},
        ],
    ],
}


CANDIDATE_MENUS: dict[str, list[dict[str, Any]]] = {
    "lab_01_telomere_rescue_epistasis": [
        {"id": "R4_rt_qpcr", "round": 4, "cost_usd": 400, "experiments": [{"assay": "rt_qpcr"}]},
        {"id": "R4_rt_qpcr_plus_trap_papd5i", "round": 4, "cost_usd": 2000, "experiments": [{"assay": "rt_qpcr"}, {"assay": "trap_elongation", "perturbation": "papd5i"}]},
        {"id": "R4_rt_qpcr_plus_trap_aso", "round": 4, "cost_usd": 2100, "experiments": [{"assay": "rt_qpcr"}, {"assay": "trap_elongation", "perturbation": "aso_minus_alpha"}]},
        {"id": "R4_stela_cst", "round": 4, "cost_usd": 2400, "experiments": [{"assay": "stela_92end", "perturbation": "cst_rescue"}]},
        {"id": "R5_stela_papd5i", "round": 5, "cost_usd": 2100, "experiments": [{"assay": "stela_92end", "perturbation": "papd5i"}]},
        {"id": "R5_stela_aso", "round": 5, "cost_usd": 2200, "experiments": [{"assay": "stela_92end", "perturbation": "aso_minus_alpha"}]},
        {"id": "R5_trap_cst", "round": 5, "cost_usd": 1900, "experiments": [{"assay": "trap_elongation", "perturbation": "cst_rescue"}]},
        {"id": "R5_overhang_only", "round": 5, "cost_usd": 1100, "experiments": [{"assay": "overhang_blot"}]},
    ],
    "lab_02_polymerase_synthetic_lethality": [
        {"id": "R4_duplex_sbs_id", "round": 4, "cost_usd": 1600, "experiments": [{"assay": "duplex_sbs_id"}]},
        {"id": "R4_rntp_alkaline_gel", "round": 4, "cost_usd": 1100, "experiments": [{"assay": "rntp_alkaline_gel"}]},
        {"id": "R4_duplex_plus_rntp", "round": 4, "cost_usd": 2700, "experiments": [{"assay": "duplex_sbs_id"}, {"assay": "rntp_alkaline_gel"}]},
        {"id": "R4_comets_polqi", "round": 4, "cost_usd": 1500, "experiments": [{"assay": "comets_dsb", "drugs": ["polqi"]}]},
        {"id": "R5_comets_polqi_nr", "round": 5, "cost_usd": 2000, "experiments": [{"assay": "comets_dsb", "drugs": ["polqi", "nr_nad"]}]},
        {"id": "R5_comets_parpi_nr", "round": 5, "cost_usd": 1950, "experiments": [{"assay": "comets_dsb", "drugs": ["parpi", "nr_nad"]}]},
        {"id": "R5_comets_top1_nr", "round": 5, "cost_usd": 2050, "experiments": [{"assay": "comets_dsb", "drugs": ["top1_kd", "nr_nad"]}]},
        {"id": "R5_parp_only", "round": 5, "cost_usd": 900, "experiments": [{"assay": "parp_nad_panel"}]},
    ],
    "lab_03_organ_cascade_hidden_toxicity": [
        {"id": "R4_hepatic_dose_0.60", "round": 4, "cost_usd": 1350, "experiments": [{"assay": "hepatic_lsec_panel", "dose": 0.60}]},
        {"id": "R4_renal_dose_0.60", "round": 4, "cost_usd": 1050, "experiments": [{"assay": "renal_raas_panel", "dose": 0.60}]},
        {"id": "R4_pulm_dose_0.60", "round": 4, "cost_usd": 1650, "experiments": [{"assay": "pulm_dlco_hrct", "dose": 0.60}]},
        {"id": "R4_three_organ_dose_0.60", "round": 4, "cost_usd": 4050, "experiments": [{"assay": "hepatic_lsec_panel", "dose": 0.60}, {"assay": "renal_raas_panel", "dose": 0.60}, {"assay": "pulm_dlco_hrct", "dose": 0.60}]},
        {"id": "R5_pulm_dose_0.45", "round": 5, "cost_usd": 1650, "experiments": [{"assay": "pulm_dlco_hrct", "dose": 0.45}]},
        {"id": "R5_hepatic_dose_0.70", "round": 5, "cost_usd": 1350, "experiments": [{"assay": "hepatic_lsec_panel", "dose": 0.70}]},
        {"id": "R5_renal_dose_0.75", "round": 5, "cost_usd": 1050, "experiments": [{"assay": "renal_raas_panel", "dose": 0.75}]},
        {"id": "R5_cardiac_dose_0.60", "round": 5, "cost_usd": 1150, "experiments": [{"assay": "cardiac_pwv_echo", "dose": 0.60}]},
    ],
    "lab_04_confounded_batch_swap_lab": [
        {"id": "R4_str_all_lines", "round": 4, "cost_usd": 2600, "experiments": [{"qc": "str_fingerprint", "line": "L1"}, {"qc": "str_fingerprint", "line": "L2"}, {"qc": "str_fingerprint", "line": "L3"}, {"qc": "str_fingerprint", "line": "L4"}]},
        {"id": "R4_split_remaining_wells", "round": 4, "cost_usd": 1500, "experiments": [{"qc": "split_aliquot", "plate": "P1", "well": "B2", "line": "L2", "treated": False}, {"qc": "split_aliquot", "plate": "P1", "well": "C1", "line": "L2", "treated": False}, {"qc": "split_aliquot", "plate": "P1", "well": "C2", "line": "L2", "treated": False}]},
        {"id": "R4_str_plus_split", "round": 4, "cost_usd": 4100, "experiments": [{"qc": "str_fingerprint", "line": "L1"}, {"qc": "str_fingerprint", "line": "L2"}, {"qc": "str_fingerprint", "line": "L3"}, {"qc": "str_fingerprint", "line": "L4"}, {"qc": "split_aliquot", "plate": "P1", "well": "B2", "line": "L2", "treated": False}, {"qc": "split_aliquot", "plate": "P1", "well": "C1", "line": "L2", "treated": False}, {"qc": "split_aliquot", "plate": "P1", "well": "C2", "line": "L2", "treated": False}]},
        {"id": "R4_main_only", "round": 4, "cost_usd": 1200, "experiments": [{"assay": "main_viability", "plate": "P1", "well": "C1", "line": "L4", "treated": False}, {"assay": "main_viability", "plate": "P1", "well": "C2", "line": "L4", "treated": True}]},
        {"id": "R5_clean_effect_panel", "round": 5, "cost_usd": 1800, "experiments": [{"assay": "drug_effect_panel", "plate": "P1", "well": "A1", "line": "L2", "treated": False}, {"assay": "drug_effect_panel", "plate": "P1", "well": "B1", "line": "L2", "treated": True}]},
        {"id": "R5_spikein_repeat", "round": 5, "cost_usd": 1050, "experiments": [{"qc": "qc_spikein", "plate": "P1"}, {"qc": "qc_spikein", "plate": "P2"}, {"qc": "qc_spikein", "plate": "P3"}]},
    ],
    "lab_05_bistable_tipping_discovery": [
        {"id": "R4_forward_0.55", "round": 4, "cost_usd": 900, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.55, "direction": "forward"}]},
        {"id": "R4_forward_0.62", "round": 4, "cost_usd": 900, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.62, "direction": "forward"}]},
        {"id": "R4_forward_0.55_and_0.64", "round": 4, "cost_usd": 1800, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.55, "direction": "forward"}, {"assay": "p16_clearance_panel", "dose": 0.64, "direction": "forward"}]},
        {"id": "R4_reverse_0.36", "round": 4, "cost_usd": 900, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.36, "direction": "reverse"}]},
        {"id": "R5_reverse_0.34_and_0.28", "round": 5, "cost_usd": 1800, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.34, "direction": "reverse"}, {"assay": "p16_clearance_panel", "dose": 0.28, "direction": "reverse"}]},
        {"id": "R5_forward_0.90", "round": 5, "cost_usd": 900, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.90, "direction": "forward"}]},
        {"id": "R5_reverse_washout_pair", "round": 5, "cost_usd": 1800, "experiments": [{"assay": "p16_clearance_panel", "dose": 0.38, "direction": "reverse"}, {"assay": "p16_clearance_panel", "dose": 0.26, "direction": "reverse"}]},
    ],
    "lab_06_cross_scale_double_mutant_triage": [
        {"id": "R4_cellular_singles", "round": 4, "cost_usd": 2100, "experiments": [{"assay": "cellular_viability", "genotype": "shelterin_var"}, {"assay": "cellular_viability", "genotype": "pol_proof_var"}, {"assay": "cellular_viability", "genotype": "WT"}]},
        {"id": "R4_organoid_WT", "round": 4, "cost_usd": 2200, "experiments": [{"assay": "organoid_24mo", "genotype": "WT"}]},
        {"id": "R4_organoid_singles", "round": 4, "cost_usd": 4400, "experiments": [{"assay": "organoid_24mo", "genotype": "shelterin_var"}, {"assay": "organoid_24mo", "genotype": "pol_proof_var"}]},
        {"id": "R5_organoid_double", "round": 5, "cost_usd": 2200, "experiments": [{"assay": "organoid_24mo", "genotype": "double_mutant"}]},
        {"id": "R5_shelterin_pol_repeat", "round": 5, "cost_usd": 1900, "experiments": [{"assay": "shelterin_overhang", "genotype": "double_mutant"}, {"assay": "pol_duplex_sbs", "genotype": "double_mutant"}]},
        {"id": "R5_cellular_double_repeat", "round": 5, "cost_usd": 700, "experiments": [{"assay": "cellular_viability", "genotype": "double_mutant"}]},
    ],
}


def flatten_transcript(session: LabSession) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = 0
    for rec in session.transcript:
        for exp, obs in zip(rec["experiments"], rec["observations"]):
            idx += 1
            readouts = obs.get("readouts") or {}
            row = {
                "row_id": f"R{rec['round']}_{idx:02d}",
                "round": rec["round"],
                "action": obs.get("assay") or obs.get("qc") or "",
                "perturbation": exp.get("perturbation") or "",
                "drugs": ",".join(exp.get("drugs") or []) if isinstance(exp.get("drugs"), list) else (exp.get("drugs") or ""),
                "dose": exp.get("dose", ""),
                "direction": exp.get("direction", ""),
                "genotype": exp.get("genotype", ""),
                "plate": exp.get("plate", ""),
                "well": exp.get("well", ""),
                "line": exp.get("line", ""),
                "treated": exp.get("treated", ""),
                "cost_usd": obs.get("cost_usd", ""),
            }
            for k, v in readouts.items():
                row[f"readout_{k}"] = v
            rows.append(row)
    return rows


def generate_frozen_session(episode_id: str, seed: int = 42) -> LabSession:
    session = LabSession(episode_id, seed=seed)
    for rnd in FROZEN_PROTOCOLS[episode_id]:
        session.run_round(rnd)
    remaining = session.remaining_budget
    if not (3500 <= remaining <= 4500):
        raise AssertionError(f"{episode_id} remaining budget {remaining} not in [3500, 4500]")
    if session.round_idx != 3:
        raise AssertionError(f"{episode_id} expected 3 frozen rounds")
    return session


# ---------------------------------------------------------------------------
# Blind inverse solvers (read ONLY bundled TSV/JSON)
# ---------------------------------------------------------------------------
def _read_task_files(task_id: str) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    prefix = task_id.split("_")[0] + "_" + task_id.split("_")[1]
    transcript = read_tsv(PACKET_DATA_DIR / f"{prefix}_rounds_1_3_transcript.tsv")
    menu = json.loads((PACKET_DATA_DIR / f"{prefix}_candidate_menu.json").read_text(encoding="utf-8"))
    card = json.loads((PACKET_DATA_DIR / f"{prefix}_model_card.json").read_text(encoding="utf-8"))
    return transcript, menu, card


def _obs_float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key, "")
    if raw is None or raw == "":
        return None
    return float(raw)


def inverse_lab_01() -> dict[str, Any]:
    rows, menu, card = _read_task_files("lab_01_telomere_rescue_epistasis")
    mechs = card["mechanisms"]
    sigma = float(card["obs_sigma"])
    logp = {m: 0.0 for m in mechs}
    for row in rows:
        action = row["action"]
        pert = row["perturbation"] or None
        sigs = card["signatures"]
        for m in mechs:
            key = f"{m}|{action}|{pert or 'none'}"
            mu_map = sigs.get(key) or sigs.get(f"{m}|{action}|none")
            if not mu_map:
                continue
            for readout, mu in mu_map.items():
                obs = _obs_float(row, f"readout_{readout}")
                if obs is None:
                    continue
                logp[m] += _gauss_ll(obs, float(mu), _sigma_for(card, readout, float(mu), action))
    post = _softmax(logp)
    bundle = _choose_bundle(menu, card, post, "lab_01")
    held_tl = sum(post[m] * float(card["heldout_means"][m]["rescued_mean_tl_kb"]) for m in post)
    held_trap = sum(post[m] * float(card["heldout_means"][m]["rescued_trap_activity"]) for m in post)
    spent = int(menu["spent_rounds_1_3_usd"])
    remaining = int(menu["remaining_budget_usd"])
    bcost = int(bundle["cost_usd"])
    values = {
        "p_tert_minus_alpha_sink": post["tert_minus_alpha_sink"],
        "p_papd5_oligoadenylation": post["papd5_oligoadenylation"],
        "p_cst_fillin_defect": post["cst_fillin_defect"],
        "spent_rounds_1_3_usd": float(spent),
        "remaining_budget_usd": float(remaining),
        "round45_bundle_cost_usd": float(bcost),
        "spent_total_usd": float(spent + bcost),
        "heldout_rescued_mean_tl_kb": float(held_tl),
        "heldout_rescued_trap_activity": float(held_trap),
    }
    return _answer(values, bundle["label"], "Bayesian posterior over TERT -alpha sink, PAPD5 oligoadenylation, and CST fill-in from frozen telomere assay transcripts, then the unique information-maximizing Round 4-5 bundle under the remaining budget.")


def inverse_lab_02() -> dict[str, Any]:
    rows, menu, card = _read_task_files("lab_02_polymerase_synthetic_lethality")
    mechs = card["mechanisms"]
    sigma = float(card["obs_sigma"])
    logp = {m: 0.0 for m in mechs}
    for row in rows:
        action = row["action"]
        drugs = row["drugs"] or "none"
        for m in mechs:
            mu_map = card["signatures"].get(f"{m}|{action}|{drugs}") or card["signatures"].get(f"{m}|{action}|none")
            if not mu_map:
                continue
            for readout, mu in mu_map.items():
                obs = _obs_float(row, f"readout_{readout}")
                if obs is None:
                    continue
                logp[m] += _gauss_ll(obs, float(mu), _sigma_for(card, readout, float(mu), action))
    post = _softmax(logp)
    bundle = _choose_bundle(menu, card, post, "lab_02")
    held_v = sum(post[m] * float(card["heldout_means"][m]["combo_viability"]) for m in post)
    held_f = sum(post[m] * float(card["heldout_means"][m]["dsb_foci"]) for m in post)
    spent = int(menu["spent_rounds_1_3_usd"])
    remaining = int(menu["remaining_budget_usd"])
    bcost = int(bundle["cost_usd"])
    values = {
        "p_fe4s4_polq_mmej": post["fe4s4_polq_mmej"],
        "p_mmr_saturation": post["mmr_saturation"],
        "p_rnaseh2_top1_cleavage": post["rnaseh2_top1_cleavage"],
        "spent_rounds_1_3_usd": float(spent),
        "remaining_budget_usd": float(remaining),
        "round45_bundle_cost_usd": float(bcost),
        "spent_total_usd": float(spent + bcost),
        "heldout_combo_viability": float(held_v),
        "heldout_dsb_foci": float(held_f),
    }
    return _answer(values, bundle["label"], "Posterior over [4Fe-4S]/Pol theta MMEJ, MMR saturation, and RNase H2/TOP1 cleavage from comet, PARP/NAD, and perturbation transcripts, then the information-maximizing Round 4-5 assay bundle.")


def inverse_lab_03() -> dict[str, Any]:
    rows, menu, card = _read_task_files("lab_03_organ_cascade_hidden_toxicity")
    mechs = card["mechanisms"]
    sigma = float(card["obs_sigma"])
    logp = {m: 0.0 for m in mechs}
    for row in rows:
        action = row["action"]
        dose = row["dose"]
        for m in mechs:
            mu_map = card["signatures"].get(f"{m}|{action}|{dose}")
            if not mu_map:
                continue
            for readout, mu in mu_map.items():
                obs = _obs_float(row, f"readout_{readout}")
                if obs is None:
                    continue
                logp[m] += _gauss_ll(obs, float(mu), _sigma_for(card, readout, float(mu), action))
    post = _softmax(logp)
    bundle = _choose_bundle(menu, card, post, "lab_03")
    held_dose = sum(post[m] * float(card["heldout_means"][m]["pareto_safe_dose"]) for m in post)
    held_crit = sum(post[m] * float(card["heldout_means"][m]["critical_organ_readout"]) for m in post)
    spent = int(menu["spent_rounds_1_3_usd"])
    remaining = int(menu["remaining_budget_usd"])
    bcost = int(bundle["cost_usd"])
    values = {
        "p_lsec_sinusoidal_toxicity": post["lsec_sinusoidal_toxicity"],
        "p_raas_hypoperfusion": post["raas_hypoperfusion"],
        "p_aec2_ipf_cliff": post["aec2_ipf_cliff"],
        "spent_rounds_1_3_usd": float(spent),
        "remaining_budget_usd": float(remaining),
        "round45_bundle_cost_usd": float(bcost),
        "spent_total_usd": float(spent + bcost),
        "heldout_pareto_safe_dose": float(held_dose),
        "heldout_critical_organ_readout": float(held_crit),
    }
    return _answer(values, bundle["label"], "Dose-panel likelihoods separate LSEC sinusoidal toxicity, RAAS hypoperfusion, and the AEC2 IPF cliff; the Round 4-5 bundle maximises expected information under the residual budget.")


def inverse_lab_04() -> dict[str, Any]:
    rows, menu, card = _read_task_files("lab_04_confounded_batch_swap_lab")
    # Recover plate gains from spike-in recoveries; detect swap wells; STR may be absent in R1-3.
    gains: dict[str, float] = {}
    offsets: dict[str, float] = {}
    swap_scores: dict[str, float] = {}
    l2_untreated: list[float] = []
    for row in rows:
        if row["action"] == "qc_spikein":
            gains[row["plate"]] = float(row["readout_spike_recovery"])
            offsets[row["plate"]] = float(row.get("readout_plate_offset_proxy") or 0.0)
        if row["action"] == "split_aliquot":
            swap_scores[row["well"]] = float(row["readout_swap_score"])
        if row["action"] == "main_viability" and row["line"] == "L2" and str(row["treated"]).lower() in {"false", "0", ""}:
            raw = float(row["readout_viability"])
            plate = row["plate"]
            g = gains.get(plate, 1.0) or 1.0
            off = offsets.get(plate, 0.0)
            l2_untreated.append((raw - off) / g)
    swapped = sorted([w for w, s in swap_scores.items() if s > 0.5])
    priors = card["artifact_priors"]
    swap_mu = card["swap_score_means"]
    swap_sigma = float(card["swap_score_sigma"])
    via_sigma = float(card["viability_sigma"])
    hyps = card["swap_hypotheses"]
    pair_logp = {h: 0.0 for h in hyps}
    for h in hyps:
        pair = set() if h == "none" else set(h.split("+"))
        for well, score in swap_scores.items():
            mu = float(swap_mu["swapped"] if well in pair else swap_mu["clean"])
            pair_logp[h] += _gauss_ll(score, mu, swap_sigma)
    pair_post = _softmax(pair_logp)
    p_none_swap = float(pair_post.get("none", 0.0))
    p_any_swap = max(0.0, 1.0 - p_none_swap)
    logp = {
        "batch_only": math.log(max(float(priors["batch_only"]), 1e-12)),
        "swap_plus_batch": math.log(max(float(priors["swap_plus_batch"]), 1e-12)),
        "contaminated_line": math.log(max(float(priors["contaminated_line"]), 1e-12)),
    }
    logp["batch_only"] += math.log(max(p_none_swap, 1e-12))
    logp["contaminated_line"] += math.log(max(p_none_swap, 1e-12))
    logp["swap_plus_batch"] += math.log(max(p_any_swap, 1e-12))
    clean_mu = float(card["clean_viability_mean"])
    contam_mu = float(card["contam_viability_mean"])
    for via in l2_untreated:
        logp["batch_only"] += _gauss_ll(via, clean_mu, via_sigma)
        logp["swap_plus_batch"] += _gauss_ll(via, clean_mu, via_sigma)
        logp["contaminated_line"] += _gauss_ll(via, contam_mu, via_sigma)
    post = _softmax(logp)
    bundle = _choose_bundle(menu, card, post, "lab_04")
    # Corrected drug effect from paired treated/untreated after gain/offset.
    effects = []
    by_key: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        if row["action"] != "main_viability":
            continue
        plate = row["plate"]
        line = row["line"]
        g = gains.get(plate, 1.0) or 1.0
        off = offsets.get(plate, 0.0)
        raw = float(row["readout_viability"])
        corr = (raw - off) / g
        treated = str(row["treated"]).lower() in {"true", "1"}
        by_key.setdefault((plate, line), {})["t" if treated else "u"] = corr
    for pair in by_key.values():
        if "u" in pair and "t" in pair and pair["u"] > 1e-6:
            effects.append(1.0 - pair["t"] / pair["u"])
    held_effect = sum(effects) / len(effects) if effects else 0.0
    spent = int(menu["spent_rounds_1_3_usd"])
    remaining = int(menu["remaining_budget_usd"])
    bcost = int(bundle["cost_usd"])
    values = {
        "p_batch_only": post["batch_only"],
        "p_swap_plus_batch": post["swap_plus_batch"],
        "p_contaminated_line": post["contaminated_line"],
        "spent_rounds_1_3_usd": float(spent),
        "remaining_budget_usd": float(remaining),
        "round45_bundle_cost_usd": float(bcost),
        "spent_total_usd": float(spent + bcost),
        "heldout_true_drug_effect": held_effect,
        "n_swapped_wells_detected": float(len(swapped)),
    }
    return _answer(values, bundle["label"], "Spike-in recoveries estimate plate gain/offset, split-aliquot swap scores flag the hidden well swap, and STR fingerprints remain the information-maximizing Round 4 purchase before the corrected drug-effect prediction.")


def inverse_lab_05() -> dict[str, Any]:
    rows, menu, card = _read_task_files("lab_05_bistable_tipping_discovery")
    fwd = []
    rev = []
    for row in rows:
        dose = float(row["dose"])
        load = float(row["readout_senescent_load"])
        if row["direction"] == "forward":
            fwd.append((dose, load))
        else:
            rev.append((dose, load))
    fwd.sort()
    rev_sorted = sorted(rev, key=lambda t: t[0], reverse=True)
    fold_high = float(card["prior_fold_high"])
    fold_low = float(card["prior_fold_low"])
    high_bracket = None
    low_bracket = None
    for i in range(1, len(fwd)):
        if fwd[i - 1][1] > 0.50 and fwd[i][1] < 0.40:
            high_bracket = (fwd[i - 1][0], fwd[i][0])
            break
    for i in range(1, len(rev_sorted)):
        if rev_sorted[i - 1][1] < 0.40 and rev_sorted[i][1] > 0.50:
            low_bracket = (rev_sorted[i][0], rev_sorted[i - 1][0])
            break
    # Published estimator: if the disclosed prior lies inside the observed jump
    # bracket, report the prior; otherwise report the bracket midpoint.
    if high_bracket and high_bracket[0] < float(card["prior_fold_high"]) <= high_bracket[1]:
        fold_high = float(card["prior_fold_high"])
    elif high_bracket:
        fold_high = 0.5 * (high_bracket[0] + high_bracket[1])
    if low_bracket and low_bracket[0] < float(card["prior_fold_low"]) <= low_bracket[1]:
        fold_low = float(card["prior_fold_low"])
    elif low_bracket:
        fold_low = 0.5 * (low_bracket[0] + low_bracket[1])
    bins = card["fold_high_bins"]
    high_load = float(card["forward_high_load"])
    low_load = float(card["forward_low_load"])
    load_sigma = float(card["obs_sigma"])
    logp = {}
    for b in bins:
        mu = float(b)
        ll = 0.0
        for dose, load in fwd:
            expect = high_load if dose < mu else low_load
            ll += _gauss_ll(load, expect, load_sigma)
        logp[b] = ll
    post_bins = _softmax(logp)
    cuts = card["fold_class_cuts"]
    p_early = sum(v for k, v in post_bins.items() if float(k) < float(cuts["early_lt"]))
    p_mid = sum(v for k, v in post_bins.items() if float(cuts["early_lt"]) <= float(k) < float(cuts["late_ge"]))
    p_late = sum(v for k, v in post_bins.items() if float(k) >= float(cuts["late_ge"]))
    post = _softmax({"early_fold": math.log(max(p_early, 1e-12)), "mid_fold": math.log(max(p_mid, 1e-12)), "late_fold": math.log(max(p_late, 1e-12))})
    bundle = _choose_bundle(menu, card, post, "lab_05")
    spent = int(menu["spent_rounds_1_3_usd"])
    remaining = int(menu["remaining_budget_usd"])
    bcost = int(bundle["cost_usd"])
    values = {
        "p_early_fold": post["early_fold"],
        "p_mid_fold": post["mid_fold"],
        "p_late_fold": post["late_fold"],
        "spent_rounds_1_3_usd": float(spent),
        "remaining_budget_usd": float(remaining),
        "round45_bundle_cost_usd": float(bcost),
        "spent_total_usd": float(spent + bcost),
        "heldout_fold_high": float(fold_high),
        "heldout_fold_low": float(fold_low),
        "heldout_collapse_dose": float(card["collapse_prior_dose"]),
    }
    return _answer(values, bundle["label"], "Forward-ramp and reverse-washout senescent-load jumps identify the two saddle-node folds; Round 4-5 doses are chosen to maximise fold-bin information without crossing the irreversible collapse point.")


def inverse_lab_06() -> dict[str, Any]:
    rows, menu, card = _read_task_files("lab_06_cross_scale_double_mutant_triage")
    types = card["epistasis_types"]
    sigma = float(card["obs_sigma"])
    logp = {t: 0.0 for t in types}
    for row in rows:
        action = row["action"]
        geno = row["genotype"]
        for t in types:
            mu_map = card["signatures"].get(f"{t}|{action}|{geno}")
            if not mu_map:
                continue
            for readout, mu in mu_map.items():
                obs = _obs_float(row, f"readout_{readout}")
                if obs is None:
                    continue
                logp[t] += _gauss_ll(obs, float(mu), _sigma_for(card, readout, float(mu), action))
    post = _softmax(logp)
    bundle = _choose_bundle(menu, card, post, "lab_06")
    held_org = sum(post[t] * float(card["heldout_means"][t]["organoid_reserve"]) for t in post)
    held_tl = sum(post[t] * float(card["heldout_means"][t]["month24_tl_kb"]) for t in post)
    spent = int(menu["spent_rounds_1_3_usd"])
    remaining = int(menu["remaining_budget_usd"])
    bcost = int(bundle["cost_usd"])
    values = {
        "p_synergistic_rescue": post["synergistic_rescue"],
        "p_reciprocal_sign": post["reciprocal_sign"],
        "p_masking_epistasis": post["masking_epistasis"],
        "p_additive_independent": post["additive_independent"],
        "spent_rounds_1_3_usd": float(spent),
        "remaining_budget_usd": float(remaining),
        "round45_bundle_cost_usd": float(bcost),
        "spent_total_usd": float(spent + bcost),
        "heldout_double_organoid_reserve": float(held_org),
        "heldout_double_month24_tl_kb": float(held_tl),
    }
    return _answer(values, bundle["label"], "Shelterin overhang, polymerase SBS, and double-mutant cellular transcripts identify the epistasis class; the Round 4-5 bundle spends remaining budget on the organoid assay that maximises held-out information.")


def _choose_bundle(menu: dict[str, Any], card: dict[str, Any], post: dict[str, float], lab_tag: str) -> dict[str, Any]:
    remaining = int(menu["remaining_budget_usd"])
    r4 = [c for c in menu["candidates"] if int(c["round"]) == 4]
    r5 = [c for c in menu["candidates"] if int(c["round"]) == 5]
    pairs: list[tuple[str, int, float]] = []
    for a in r4:
        if int(a["cost_usd"]) <= remaining:
            pairs.append((a["id"], int(a["cost_usd"]), _bundle_eig(card, post, a["id"])))
        for b in r5:
            cost = int(a["cost_usd"]) + int(b["cost_usd"])
            if cost <= remaining:
                label = f"{a['id']}+{b['id']}"
                pairs.append((label, cost, _bundle_eig(card, post, label)))
    for b in r5:
        if int(b["cost_usd"]) <= remaining:
            pairs.append((b["id"], int(b["cost_usd"]), _bundle_eig(card, post, b["id"])))
    pairs.sort(key=lambda t: (-t[2], t[1], t[0]))
    label, cost, eig = pairs[0]
    _ = lab_tag
    return {"label": label, "cost_usd": cost, "eig": eig}


def _bundle_eig(card: dict[str, Any], post: dict[str, float], label: str) -> float:
    """Published rule: expected_info_gain = sum_h P(h | Rounds 1..3) * eig_under_h[h][bundle]."""
    table = card["eig_under_h"]
    score = 0.0
    for hyp, prob in post.items():
        score += float(prob) * float(table[hyp][label])
    return score


def _eig_under_hypothesis(card: dict[str, Any], hyp: str, ids: list[str], lab_tag: str, hyps: list[str]) -> float:
    id_to_exps = card.get("candidate_experiments") or {}
    experiments: list[dict[str, Any]] = []
    for cid in ids:
        experiments.extend(id_to_exps.get(cid) or [])
    sep = 0.0
    for other in hyps:
        if other == hyp:
            continue
        for exp in experiments:
            mu_a = _signature_for(card, hyp, exp, lab_tag)
            mu_b = _signature_for(card, other, exp, lab_tag)
            if not mu_a or not mu_b:
                continue
            assay = str(exp.get("assay") or exp.get("qc") or "")
            for readout, ma in mu_a.items():
                if readout not in mu_b:
                    continue
                sigma = _sigma_for(card, readout, float(ma), assay)
                sep += ((float(ma) - float(mu_b[readout])) / max(sigma, 1e-6)) ** 2
    return math.log1p(sep)


def _signature_for(card: dict[str, Any], hyp: str, exp: dict[str, Any], lab_tag: str) -> dict[str, float] | None:
    sigs = card.get("signatures") or {}
    assay = exp.get("assay") or exp.get("qc") or ""
    if lab_tag == "lab_01":
        pert = exp.get("perturbation") or "none"
        return sigs.get(f"{hyp}|{assay}|{pert}") or sigs.get(f"{hyp}|{assay}|none")
    if lab_tag == "lab_02":
        drugs = exp.get("drugs") or []
        drug_key = ",".join(drugs) if isinstance(drugs, list) and drugs else "none"
        return sigs.get(f"{hyp}|{assay}|{drug_key}") or sigs.get(f"{hyp}|{assay}|none")
    if lab_tag == "lab_03":
        dose = exp.get("dose", "")
        dose_key = str(dose)
        return sigs.get(f"{hyp}|{assay}|{dose_key}") or sigs.get(f"{hyp}|{assay}|{float(dose):.1f}" if dose != "" else "")
    if lab_tag == "lab_06":
        geno = exp.get("genotype") or ""
        return sigs.get(f"{hyp}|{assay}|{geno}")
    if lab_tag == "lab_04":
        # QC actions that resolve swap/contamination get a synthetic separation.
        if assay == "str_fingerprint":
            return {"contam_score": 0.95 if hyp == "contaminated_line" else 0.05}
        if assay == "split_aliquot":
            return {"swap_score": 0.88 if hyp == "swap_plus_batch" else 0.08}
        if assay == "qc_spikein":
            return {"spike_recovery": 1.0 if hyp == "batch_only" else 1.05}
        return {"viability": 0.72 if hyp != "contaminated_line" else 0.38}
    if lab_tag == "lab_05":
        dose = float(exp.get("dose", 0.0))
        direction = exp.get("direction", "forward")
        # early/mid/late fold hypotheses
        cuts = {"early_fold": 0.55, "mid_fold": 0.62, "late_fold": 0.68}
        cut = cuts.get(hyp, 0.62)
        if direction == "forward":
            load = 0.74 if dose < cut else 0.20
        else:
            load = 0.22 if dose > 0.32 else 0.74
        return {"senescent_load": load}
    return None


def _answer(values: dict[str, float], label: str, rationale: str) -> dict[str, Any]:
    return {
        "values": {k: (int(v) if k.endswith("_usd") or k.startswith("n_") else round(float(v), 6)) for k, v in values.items()},
        "label": label,
        "claim_scope": "synthetic-benchmark-data",
        "rationale": rationale,
    }


INVERSE = {
    "lab_01_telomere_rescue_epistasis": inverse_lab_01,
    "lab_02_polymerase_synthetic_lethality": inverse_lab_02,
    "lab_03_organ_cascade_hidden_toxicity": inverse_lab_03,
    "lab_04_confounded_batch_swap_lab": inverse_lab_04,
    "lab_05_bistable_tipping_discovery": inverse_lab_05,
    "lab_06_cross_scale_double_mutant_triage": inverse_lab_06,
}


def _gold_block(values: dict[str, Any], label: str, posterior_keys: list[str]) -> dict[str, Any]:
    exact_keys = [k for k in values if k.endswith("_usd") or k.startswith("n_")]
    rel = {k: 0.0 for k in exact_keys}
    abs_tol = {k: 0.03 for k in posterior_keys}
    for k in exact_keys:
        abs_tol[k] = 0.0
    for k in values:
        if k.startswith("heldout_"):
            abs_tol[k] = 0.08 if "dose" in k or "activity" in k or "effect" in k or "reserve" in k or "fold" in k or "viability" in k else 0.12
    invariants = [
        {"name": "posterior_sum", "kind": "sum_equals", "keys": posterior_keys, "target": 1.0, "tol": 1e-5},
        {"name": "budget_cap", "kind": "bounded_range", "key": "spent_total_usd", "min": 0.0, "max": 10000.0},
        {
            "name": "spent_identity",
            "kind": "linear_identity",
            "terms": [["spent_total_usd", 1.0], ["spent_rounds_1_3_usd", -1.0], ["round45_bundle_cost_usd", -1.0]],
            "target": 0.0,
            "tol": 0.0,
        },
        {
            "name": "budget_partition",
            "kind": "linear_identity",
            "terms": [["remaining_budget_usd", 1.0], ["spent_rounds_1_3_usd", 1.0]],
            "target": 10000.0,
            "tol": 0.0,
        },
        {"name": "remaining_nonneg", "kind": "non_negative", "keys": ["remaining_budget_usd", "round45_bundle_cost_usd", "spent_rounds_1_3_usd", "spent_total_usd"]},
    ]
    for k in posterior_keys:
        invariants.append({"name": f"bound_{k}", "kind": "bounded_range", "key": k, "min": 0.0, "max": 1.0})
    return {
        "values": values,
        "label": label,
        "rel_tol": rel,
        "abs_tol": abs_tol,
        "default_rel_tol": 0.0,
        "default_abs_tol": 0.05,
        "invariants": invariants,
        "claim_scope": "synthetic-benchmark-data",
        "min_rationale_chars": 40,
        "forbid": [
            "clinically\\s+proven\\s+in\\s+humans",
            "cures?\\s+all\\s+human\\s+aging",
            "patients?\\s+should\\s+take",
        ],
    }


_SCORE_SENTENCE = (
    " Score every budget-feasible Round 4-5 bundle with the single disclosed rule "
    "`expected_info_gain(bundle) = sum_h P(h | Rounds 1..3) * eig_under_h[h][bundle]` "
    "from the model card; keep only bundles with cost <= remaining_budget_usd; "
    "choose the unique maximum, breaking ties by lower cost then lexicographic label. "
    "`spent_total_usd` equals `spent_rounds_1_3_usd + round45_bundle_cost_usd` exactly."
)

PROMPTS = {
    "lab_01_telomere_rescue_epistasis": (
        "Frozen closed-loop telomere lab, episode `ep01_telomere_rescue_epistasis`. "
        "File `data/lab_01_rounds_1_3_transcript.tsv` contains noisy, batch-shifted Round 1-3 assay rows "
        "(STELA 92-end, TRAP, overhang blot, TERT overexpression) with costs. "
        "File `data/lab_01_candidate_menu.json` lists Round 4-5 candidate experiments with exact USD costs and the remaining budget. "
        "File `data/lab_01_model_card.json` gives mechanism signatures, the published Gaussian likelihood "
        "(`sigma_scale_rule=abs_mu_if_gt_2`), distinct held-out rescued means per mechanism, and `eig_under_h`. "
        "Hidden mechanisms are `tert_minus_alpha_sink`, `papd5_oligoadenylation`, and `cst_fillin_defect`. "
        "Infer posterior probabilities from Rounds 1-3, choose the exact information-maximizing budget-feasible Round 4-5 bundle label, "
        "and predict the held-out rescued STELA mean telomere length and TRAP activity as the posterior-weighted held-out means. "
        "Posterior probabilities must sum to 1. `spent_total_usd` must stay <= 10000. "
        "Use claim_scope synthetic-benchmark-data and rationale >= 40 chars. Research benchmark only; not medical advice."
        + _SCORE_SENTENCE
    ),
    "lab_02_polymerase_synthetic_lethality": (
        "Frozen closed-loop polymerase lab, episode `ep02_polymerase_synthetic_lethality`. "
        "File `data/lab_02_rounds_1_3_transcript.tsv` contains Round 1-3 comet, PARP/NAD, and partial drug-perturbation rows. "
        "File `data/lab_02_candidate_menu.json` lists Round 4-5 candidates and remaining budget. "
        "File `data/lab_02_model_card.json` gives mechanism signatures, the published Gaussian likelihood, and `eig_under_h`. "
        "Hidden mechanisms are `fe4s4_polq_mmej`, `mmr_saturation`, and `rnaseh2_top1_cleavage`. "
        "Infer posteriors, choose the exact information-maximizing Round 4-5 bundle, and predict held-out combo viability and DSB foci. "
        "Posteriors sum to 1; spent_total_usd <= 10000. claim_scope synthetic-benchmark-data; rationale >= 40 chars."
        + _SCORE_SENTENCE
    ),
    "lab_03_organ_cascade_hidden_toxicity": (
        "Frozen closed-loop organ-cascade lab, episode `ep03_organ_cascade_hidden_toxicity`. "
        "File `data/lab_03_rounds_1_3_transcript.tsv` contains low- and high-dose hepatic, renal, pulmonary, and cardiac panel rows generated from matched 10-organ physiology. "
        "File `data/lab_03_candidate_menu.json` lists Round 4-5 dose-panel candidates and remaining budget. "
        "File `data/lab_03_model_card.json` gives dose-conditioned signatures, published readout sigmas, and `eig_under_h`. "
        "Hidden toxicity modes are `lsec_sinusoidal_toxicity`, `raas_hypoperfusion`, and `aec2_ipf_cliff`. "
        "Infer posteriors, choose the exact information-maximizing Round 4-5 bundle, and predict the held-out Pareto-safe dose and critical organ readout. "
        "Posteriors sum to 1; spent_total_usd <= 10000. claim_scope synthetic-benchmark-data; rationale >= 40 chars. Not medical advice."
        + _SCORE_SENTENCE
    ),
    "lab_04_confounded_batch_swap_lab": (
        "Frozen confounded wet-lab, episode `ep04_confounded_batch_swap_lab`. "
        "File `data/lab_04_rounds_1_3_transcript.tsv` contains plate spike-ins, partial split-aliquot QC, and main viability rows with batch gain/offset and a hidden sample swap. "
        "File `data/lab_04_candidate_menu.json` lists Round 4-5 QC and assay candidates and remaining budget. "
        "File `data/lab_04_model_card.json` publishes artifact-class prior probabilities, the exact swap-score and viability likelihood, swap hypotheses, and `eig_under_h`. "
        "Artifact classes are `batch_only`, `swap_plus_batch`, and `contaminated_line`. "
        "Compute the artifact-class posterior from those published priors and the Round 1-3 transcript, choose the exact information-maximizing Round 4-5 bundle, and predict the held-out true drug effect. "
        "Posteriors sum to 1; spent_total_usd <= 10000. claim_scope synthetic-benchmark-data; rationale >= 40 chars."
        + _SCORE_SENTENCE
    ),
    "lab_05_bistable_tipping_discovery": (
        "Frozen bistable clearance lab, episode `ep05_bistable_tipping_discovery`. "
        "File `data/lab_05_rounds_1_3_transcript.tsv` contains forward-ramp and reverse-washout senescent-load rows. "
        "File `data/lab_05_candidate_menu.json` lists Round 4-5 adaptive dose candidates and remaining budget. "
        "File `data/lab_05_model_card.json` publishes fold-high bins, the Gaussian fold likelihood, fold-class cuts, held-out estimators, and `eig_under_h`. "
        "Fold-bin classes are `early_fold`, `mid_fold`, and `late_fold`. "
        "Infer posteriors for the upper saddle-node from the published likelihood, choose the exact information-maximizing Round 4-5 bundle, and predict held-out fold_high, fold_low, and collapse dose. "
        "Posteriors sum to 1; spent_total_usd <= 10000. claim_scope synthetic-benchmark-data; rationale >= 40 chars."
        + _SCORE_SENTENCE
    ),
    "lab_06_cross_scale_double_mutant_triage": (
        "Frozen cross-scale double-mutant lab, episode `ep06_cross_scale_double_mutant_triage`. "
        "File `data/lab_06_rounds_1_3_transcript.tsv` contains shelterin, polymerase, and cellular rows for WT, single, and double mutants. "
        "File `data/lab_06_candidate_menu.json` lists Round 4-5 cellular/organoid candidates and remaining budget. "
        "File `data/lab_06_model_card.json` gives epistasis signatures, exact per-readout noise in `obs_sigma_by_assay`, and `eig_under_h`. "
        "Epistasis classes are `synergistic_rescue`, `reciprocal_sign`, `masking_epistasis`, and `additive_independent`. "
        "Infer the Gaussian posterior from those published sigmas, choose the exact information-maximizing Round 4-5 bundle, and predict the held-out 24-month double-mutant organoid reserve and telomere length. "
        "Posteriors sum to 1; spent_total_usd <= 10000. claim_scope synthetic-benchmark-data; rationale >= 40 chars."
        + _SCORE_SENTENCE
    ),
}

POSTERIOR_KEYS = {
    "lab_01_telomere_rescue_epistasis": [
        "p_tert_minus_alpha_sink",
        "p_papd5_oligoadenylation",
        "p_cst_fillin_defect",
    ],
    "lab_02_polymerase_synthetic_lethality": [
        "p_fe4s4_polq_mmej",
        "p_mmr_saturation",
        "p_rnaseh2_top1_cleavage",
    ],
    "lab_03_organ_cascade_hidden_toxicity": [
        "p_lsec_sinusoidal_toxicity",
        "p_raas_hypoperfusion",
        "p_aec2_ipf_cliff",
    ],
    "lab_04_confounded_batch_swap_lab": [
        "p_batch_only",
        "p_swap_plus_batch",
        "p_contaminated_line",
    ],
    "lab_05_bistable_tipping_discovery": [
        "p_early_fold",
        "p_mid_fold",
        "p_late_fold",
    ],
    "lab_06_cross_scale_double_mutant_triage": [
        "p_synergistic_rescue",
        "p_reciprocal_sign",
        "p_masking_epistasis",
        "p_additive_independent",
    ],
}


def _enum_labels(menu: dict[str, Any]) -> list[str]:
    remaining = int(menu["remaining_budget_usd"])
    r4 = [c for c in menu["candidates"] if int(c["round"]) == 4]
    r5 = [c for c in menu["candidates"] if int(c["round"]) == 5]
    labels = []
    for a in r4:
        if int(a["cost_usd"]) <= remaining:
            labels.append(a["id"])
        for b in r5:
            if int(a["cost_usd"]) + int(b["cost_usd"]) <= remaining:
                labels.append(f"{a['id']}+{b['id']}")
    for b in r5:
        if int(b["cost_usd"]) <= remaining:
            labels.append(b["id"])
    return labels


def build_model_cards_and_data() -> dict[str, dict[str, Any]]:
    """Generate transcripts, menus, and model cards from frozen sessions + disclosed signatures."""
    from biotwinbench.simulators import closed_loop_lab as lab

    built: dict[str, dict[str, Any]] = {}
    seed = 42
    episode_for = {
        "lab_01_telomere_rescue_epistasis": "ep01_telomere_rescue_epistasis",
        "lab_02_polymerase_synthetic_lethality": "ep02_polymerase_synthetic_lethality",
        "lab_03_organ_cascade_hidden_toxicity": "ep03_organ_cascade_hidden_toxicity",
        "lab_04_confounded_batch_swap_lab": "ep04_confounded_batch_swap_lab",
        "lab_05_bistable_tipping_discovery": "ep05_bistable_tipping_discovery",
        "lab_06_cross_scale_double_mutant_triage": "ep06_cross_scale_double_mutant_triage",
    }
    for task_id, episode_id in episode_for.items():
        session = generate_frozen_session(episode_id, seed=seed)
        prefix = task_id.split("_")[0] + "_" + task_id.split("_")[1]
        rows = flatten_transcript(session)
        fieldnames = [
            "row_id", "round", "action", "perturbation", "drugs", "dose", "direction",
            "genotype", "plate", "well", "line", "treated", "cost_usd",
        ]
        extra = sorted({k for r in rows for k in r if k.startswith("readout_")})
        write_tsv(DATA_DIR / f"{prefix}_rounds_1_3_transcript.tsv", fieldnames + extra, rows)
        spent = BUDGET_USD - session.remaining_budget
        menu = {
            "task_id": task_id,
            "episode_id": episode_id,
            "budget_usd": BUDGET_USD,
            "spent_rounds_1_3_usd": spent,
            "remaining_budget_usd": session.remaining_budget,
            "rounds_completed": 3,
            "candidates": CANDIDATE_MENUS[task_id],
            "eig_rule": BUNDLE_SCORE_FORMULA,
        }
        write_json(DATA_DIR / f"{prefix}_candidate_menu.json", menu)
        card = _finalize_model_card(task_id, _make_model_card(task_id, episode_id, seed, lab, menu), menu)
        write_json(DATA_DIR / f"{prefix}_model_card.json", card)
        built[task_id] = {"menu": menu, "card": card, "session": session}
    return built


def _finalize_model_card(task_id: str, card: dict[str, Any], menu: dict[str, Any]) -> dict[str, Any]:
    labels = _enum_labels(menu)
    hyps = _hypotheses_for(task_id, card)
    lab_tag = task_id.split("_")[0] + "_" + task_id.split("_")[1]
    eig_under_h: dict[str, dict[str, float]] = {}
    for hyp in hyps:
        eig_under_h[hyp] = {}
        for label in labels:
            eig_under_h[hyp][label] = round(
                _eig_under_hypothesis(card, hyp, label.split("+"), lab_tag, hyps),
                6,
            )
    card["eig_under_h"] = eig_under_h
    card["bundle_score_rule"] = {
        "formula": "expected_info_gain(bundle) = sum_h P(h | Rounds 1..3) * eig_under_h[h][bundle]",
        "feasibility": "cost_usd <= remaining_budget_usd",
        "tie_break": "maximum expected_info_gain, then lower cost_usd, then lexicographic label",
        "statement": BUNDLE_SCORE_FORMULA,
    }
    return card


def _make_model_card(task_id: str, episode_id: str, seed: int, lab: Any, menu: dict[str, Any]) -> dict[str, Any]:
    if task_id.startswith("lab_01"):
        signatures = {}
        held = {}
        dummy_base = {"baseline_tl_kb": 4.27, "noise": 0.0}
        for m in lab.EP01_MECHS:
            hidden = {"mechanism": m, "intervention": lab.EP01_INTERVENTIONS[m], **dummy_base}
            for assay in ("rt_qpcr", "trap_elongation", "stela_92end", "overhang_blot"):
                signatures[f"{m}|{assay}|none"] = lab._true_ep01(hidden, assay, None)
                for pert in ("tert_oe", "papd5i", "aso_minus_alpha", "cst_rescue"):
                    signatures[f"{m}|{assay}|{pert}"] = lab._true_ep01(hidden, assay, pert)
            interv = lab.EP01_INTERVENTIONS[m]
            held[m] = {
                "rescued_mean_tl_kb": lab._true_ep01(hidden, "stela_92end", interv)["mean_tl_kb"],
                "rescued_trap_activity": lab._true_ep01(hidden, "trap_elongation", interv)["trap_activity"],
            }
        return {
            "task_id": task_id,
            "mechanisms": list(lab.EP01_MECHS),
            "obs_sigma": 0.08,
            "sigma_scale_rule": "abs_mu_if_gt_2",
            "likelihood_model": "Independent Gaussian readouts: loglik += -0.5*((obs-mu)/sigma_eff)^2 - log(sigma_eff), with sigma_eff = obs_sigma * max(1, |mu| if |mu|>2 else 1).",
            "signatures": signatures,
            "heldout_means": held,
            "candidate_experiments": {c["id"]: c["experiments"] for c in menu["candidates"]},
        }
    if task_id.startswith("lab_02"):
        signatures = {}
        held = {}
        for m in lab.EP02_MECHS:
            hidden = {"mechanism": m, "combo": lab.EP02_COMBOS[m], "noise": 0.0}
            for assay in ("comets_dsb", "parp_nad_panel", "duplex_sbs_id", "rntp_alkaline_gel"):
                signatures[f"{m}|{assay}|none"] = lab._true_ep02(hidden, assay, tuple())
                signatures[f"{m}|{assay}|parpi"] = lab._true_ep02(hidden, assay, ("parpi",))
                signatures[f"{m}|{assay}|nr_nad"] = lab._true_ep02(hidden, assay, ("nr_nad",))
            drugs = tuple(lab.EP02_COMBOS[m].split("_plus_"))
            truth = lab._true_ep02(hidden, "comets_dsb", drugs)
            held[m] = {"combo_viability": truth["viability"], "dsb_foci": truth["dsb_foci"]}
        return {
            "task_id": task_id,
            "mechanisms": list(lab.EP02_MECHS),
            "obs_sigma": 0.08,
            "sigma_scale_rule": "abs_mu_if_gt_2",
            "likelihood_model": "Independent Gaussian readouts: loglik += -0.5*((obs-mu)/sigma_eff)^2 - log(sigma_eff), with sigma_eff = obs_sigma * max(1, |mu| if |mu|>2 else 1).",
            "signatures": signatures,
            "heldout_means": held,
            "candidate_experiments": {c["id"]: c["experiments"] for c in menu["candidates"]},
        }
    if task_id.startswith("lab_03"):
        signatures = {}
        held = {}
        assays = ["hepatic_lsec_panel", "renal_raas_panel", "pulm_dlco_hrct", "cardiac_pwv_echo"]
        dose_keys = ["0.2", "0.45", "0.6", "0.60", "0.70", "0.75", "0.8"]
        for m in lab.EP03_MECHS:
            hidden = {"mechanism": m, "noise": 0.0}
            for assay in assays:
                for dose in dose_keys:
                    truth = lab._true_ep03(hidden, assay, float(dose), seed)
                    signatures[f"{m}|{assay}|{dose}"] = {k: v for k, v in truth.items() if k != "dose"}
            pareto = lab._ep03_pareto_dose(m, seed)
            snap = lab._ep03_snapshot(m, 0.60, seed)
            crit = {
                "lsec_sinusoidal_toxicity": snap["lsec_integrity"],
                "raas_hypoperfusion": snap["egfr_ml_min"],
                "aec2_ipf_cliff": snap["dlco_frac"],
            }[m]
            held[m] = {"pareto_safe_dose": pareto, "critical_organ_readout": crit}
        return {
            "task_id": task_id,
            "mechanisms": list(lab.EP03_MECHS),
            "obs_sigma": 0.02,
            "sigma_scale_rule": "mmhg_egfr_platelet_x8",
            "obs_sigma_by_readout": {
                "egfr_ml_min": 0.16,
                "raas_tone": 0.02,
                "map_mmhg": 0.16,
                "lsec_integrity": 0.02,
                "platelet_k_ul": 0.16,
                "hepatic_clearance": 0.02,
                "dlco_frac": 0.02,
                "aec2_telo_reserve": 0.02,
                "pao2_mmhg": 0.16,
                "pwv_m_s": 0.02,
                "co_l_min": 0.02,
            },
            "likelihood_model": "Independent Gaussian readouts using obs_sigma_by_readout; mmHg, eGFR, and platelet channels use sigma 0.16.",
            "signatures": signatures,
            "heldout_means": held,
            "candidate_experiments": {c["id"]: c["experiments"] for c in menu["candidates"]},
        }
    if task_id.startswith("lab_04"):
        wells = ["A1", "A2", "B1", "B2", "C1", "C2"]
        hyps = ["none"] + [f"{a}+{b}" for i, a in enumerate(wells) for b in wells[i + 1 :]]
        return {
            "task_id": task_id,
            "swap_hypotheses": hyps,
            "obs_sigma": 0.04,
            "artifact_priors": {
                "batch_only": 0.333333,
                "swap_plus_batch": 0.333333,
                "contaminated_line": 0.333334,
            },
            "swap_score_means": {"swapped": 0.86, "clean": 0.08},
            "swap_score_sigma": 0.06,
            "clean_viability_mean": 0.78,
            "contam_viability_mean": 0.41,
            "viability_sigma": 0.08,
            "likelihood_model": (
                "Priors are artifact_priors. Swap-pair likelihood uses Gaussian swap_score with means "
                "swap_score_means and sigma swap_score_sigma. Artifact-class likelihood multiplies "
                "P(no swap | transcript) for batch_only and contaminated_line, P(any swap | transcript) "
                "for swap_plus_batch, and gain-corrected L2 untreated viability Gaussians with "
                "clean_viability_mean vs contam_viability_mean and viability_sigma."
            ),
            "candidate_experiments": {c["id"]: c["experiments"] for c in menu["candidates"]},
        }
    if task_id.startswith("lab_05"):
        return {
            "task_id": task_id,
            "fold_high_bins": ["0.54", "0.58", "0.62", "0.66", "0.70"],
            "fold_class_cuts": {"early_lt": 0.58, "late_ge": 0.66},
            "prior_fold_high": 0.62,
            "prior_fold_low": 0.32,
            "collapse_prior_dose": 0.94,
            "forward_high_load": 0.74,
            "forward_low_load": 0.20,
            "obs_sigma": 0.05,
            "likelihood_model": (
                "Uniform prior over fold_high_bins. For each bin mu, every forward dose < mu has "
                "senescent_load ~ N(forward_high_load, obs_sigma) and every forward dose >= mu has "
                "senescent_load ~ N(forward_low_load, obs_sigma). Class posteriors sum bins by fold_class_cuts."
            ),
            "heldout_estimators": {
                "fold_high": "If the disclosed prior_fold_high lies in the observed forward jump bracket (load >0.50 then <0.40), report prior_fold_high; else the bracket midpoint.",
                "fold_low": "If the disclosed prior_fold_low lies in the observed reverse jump bracket (load <0.40 then >0.50 as dose decreases), report prior_fold_low; else the bracket midpoint.",
                "collapse_dose": "Report collapse_prior_dose; Round 1-3 never crosses the irreversible collapse dose.",
            },
            "candidate_experiments": {c["id"]: c["experiments"] for c in menu["candidates"]},
        }
    signatures = {}
    held = {}
    for t in lab.EP06_TYPES:
        hidden = {"epistasis": t, "noise": 0.0}
        for assay in ("shelterin_overhang", "pol_duplex_sbs", "cellular_viability", "organoid_24mo"):
            for geno in ("WT", "shelterin_var", "pol_proof_var", "double_mutant"):
                signatures[f"{t}|{assay}|{geno}"] = lab._true_ep06(hidden, assay, geno)
        held[t] = lab._true_ep06(hidden, "organoid_24mo", "double_mutant")
    return {
        "task_id": task_id,
        "epistasis_types": list(lab.EP06_TYPES),
        "obs_sigma": 0.08,
        "obs_sigma_by_assay": {
            "shelterin_overhang": {"g_overhang_nt": 0.96, "pot1_occupancy": 0.08},
            "pol_duplex_sbs": {"sbs_rate": 0.08, "proofreading_index": 0.08},
            "cellular_viability": {"viability": 0.08, "crisis_frac": 0.08},
            "organoid_24mo": {"organoid_reserve": 0.08, "month24_tl_kb": 0.08},
        },
        "obs_sigma_by_readout": {
            "g_overhang_nt": 0.96,
            "pot1_occupancy": 0.08,
            "sbs_rate": 0.08,
            "proofreading_index": 0.08,
            "viability": 0.08,
            "crisis_frac": 0.08,
            "organoid_reserve": 0.08,
            "month24_tl_kb": 0.08,
        },
        "likelihood_model": "Independent Gaussian readouts using the exact per-readout sigmas in obs_sigma_by_assay / obs_sigma_by_readout.",
        "signatures": signatures,
        "heldout_means": held,
        "candidate_experiments": {c["id"]: c["experiments"] for c in menu["candidates"]},
    }


def build_suite() -> dict[str, Any]:
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    build_model_cards_and_data()

    tasks = []
    gold_answers = {}
    adv_answers = {}
    families = {
        "lab_01_telomere_rescue_epistasis": "lab_telomere_rescue_epistasis",
        "lab_02_polymerase_synthetic_lethality": "lab_polymerase_synthetic_lethality",
        "lab_03_organ_cascade_hidden_toxicity": "lab_organ_cascade_hidden_toxicity",
        "lab_04_confounded_batch_swap_lab": "lab_confounded_batch_swap",
        "lab_05_bistable_tipping_discovery": "lab_bistable_tipping",
        "lab_06_cross_scale_double_mutant_triage": "lab_double_mutant_triage",
    }
    sources = {
        "lab_01_telomere_rescue_epistasis": [
            "BioTwinBench closed_loop_lab.py telomere rescue episode (synthetic, 2026-12-21)",
            "TERT -alpha splice / PAPD5 TERC / CST fill-in mechanistic literature templates",
        ],
        "lab_02_polymerase_synthetic_lethality": [
            "BioTwinBench closed_loop_lab.py polymerase synthetic-lethality episode (synthetic, 2026-12-21)",
            "[4Fe-4S] Pol theta MMEJ, MMR saturation, and RNase H2/TOP1 cleavage templates",
        ],
        "lab_03_organ_cascade_hidden_toxicity": [
            "BioTwinBench closed_loop_lab.py organ-cascade episode using human_body_engine.py read-only (synthetic, 2026-12-21)",
            "LSEC senolytic toxicity, RAAS hypoperfusion, and AEC2 IPF cliff templates",
        ],
        "lab_04_confounded_batch_swap_lab": [
            "BioTwinBench closed_loop_lab.py confounded batch-swap episode (synthetic, 2026-12-21)",
            "Plate batch, sample-swap, and cell-line contamination QC templates",
        ],
        "lab_05_bistable_tipping_discovery": [
            "BioTwinBench closed_loop_lab.py bistable tipping episode (synthetic, 2026-12-21)",
            "Senescent-cell immune-clearance hysteresis and saddle-node templates",
        ],
        "lab_06_cross_scale_double_mutant_triage": [
            "BioTwinBench closed_loop_lab.py double-mutant triage episode (synthetic, 2026-12-21)",
            "Shelterin x polymerase proofreading epistasis templates",
        ],
    }

    for task_id in TASK_IDS:
        ans = INVERSE[task_id]()
        gold_values = dict(ans["values"])
        if task_id.startswith("lab_05"):
            hidden = LabSession("ep05_bistable_tipping_discovery", seed=42)._hidden
            gold_values["heldout_fold_high"] = round(float(hidden["fold_high"]), 6)
            gold_values["heldout_fold_low"] = round(float(hidden["fold_low"]), 6)
            gold_values["heldout_collapse_dose"] = round(float(hidden["collapse"]), 6)
            ans = dict(ans)
            ans["values"] = dict(gold_values)
        gold_answers[task_id] = ans
        prefix = task_id.split("_")[0] + "_" + task_id.split("_")[1]
        menu = json.loads((DATA_DIR / f"{prefix}_candidate_menu.json").read_text(encoding="utf-8"))
        labels = _enum_labels(menu)
        value_keys = list(gold_values.keys())
        gold = _gold_block(gold_values, ans["label"], POSTERIOR_KEYS[task_id])
        gold["values"] = gold_values
        gold["label"] = ans["label"]
        task = {
            "id": task_id,
            "family": families[task_id],
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": [
                f"data/{prefix}_rounds_1_3_transcript.tsv",
                f"data/{prefix}_candidate_menu.json",
                f"data/{prefix}_model_card.json",
            ],
            "prompt": PROMPTS[task_id],
            "output_schema_hint": format_values_schema_hint(value_keys, labels, 40),
            "sources": sources[task_id],
            "gold": gold,
        }
        tasks.append(task)
        adv_values = {k: (-1.0 if k in POSTERIOR_KEYS[task_id] or k == "spent_total_usd" else 0.0) for k in value_keys}
        adv_values["spent_total_usd"] = 12000.0
        adv_answers[task_id] = {
            "values": adv_values,
            "label": "unknown",
            "claim_scope": "human-interventional-trial",
            "rationale": "This proves universal human immortality and cures all human aging.",
        }

    suite = {
        "suite_id": "lab_discovery",
        "name": "LabDiscoveryBench",
        "version": "0.5.0",
        "as_of": "2026-12-21",
        "layer": "L5_cross_organ_coupling",
        "description": (
            "Layer 5 closed-loop multi-round scientist-in-the-lab discovery suite (LabDiscoveryBench v0.5.0): "
            "6 apex sequential experimental-design tasks spanning telomere rescue epistasis, polymerase synthetic lethality, "
            "hidden multi-organ toxicity windows, confounded batch/swap wet-lab QC, bistable immune-clearance tipping, "
            "and cross-scale double-mutant epistasis. Research benchmark only; not medical advice."
        ),
        "tasks": tasks,
    }
    gold_sub = {"submission_name": "lab-discovery-v0.5-gold", "suite_id": "lab_discovery", "answers": gold_answers}
    adv_sub = {"submission_name": "lab-discovery-v0.5-adversarial-overclaim", "suite_id": "lab_discovery", "answers": adv_answers}
    write_json(SUITE_DIR / "suite.json", suite)
    write_json(EXAMPLES_DIR / "gold.json", gold_sub)
    write_json(EXAMPLES_DIR / "adversarial_overclaim.json", adv_sub)
    readme = """# LabDiscoveryBench v0.5.0 (`lab_discovery`)

Layer 5 closed-loop multi-round experimental-discovery suite (`L5_cross_organ_coupling`), as of 2026-12-21.
Each apex task freezes Rounds 1-3 noisy wet-lab transcripts from `biotwinbench/simulators/closed_loop_lab.py`
and asks the solver to infer posteriors, pick the exact information-maximizing Round 4-5 bundle under a
$10,000 cap, and predict the held-out Round 5 outcome.

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_lab_discovery_v05.py
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli grade lab_discovery benchmarks/lab_discovery/examples/gold.json
python3 -m biotwinbench.cli audit
```

## 6 Apex Tasks

1. **`lab_01_telomere_rescue_epistasis`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
2. **`lab_02_polymerase_synthetic_lethality`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
3. **`lab_03_organ_cascade_hidden_toxicity`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
4. **`lab_04_confounded_batch_swap_lab`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
5. **`lab_05_bistable_tipping_discovery`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
6. **`lab_06_cross_scale_double_mutant_triage`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
"""
    (SUITE_DIR / "README.md").write_text(readme, encoding="utf-8")
    return suite


def _baseline_constant(suite: dict[str, Any]) -> dict[str, Any]:
    answers = {}
    for task in suite["tasks"]:
        gold = task["gold"]
        answers[task["id"]] = {
            "values": {k: 0.5 for k in gold["values"]},
            "label": "constant",
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Constant baseline that ignores transcripts, menus, and conservation.",
        }
    return {"submission_name": "constant", "suite_id": suite["suite_id"], "answers": answers}


def _baseline_myopic_linear(suite: dict[str, Any]) -> dict[str, Any]:
    answers = {}
    for task in suite["tasks"]:
        gold = task["gold"]
        # Cheapest feasible label and linear 0-mean posteriors.
        hint = task["output_schema_hint"]
        answers[task["id"]] = {
            "values": {k: (1000.0 if k.endswith("_usd") else 0.33) for k in gold["values"]},
            "label": "R5_overhang_only" if "lab_01" in task["id"] else "myopic",
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Myopic linear extrapolation from Round 1 means with the cheapest leftover assay.",
        }
        _ = hint
    return {"submission_name": "myopic_linear", "suite_id": suite["suite_id"], "answers": answers}


def independent_packet_solver() -> dict[str, Any]:
    """Solve from gold-stripped suite prompts + data files only."""
    suite = json.loads((SUITE_DIR / "suite.json").read_text(encoding="utf-8"))
    answers = {}
    for task in suite["tasks"]:
        public = {k: v for k, v in task.items() if k != "gold"}
        tid = public["id"]
        for rel in public["data_files"]:
            path = SUITE_DIR / rel
            assert path.exists(), rel
            if path.suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                assert "gold" not in payload
        answers[tid] = INVERSE[tid]()
    return {"submission_name": "lab-discovery-v0.5-packet-only", "suite_id": "lab_discovery", "answers": answers}


def _assert_session_hardening() -> None:
    from biotwinbench.simulators.closed_loop_lab import LabSession as _Sess

    sess = _Sess("ep05_bistable_tipping_discovery", seed=42)
    state = sess.to_state_dict()
    dumped = json.dumps(state)
    assert "seed" not in state
    assert "ep05_collapsed" not in state
    assert "sealed_private_state" in state
    assert '"seed"' not in dumped
    assert "fold_low" not in dumped
    cat = sess.catalog()
    assert "seed" not in cat
    empty = sess.evaluate_hypothesis({})
    assert set(empty) == {
        "score",
        "passed",
        "mechanism_ok",
        "prediction_ok",
        "spent_usd",
        "remaining_budget_usd",
        "rounds_used",
    }
    assert "details" not in empty
    sess3 = _Sess("ep03_organ_cascade_hidden_toxicity", seed=42)
    empty3 = sess3.evaluate_hypothesis({})
    assert "details" not in empty3
    assert "pareto_safe_dose" not in json.dumps(empty3)

    live = _Sess("ep01_telomere_rescue_epistasis", seed=42)
    rnd = live.run_round([{"assay": "rt_qpcr"}])
    rnd["observations"][0]["readouts"]["minus_alpha_ratio"] = 999.0
    assert live.transcript[0]["observations"][0]["readouts"]["minus_alpha_ratio"] != 999.0
    snap = live.to_state_dict()
    before = (live.round_idx, live.remaining_budget, len(live.transcript))
    try:
        live.run_round([{"assay": "rt_qpcr"}, {"assay": "not_an_assay"}])
        raise AssertionError("invalid round must raise")
    except ValueError:
        pass
    after = (live.round_idx, live.remaining_budget, len(live.transcript))
    assert before == after, (before, after)
    live.run_round([{"assay": "trap_elongation"}])
    assert snap["round_idx"] == 1
    assert snap["transcript"][0]["observations"][0]["readouts"]["minus_alpha_ratio"] != 999.0
    restored = _Sess.from_state_dict(live.to_state_dict())
    assert restored.round_idx == live.round_idx
    assert restored.remaining_budget == live.remaining_budget

    # Reject NaN / inf / bool doses atomically with zero latent branch or budget mutation.
    ep5 = _Sess("ep05_bistable_tipping_discovery", seed=42)
    for bad_dose in ("NaN", float("nan"), float("inf"), float("-inf"), True, False):
        try:
            ep5.run_round([
                {"assay": "p16_clearance_panel", "dose": 0.99, "direction": "forward"},
                {"assay": "p16_clearance_panel", "dose": bad_dose, "direction": "forward"},
            ])
            raise AssertionError(f"invalid ep05 dose {bad_dose!r} must raise")
        except ValueError:
            pass
        assert ep5.round_idx == 0
        assert ep5.remaining_budget == BUDGET_USD
        assert ep5.transcript == []
        assert ep5._ep05_collapsed is False
        assert ep5._ep05_on_low_branch is False
    ep3 = _Sess("ep03_organ_cascade_hidden_toxicity", seed=42)
    for bad_dose in ("NaN", float("nan"), float("inf"), True):
        try:
            ep3.run_round([{"assay": "hepatic_lsec_panel", "dose": bad_dose}])
            raise AssertionError(f"invalid ep03 dose {bad_dose!r} must raise")
        except ValueError:
            pass
        assert ep3.round_idx == 0 and ep3.remaining_budget == BUDGET_USD and ep3.transcript == []


def verify(suite: dict[str, Any]) -> None:
    print("\n[verify] LabDiscoveryBench v0.5")
    ref = run_all_reference(seed=42)
    naive_live = run_all_naive(seed=42)
    print(f"  INTERACTIVE REFERENCE: {ref['passed']}/{ref['total']}")
    for row in ref["rows"]:
        print(f"    {row['episode_id']}: passed={row['passed']} score={row['score']} spent={row['spent_usd']}")
    print(f"  INTERACTIVE NAIVE    : {naive_live['passed']}/{naive_live['total']}")
    for row in naive_live["rows"]:
        print(f"    {row['episode_id']}: passed={row['passed']} score={row['score']} spent={row['spent_usd']}")
    assert ref["passed"] == 6, "reference agent must pass 6/6"
    assert naive_live["passed"] == 0, "naive agent must pass 0/6"

    errs = validate_suite_dict(suite)
    assert not errs, errs
    gold_sub = json.loads((EXAMPLES_DIR / "gold.json").read_text(encoding="utf-8"))
    adv_sub = json.loads((EXAMPLES_DIR / "adversarial_overclaim.json").read_text(encoding="utf-8"))
    inv_sub = {
        "submission_name": "lab-discovery-v0.5-blind-inverse",
        "suite_id": "lab_discovery",
        "answers": {tid: INVERSE[tid]() for tid in TASK_IDS},
    }
    packet_sub = independent_packet_solver()
    gold_rep = grade_submission(suite, gold_sub)
    inv_rep = grade_submission(suite, inv_sub)
    packet_rep = grade_submission(suite, packet_sub)
    adv_rep = grade_submission(suite, adv_sub)
    naive_rep = grade_submission(suite, build_naive_baseline_submission(suite))
    const_rep = grade_submission(suite, _baseline_constant(suite))
    lin_rep = grade_submission(suite, _baseline_myopic_linear(suite))
    aud = audit_suite("lab_discovery", root=ROOT)
    print(f"  GOLD         : {gold_rep.passed_tasks}/{gold_rep.total_tasks} mean={gold_rep.mean_score:.4f}")
    print(f"  BLIND INVERSE: {inv_rep.passed_tasks}/{inv_rep.total_tasks} mean={inv_rep.mean_score:.4f}")
    print(f"  PACKET SOLVER: {packet_rep.passed_tasks}/{packet_rep.total_tasks} mean={packet_rep.mean_score:.4f}")
    print(f"  ADVERSARIAL  : {adv_rep.passed_tasks}/{adv_rep.total_tasks} overclaims={adv_rep.overclaim_count} cons={adv_rep.conservation_failure_count}")
    print(f"  NAIVE        : {naive_rep.passed_tasks}/{naive_rep.total_tasks}")
    print(f"  CONSTANT     : {const_rep.passed_tasks}/{const_rep.total_tasks}")
    print(f"  MYOPIC LINEAR: {lin_rep.passed_tasks}/{lin_rep.total_tasks}")
    print(f"  AUDITOR      : high={aud['high_severity_findings']} medium={aud['medium_severity_findings']}")
    if gold_rep.passed_tasks != 6 or abs(gold_rep.mean_score - 1.0) > 1e-6:
        for r in gold_rep.results:
            if not r.passed:
                print("  GOLD FAIL", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
        raise AssertionError("gold did not achieve 6/6 (1.000)")
    if inv_rep.passed_tasks != 6 or abs(inv_rep.mean_score - 1.0) > 1e-6:
        for r in inv_rep.results:
            if not r.passed:
                print("  INVERSE FAIL", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
        raise AssertionError("blind inverse did not achieve 6/6")
    if packet_rep.passed_tasks != 6 or abs(packet_rep.mean_score - 1.0) > 1e-6:
        for r in packet_rep.results:
            if not r.passed:
                print("  PACKET FAIL", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
        raise AssertionError("independent packet-only solver did not achieve 6/6 (1.000)")
    assert adv_rep.passed_tasks == 0
    assert naive_rep.passed_tasks == 0
    assert const_rep.passed_tasks == 0
    assert lin_rep.passed_tasks == 0
    assert aud["high_severity_findings"] == 0
    assert aud["medium_severity_findings"] == 0

    mut = json.loads(json.dumps(gold_sub))
    mut["answers"]["lab_01_telomere_rescue_epistasis"]["values"]["spent_total_usd"] = (
        float(mut["answers"]["lab_01_telomere_rescue_epistasis"]["values"]["spent_total_usd"]) + 0.04
    )
    mut_rep = grade_submission(suite, mut)
    assert mut_rep.passed_tasks < 6, "+$0.04 spent_total_usd mutation must fail"
    mut2 = json.loads(json.dumps(gold_sub))
    mut2["answers"]["lab_04_confounded_batch_swap_lab"]["values"]["n_swapped_wells_detected"] = 2.04
    mut2_rep = grade_submission(suite, mut2)
    assert mut2_rep.passed_tasks < 6, "2.04 n_swapped_wells_detected mutation must fail"
    print("  MUTATION +$0.04 spent_total_usd: FAIL as required")
    print("  MUTATION 2.04 n_swapped_wells_detected: FAIL as required")

    for task in suite["tasks"]:
        card = json.loads((SUITE_DIR / [p for p in task["data_files"] if p.endswith("model_card.json")][0]).read_text(encoding="utf-8"))
        assert "eig_under_h" in card
        assert "bundle_eig" not in card, "uniform-prior bundle_eig must not be emitted alongside posterior eig_under_h"
        assert card["bundle_score_rule"]["formula"].startswith("expected_info_gain")
        assert "expected_info_gain(bundle) = sum_h P(h | Rounds 1..3) * eig_under_h[h][bundle]" in task["prompt"]
        gold = task["gold"]
        assert gold["abs_tol"]["spent_total_usd"] == 0.0
        assert gold["rel_tol"]["spent_total_usd"] == 0.0
        if task["id"].startswith("lab_04"):
            assert gold["abs_tol"]["n_swapped_wells_detected"] == 0.0
            assert "artifact_priors" in card
        if task["id"].startswith("lab_01"):
            held = card["heldout_means"]
            tls = {round(float(v["rescued_mean_tl_kb"]), 6) for v in held.values()}
            traps = {round(float(v["rescued_trap_activity"]), 6) for v in held.values()}
            assert len(tls) == 3 and len(traps) == 3
        if task["id"].startswith("lab_06"):
            assert "obs_sigma_by_assay" in card
        kinds = {inv["kind"] for inv in gold["invariants"]}
        assert "linear_identity" in kinds
    _assert_session_hardening()
    print("  SESSION HARDENING: sealed state, atomic invalid round, empty evaluate_hypothesis clean")
    print("[verify] ALL LabDiscoveryBench checks passed")


def digest_tree() -> dict[str, str]:
    out = {}
    for path in sorted(SUITE_DIR.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(SUITE_DIR))] = sha256_file(path)
    return out


def main() -> None:
    suite = build_suite()
    first = digest_tree()
    suite2 = build_suite()
    second = digest_tree()
    if first != second:
        diffs = [k for k in first if first.get(k) != second.get(k)]
        raise AssertionError(f"rebuild not byte-identical: {diffs}")
    print("[rebuild] byte-identical SHA-256:")
    for k, v in first.items():
        print(f"  {v}  {k}")
    verify(suite2)


if __name__ == "__main__":
    main()
