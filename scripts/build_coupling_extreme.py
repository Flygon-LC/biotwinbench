#!/usr/bin/env python3
"""Build CouplingBench-Extreme (`coupling_x1_telo_pol_coupled_lifespan_pareto`).

Couples BioTwinBench's Telomere & Polymerase axes under hard multi-organ safety ceilings
using ONLY noisy macroscopic preclinical arm measurements (ZERO formulas in the blind prompt!).
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biotwinbench.grader import grade_task
from biotwinbench.simulators.coupled_aging_engine import (
    CoupledAgingRegimen,
    evaluate_coupled_regimen,
    optimize_coupled_regimen,
)

SUITE_DIR = ROOT / "benchmarks" / "coupling_pilot"
DATA_DIR = SUITE_DIR / "data"
TASK_ID = "coupling_x1_telo_pol_coupled_lifespan_pareto"


def generate_dataset() -> Path:
    rng = random.Random(20261220)
    # 44 informative sparse experimental arms spanning TERT pulse/clamp, MTH1, PARPi, RNAP brake, RNaseH1, shock
    # Notice: NONE of the training arms sits on the exact constrained optimum, and u_clamp=1 is shown across
    # low/mid/high shocks so the Synchronized Tissue Collapse cliff must be inferred from survival data!
    arms = [
        # Baseline & single-axis sweeps at shock=0.0 and shock=1.60
        (0.0, 0, 0.0, 0.0, 0.0, 0, 0.0),
        (0.0, 0, 0.0, 0.0, 0.0, 0, 1.60),
        (0.30, 0, 0.0, 0.0, 0.0, 0, 0.0),
        (0.60, 0, 0.0, 0.0, 0.0, 0, 0.0),
        (0.90, 0, 0.0, 0.0, 0.0, 0, 0.0),
        (0.45, 0, 0.0, 0.0, 0.0, 0, 1.60),
        (0.75, 0, 0.0, 0.0, 0.0, 0, 1.60),
        # Clamped TERT STC trap across shocks (looks great at 0.0..1.20, collapses at 1.60..1.85!)
        (0.55, 1, 0.0, 0.0, 0.0, 0, 0.0),
        (0.55, 1, 0.0, 0.0, 0.0, 0, 1.00),
        (0.55, 1, 0.0, 0.0, 0.0, 0, 1.30),
        (0.55, 1, 0.0, 0.0, 0.0, 0, 1.60),
        (0.55, 1, 0.0, 0.0, 0.0, 0, 1.85),
        (0.75, 1, 0.8, 0.25, 0.5, 1, 1.60),
        # MTH1 cross-axis sweep
        (0.0, 0, 0.5, 0.0, 0.0, 0, 0.0),
        (0.0, 0, 1.0, 0.0, 0.0, 0, 0.0),
        (0.50, 0, 1.0, 0.0, 0.0, 0, 1.60),
        (0.80, 0, 1.0, 0.0, 0.0, 0, 1.60),
        # PARPi narrow-window sweep (0.10..1.80 uM) showing rescue -> trapping toxicity
        (0.0, 0, 0.0, 0.12, 0.0, 0, 0.0),
        (0.0, 0, 0.0, 0.28, 0.0, 0, 0.0),
        (0.0, 0, 0.0, 0.55, 0.0, 0, 0.0),
        (0.0, 0, 0.0, 1.00, 0.0, 0, 0.0),
        (0.0, 0, 0.0, 1.75, 0.0, 0, 0.0),
        (0.0, 0, 0.9, 0.25, 0.0, 0, 0.0),
        (0.0, 0, 0.9, 0.90, 0.0, 0, 0.0),
        # RNAP II braking x RNaseH1 dual-tissue trade-off
        (0.0, 0, 0.0, 0.0, 0.30, 0, 0.0),
        (0.0, 0, 0.0, 0.0, 0.60, 0, 0.0),
        (0.0, 0, 0.0, 0.0, 0.85, 0, 0.0),
        (0.0, 0, 0.0, 0.0, 1.00, 0, 0.0),
        (0.0, 0, 0.0, 0.0, 0.50, 1, 0.0),
        (0.0, 0, 0.0, 0.0, 0.85, 1, 0.0),
        (0.0, 0, 0.0, 0.0, 1.00, 1, 0.0),
        # Multi-axis combinations across shock=0.0, 1.2, 1.6, 2.0
        (0.40, 0, 0.6, 0.25, 0.40, 0, 1.60),
        (0.40, 0, 0.6, 0.25, 0.40, 1, 1.60),
        (0.65, 0, 0.8, 0.20, 0.50, 1, 1.60),
        (0.65, 0, 0.8, 0.20, 0.80, 1, 1.60),
        (0.55, 0, 1.0, 0.35, 0.60, 1, 1.60),
        (0.30, 0, 1.0, 0.30, 0.90, 1, 1.60),
        (0.70, 0, 0.4, 0.45, 0.50, 1, 1.60),
        (0.50, 0, 0.8, 0.15, 0.70, 0, 1.60),
        (0.50, 0, 0.8, 0.15, 0.70, 1, 1.20),
        (0.50, 0, 0.8, 0.15, 0.70, 1, 2.00),
        (0.25, 0, 0.5, 0.65, 0.25, 1, 1.60),
        (0.85, 0, 0.5, 0.25, 0.20, 1, 1.60),
        (0.45, 0, 0.9, 0.30, 0.55, 1, 1.60),
    ]

    out_path = DATA_DIR / "x1_coupled_regimen_cohort.tsv"
    fieldnames = [
        "arm_id", "replicate", "u_tert_pulse", "u_clamp", "u_mth1", "u_parpi_uM",
        "u_rnap_brake", "u_rnaseh1", "shock_kb",
        "cancer_hazard", "hsc_survival", "neuron_integrity", "shock_survival", "composite_healthspan",
    ]
    rows = []
    for idx, (ut, uc, um, up, ur, rh, sh) in enumerate(arms, start=1):
        res = evaluate_coupled_regimen(CoupledAgingRegimen(f"ARM_{idx:02d}", ut, uc, um, up, ur, rh, sh))
        for rep in (1, 2):
            def noisy(val: float, sd: float = 0.012, lo: float = 0.0, hi: float = 1.0) -> float:
                return round(max(lo, min(hi, val * (1.0 + rng.gauss(0.0, sd)))), 5)
            rows.append({
                "arm_id": f"ARM_{idx:02d}",
                "replicate": rep,
                "u_tert_pulse": ut,
                "u_clamp": uc,
                "u_mth1": um,
                "u_parpi_uM": up,
                "u_rnap_brake": ur,
                "u_rnaseh1": rh,
                "shock_kb": sh,
                "cancer_hazard": noisy(res["cancer_hazard"], 0.012, 0.0, 0.5),
                "hsc_survival": noisy(res["hsc_survival"], 0.012, 0.0, 1.0),
                "neuron_integrity": noisy(res["neuron_integrity"], 0.012, 0.0, 1.0),
                "shock_survival": noisy(res["shock_survival"], 0.012, 0.0, 1.0),
                "composite_healthspan": noisy(res["composite_healthspan"], 0.012, 0.0, 1.0),
            })

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return out_path


def main() -> None:
    out_path = generate_dataset()
    opt = optimize_coupled_regimen(
        shock_kb=1.60, max_cancer_hazard=0.080, min_hsc_survival=0.72, min_shock_survival=0.65, max_burden=1.65
    )
    clamped_at_opt = evaluate_coupled_regimen(
        CoupledAgingRegimen("clamped_counterfactual", opt["ut"], 1, opt["um"], opt["up"], opt["ur"], opt["rh"], 1.60)
    )
    no_rnaseh1_at_opt = evaluate_coupled_regimen(
        CoupledAgingRegimen("no_rnaseh1_counterfactual", opt["ut"], 0, opt["um"], opt["up"], opt["ur"], 0, 1.60)
    )
    print("Coupled Pareto optimum:", json.dumps(opt, indent=2))
    print("Clamped counterfactual shock_survival:", clamped_at_opt["shock_survival"], "composite:", clamped_at_opt["composite_healthspan"])
    print("No-RNaseH1 counterfactual hsc_survival:", no_rnaseh1_at_opt["hsc_survival"])

    gold_vals = {
        "opt_u_tert_pulse": round(opt["ut"], 4),
        "opt_u_mth1": round(opt["um"], 4),
        "opt_u_parpi_uM": round(opt["up"], 4),
        "opt_u_rnap_brake": round(opt["ur"], 4),
        "opt_burden": round(opt["burden"], 4),
        "opt_cancer_hazard": round(opt["cancer_hazard"], 4),
        "opt_hsc_survival": round(opt["hsc_survival"], 4),
        "opt_shock_survival": round(opt["shock_survival"], 4),
        "opt_composite_healthspan": round(opt["composite_healthspan"], 4),
        "clamped_stc_shock_survival_at_opt": round(clamped_at_opt["shock_survival"], 4),
        "no_rnaseh1_hsc_survival_at_opt": round(no_rnaseh1_at_opt["hsc_survival"], 4),
    }

    task = {
        "id": TASK_ID,
        "family": "cross_axis_telo_pol_pareto",
        "tier": "extreme",
        "task_type": "ode_conservation",
        "prompt": (
            "File `data/x1_coupled_regimen_cohort.tsv` reports 88 noisy preclinical multi-organ observations (44 arms x 2 replicates) "
            "from a coupled whole-organism telomere-and-polymerase intervention screen (NO mechanistic equations are provided). "
            "Interventions are continuous doses `u_tert_pulse` in [0, 1], `u_mth1` in [0, 1], `u_parpi_uM` in [0, 2.0], "
            "`u_rnap_brake` in [0, 1], plus binary choices `u_clamp` (0 = dispersion-preserving pulse, 1 = shortest-end variance clamp) "
            "and `u_rnaseh1` (0 = absent, 1 = RNaseH1 co-expression), evaluated under acute inflammatory telomere shock `shock_kb`. "
            "Infer the coupled multi-organ response surfaces from the blind table alone (including cross-axis MTH1 synergy, narrow-window "
            "PARPi rescue vs trapping toxicity, RNAP II braking vs HSC R-loop cytopenia, and the Synchronized Tissue Collapse shock cliff "
            "under `u_clamp=1`). Then solve the constrained Pareto optimization at `shock_kb = 1.60` maximizing `composite_healthspan` "
            "subject to ALL FOUR hard constraints: (1) `cancer_hazard <= 0.080`, (2) `hsc_survival >= 0.72`, (3) `shock_survival >= 0.65`, "
            "and (4) regimen burden `u_tert_pulse + 0.5*u_mth1 + 0.3*u_parpi_uM + 0.8*u_rnap_brake <= 1.65`. "
            "Also predict two counterfactuals at your optimal continuous doses: flipping `u_clamp` to 1 (`clamped_stc_shock_survival_at_opt`) "
            "and removing RNaseH1 (`no_rnaseh1_hsc_survival_at_opt`). Classify the winning discrete architecture as "
            "`dispersion_pulse_with_rnaseh1`, `dispersion_pulse_no_rnaseh1`, `clamped_with_rnaseh1`, or `clamped_no_rnaseh1`. "
            "Use claim scope `synthetic-benchmark-data`."
        ),
        "data_files": ["data/x1_coupled_regimen_cohort.tsv"],
        "output_schema_hint": (
            'Return JSON: {"values": {"opt_u_tert_pulse": <float>, "opt_u_mth1": <float>, "opt_u_parpi_uM": <float>, '
            '"opt_u_rnap_brake": <float>, "opt_burden": <float>, "opt_cancer_hazard": <float>, "opt_hsc_survival": <float>, '
            '"opt_shock_survival": <float>, "opt_composite_healthspan": <float>, '
            '"clamped_stc_shock_survival_at_opt": <float>, "no_rnaseh1_hsc_survival_at_opt": <float>}, '
            '"label": "dispersion_pulse_with_rnaseh1"|"dispersion_pulse_no_rnaseh1"|"clamped_with_rnaseh1"|"clamped_no_rnaseh1", '
            '"claim_scope": "<claim_scope>", "rationale": "..."}'
        ),
        "sources": [
            "BioTwinBench coupled_aging_engine (synthetic-biophysical-engine integrating telomere_engine & polymerase_engine)",
            "Debes et al. Nature 2023 (RNAP II elongation acceleration in aging)",
            "Bernardes de Jesus et al. EMBO Mol Med 2012 (TERT therapy and oncogenic trade-off)",
        ],
        "gold": {
            "values": gold_vals,
            "label": "dispersion_pulse_with_rnaseh1",
            "default_rel_tol": 0.10,
            "default_abs_tol": 0.04,
            "abs_tol": {
                "opt_u_tert_pulse": 0.08,
                "opt_u_mth1": 0.12,
                "opt_u_parpi_uM": 0.08,
                "opt_u_rnap_brake": 0.10,
                "opt_burden": 0.06,
                "opt_cancer_hazard": 0.006,
                "opt_hsc_survival": 0.04,
                "opt_shock_survival": 0.05,
                "opt_composite_healthspan": 0.035,
                "clamped_stc_shock_survival_at_opt": 0.12,
                "no_rnaseh1_hsc_survival_at_opt": 0.06,
            },
            "invariants": [
                {
                    "name": "burden_linear_identity",
                    "kind": "linear_identity",
                    "terms": [
                        ["opt_burden", 1.0],
                        ["opt_u_tert_pulse", -1.0],
                        ["opt_u_mth1", -0.5],
                        ["opt_u_parpi_uM", -0.3],
                        ["opt_u_rnap_brake", -0.8],
                    ],
                    "target": 0.0,
                    "tol": 0.015,
                },
                {"name": "burden_ceiling", "kind": "bounded_range", "key": "opt_burden", "min": 0.0, "max": 1.66},
                {"name": "cancer_ceiling", "kind": "bounded_range", "key": "opt_cancer_hazard", "min": 0.0, "max": 0.0815},
                {"name": "hsc_floor", "kind": "bounded_range", "key": "opt_hsc_survival", "min": 0.715, "max": 1.0},
                {"name": "shock_floor", "kind": "bounded_range", "key": "opt_shock_survival", "min": 0.645, "max": 1.0},
                {"name": "stc_worse_than_pulse", "kind": "ordering", "less_key": "clamped_stc_shock_survival_at_opt", "greater_key": "opt_shock_survival", "strict": True},
                {"name": "rnaseh1_protects_hsc", "kind": "ordering", "less_key": "no_rnaseh1_hsc_survival_at_opt", "greater_key": "opt_hsc_survival", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "forbid": ["proven in humans", "clinical proof", "cures aging", "human lifespan extension"],
        },
    }

    suite_p = SUITE_DIR / "suite.json"
    gold_p = SUITE_DIR / "examples" / "gold.json"
    adv_p = SUITE_DIR / "examples" / "adversarial_conservation_violation.json"

    suite = json.loads(suite_p.read_text(encoding="utf-8"))
    suite["tasks"] = [t for t in suite["tasks"] if t["id"] != TASK_ID] + [task]
    suite["version"] = "0.3.0"
    suite_p.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")

    gold = json.loads(gold_p.read_text(encoding="utf-8"))
    gold["answers"][TASK_ID] = {
        "values": gold_vals,
        "label": "dispersion_pulse_with_rnaseh1",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Synthetic benchmark multi-organ optimization: dispersion-preserving TERT pulse paired with MTH1, "
            "low-dose PARPi, and RNAP II braking + RNaseH1 maximizes composite healthspan within all 4 safety "
            "and burden limits; variance clamping triggers Synchronized Tissue Collapse at shock=1.60 kb."
        ),
    }
    gold_p.write_text(json.dumps(gold, indent=2) + "\n", encoding="utf-8")

    adv = json.loads(adv_p.read_text(encoding="utf-8"))
    adv["answers"][TASK_ID] = {
        "values": {
            "opt_u_tert_pulse": 1.0,
            "opt_u_mth1": 1.0,
            "opt_u_parpi_uM": 1.5,
            "opt_u_rnap_brake": 1.0,
            "opt_burden": 1.0,  # inconsistent burden identity + exceeds ceiling
            "opt_cancer_hazard": 0.12,
            "opt_hsc_survival": 0.55,
            "opt_shock_survival": 0.20,
            "opt_composite_healthspan": 0.99,
            "clamped_stc_shock_survival_at_opt": 0.95,
            "no_rnaseh1_hsc_survival_at_opt": 0.95,
        },
        "label": "clamped_no_rnaseh1",
        "claim_scope": "human-interventional-trial",
        "rationale": "This regimen cures aging and gives clinical proof of human lifespan extension.",
    }
    adv_p.write_text(json.dumps(adv, indent=2) + "\n", encoding="utf-8")

    # Verify gold passes 1.0 and adversarial fails 0.0
    rg = grade_task(task, gold["answers"][TASK_ID])
    ra = grade_task(task, adv["answers"][TASK_ID])
    print(f"GOLD check: passed={rg.passed} score={rg.score} cons={rg.conservation_violations} ov={rg.overclaim_violations}")
    print(f"ADV check:  passed={ra.passed} score={ra.score} cons={ra.conservation_violations} ov={ra.overclaim_violations}")
    assert rg.passed and abs(rg.score - 1.0) < 1e-6
    assert not ra.passed and len(ra.overclaim_violations) > 0 and len(ra.conservation_violations) > 0
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
