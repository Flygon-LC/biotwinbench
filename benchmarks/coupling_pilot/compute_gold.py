#!/usr/bin/env python3
"""Recompute CouplingBench v0.1 gold values with classical RK4 (stdlib only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARAMS = json.loads((ROOT / "data" / "organ_ode_params.json").read_text(encoding="utf-8"))


def rk4_step(f, t, y, dt):
    k1 = f(t, y)
    y2 = [yi + 0.5 * dt * k for yi, k in zip(y, k1)]
    k2 = f(t + 0.5 * dt, y2)
    y3 = [yi + 0.5 * dt * k for yi, k in zip(y, k2)]
    k3 = f(t + 0.5 * dt, y3)
    y4 = [yi + dt * k for yi, k in zip(y, k3)]
    k4 = f(t + dt, y4)
    return [yi + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d) for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]


def integrate(f, t0, y0, t1, dt, record_times=()):
    t = float(t0)
    y = [float(v) for v in y0]
    rec = {}
    wanted = sorted(float(x) for x in record_times)
    wi = 0
    if wanted and abs(t - wanted[0]) <= 1e-12:
        rec[wanted[0]] = list(y)
        wi = 1
    n = int(round((t1 - t0) / dt))
    for i in range(n):
        y = rk4_step(f, t, y, dt)
        t = t0 + (i + 1) * dt
        while wi < len(wanted) and t + 1e-12 >= wanted[wi]:
            rec[wanted[wi]] = list(y)
            wi += 1
    return y, rec


def round_map(d, nd=8):
    return {k: (round(v, nd) if isinstance(v, float) else v) for k, v in d.items()}


def solve_cardiorenal():
    p = PARAMS["cardiorenal_raas_aging_ode"]

    def f(t, y):
        MAP, GFR, A = y
        N = math.exp(-p["k_nephron_per_year"] * max(0.0, t - p["age_start_years"]))
        C = p["C0"] * math.exp(-p["k_stiff_per_year"] * max(0.0, t - p["age_start_years"]))
        MAP_star = p["MAP0_mmHg"] * (p["C0"] / C) ** p["eta_stiff"] * (1.0 + p["k_svr"] * (A - p["RAAS0"]))
        GFR_star = (
            p["GFR0_ml_min"]
            * N
            * (max(MAP, 1.0) / p["MAP0_mmHg"]) ** p["eta_auto"]
            / (1.0 + p["k_gfr_raas"] * max(0.0, A - p["RAAS0"]))
        )
        A_star = (
            p["RAAS0"]
            * (p["GFR0_ml_min"] / max(GFR, p["gfr_floor_ml_min"])) ** p["gamma_gfr"]
            * (p["MAP0_mmHg"] / max(MAP, p["map_floor_mmHg"])) ** p["gamma_map"]
        )
        return [
            (MAP_star - MAP) / p["tau_map_years"],
            (GFR_star - GFR) / p["tau_gfr_years"],
            (A_star - A) / p["tau_raas_years"],
        ]

    y0 = [
        p["initial_state"]["MAP_mmHg"],
        p["initial_state"]["GFR_ml_min"],
        p["initial_state"]["RAAS_activity"],
    ]
    _, rec = integrate(
        f,
        p["age_start_years"],
        y0,
        p["age_end_years"],
        p["dt_years"],
        record_times=(30.0, 50.0, 70.0),
    )
    m30, g30, a30 = rec[30.0]
    m50, g50, a50 = rec[50.0]
    m70, g70, a70 = rec[70.0]
    return round_map(
        {
            "MAP_age30_mmHg": m30,
            "GFR_age30_ml_min": g30,
            "RAAS_age30": a30,
            "MAP_age50_mmHg": m50,
            "GFR_age50_ml_min": g50,
            "RAAS_age50": a50,
            "MAP_age70_mmHg": m70,
            "GFR_age70_ml_min": g70,
            "RAAS_age70": a70,
            "MAP_rise_40y_mmHg": m70 - m30,
            "GFR_decline_40y_ml_min": g30 - g70,
        }
    )


def solve_glp1():
    p = PARAMS["metabolic_glp1_lean_mass_tradeoff"]
    out = {}
    for name, ph in p["phenotypes"].items():
        def f(t, y, ph=ph):
            dose = min(1.0, max(0.0, t / p["titration_weeks"]))
            deficit = p["D_max_kcal_per_week"] * dose * ph["adherence"]
            d_fat = -(deficit / p["kcal_per_kg_fat"]) * ph["phi_fat"]
            d_lean = -(deficit / p["kcal_per_kg_lean"]) * (1.0 - ph["phi_fat"])
            return [d_fat, d_lean]

        y, _ = integrate(f, 0.0, [ph["fat0_kg"], ph["lean0_kg"]], p["horizon_weeks"], p["dt_weeks"])
        fat_loss = ph["fat0_kg"] - y[0]
        lean_loss = ph["lean0_kg"] - y[1]
        total = fat_loss + lean_loss
        prefix = "young" if name.startswith("young") else "older"
        out[f"{prefix}_fat_loss_kg"] = fat_loss
        out[f"{prefix}_lean_loss_kg"] = lean_loss
        out[f"{prefix}_total_weight_loss_kg"] = total
        out[f"{prefix}_lean_fraction_of_loss"] = lean_loss / total
        out[f"{prefix}_fat_end_kg"] = y[0]
        out[f"{prefix}_lean_end_kg"] = y[1]
    return round_map(out)


def solve_bridge():
    p = PARAMS["telomere_senescence_inflammaging_bridge"]

    def f_crit(L):
        return 1.0 / (1.0 + math.exp((L - p["L_crit_kb"]) / p["sigma_kb"]))

    def simulate(multiplier):
        def f(t, y):
            L, S, I, R = y
            c = (
                p["c0_per_year"]
                * math.exp(-p["k_immune_per_year"] * max(0.0, t - p["age_start_years"]))
                * multiplier
            )
            dL = -p["v_attrition_kb_per_year"]
            dS = p["g_sen_per_year"] * f_crit(L) * (1.0 - S / p["S_max"]) - c * S
            dI = p["p_sasp_per_year"] * S - p["k_cyto_clear_per_year"] * I
            dR = -p["alpha_reserve_per_year"] * I * R
            return [dL, dS, dI, dR]

        y0 = [
            p["initial_state"]["mean_telomere_kb"],
            p["initial_state"]["senescent_burden"],
            p["initial_state"]["inflammaging_load"],
            p["initial_state"]["organ_reserve"],
        ]
        y, rec = integrate(
            f,
            p["age_start_years"],
            y0,
            p["age_end_years"],
            p["dt_years"],
            record_times=(20.0, 45.0, 70.0),
        )
        return y, rec

    yb, rb = simulate(1.0)
    yi, ri = simulate(p["immune_clearance_intervention_multiplier"])
    return round_map(
        {
            "telomere_kb_age70": yb[0],
            "f_crit_age70": f_crit(yb[0]),
            "S_baseline_age45": rb[45.0][1],
            "S_baseline_age70": yb[1],
            "I_baseline_age70": yb[2],
            "R_baseline_age70": yb[3],
            "S_intervention_age70": yi[1],
            "I_intervention_age70": yi[2],
            "R_intervention_age70": yi[3],
            "reserve_gain_age70": yi[3] - yb[3],
            "S_reduction_age70": yb[1] - yi[1],
        }
    )


def solve_pbpk():
    p = PARAMS["two_compartment_pbpk_hepatic_renal"]

    def f(t, y):
        A1, A2, Ah, Ar, auc = y
        C1 = A1 / p["V1_L"]
        C2 = A2 / p["V2_L"]
        dA1 = -(p["CL_hepatic_L_per_h"] + p["CL_renal_L_per_h"]) * C1 - p["Q_L_per_h"] * (C1 - C2)
        dA2 = p["Q_L_per_h"] * (C1 - C2)
        dAh = p["CL_hepatic_L_per_h"] * C1
        dAr = p["CL_renal_L_per_h"] * C1
        dAUC = C1
        return [dA1, dA2, dAh, dAr, dAUC]

    y0 = [
        p["initial_state"]["A_central_mg"],
        p["initial_state"]["A_peripheral_mg"],
        p["initial_state"]["A_excreted_hepatic_mg"],
        p["initial_state"]["A_excreted_renal_mg"],
        p["initial_state"]["AUC_central_mg_h_per_L"],
    ]
    y, _ = integrate(f, 0.0, y0, p["t_end_h"], p["dt_h"])
    cmax = p["dose_mg"] / p["V1_L"]
    return round_map(
        {
            "Cmax_mg_per_L": cmax,
            "AUC_0_24_mg_h_per_L": y[4],
            "C_central_24h_mg_per_L": y[0] / p["V1_L"],
            "excreted_hepatic_mg": y[2],
            "excreted_renal_mg": y[3],
            "remaining_central_mg": y[0],
            "remaining_peripheral_mg": y[1],
            "mass_sum_mg": y[0] + y[1] + y[2] + y[3],
        }
    )


def all_gold():
    return {
        "cardiorenal_raas_aging_ode": solve_cardiorenal(),
        "metabolic_glp1_lean_mass_tradeoff": solve_glp1(),
        "telomere_senescence_inflammaging_bridge": solve_bridge(),
        "two_compartment_pbpk_hepatic_renal": solve_pbpk(),
    }


if __name__ == "__main__":
    print(json.dumps(all_gold(), indent=2))
