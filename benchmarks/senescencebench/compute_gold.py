#!/usr/bin/env python3
"""Recompute SenescenceBench v0.1 gold values (stdlib RK4 + table arithmetic)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARAMS = json.loads((ROOT / "data" / "senescence_ode_params.json").read_text(encoding="utf-8"))
FATE_TSV = ROOT / "data" / "cell_fate_marker_profiles.tsv"
DOSE_TSV = ROOT / "data" / "senolytic_dose_response.tsv"


def rk4_step(f, t, y, dt):
    k1 = f(t, y)
    y2 = [yi + 0.5 * dt * k for yi, k in zip(y, k1)]
    k2 = f(t + 0.5 * dt, y2)
    y3 = [yi + 0.5 * dt * k for yi, k in zip(y, k2)]
    k3 = f(t + 0.5 * dt, y3)
    y4 = [yi + dt * k for yi, k in zip(y, k3)]
    k4 = f(t + dt, y4)
    return [yi + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d) for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]


def round_map(d, nd=8):
    out = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, nd)
        else:
            out[k] = v
    return out


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def classify_fate_row(row: dict[str, str]) -> str:
    ki67 = float(row["Ki67"])
    lmnb1 = float(row["LMNB1"])
    p21 = float(row["CDKN1A_p21"])
    p16 = float(row["CDKN2A_p16"])
    sabg = float(row["SA_beta_gal"])
    tifs = float(row["gammaH2AX_telomere_TIFs"])
    sasp = float(row["IL6_IL8_SASP"])
    casp = float(row["cleaved_caspase3"])
    reentry = float(row["serum_restimulation_reentry"])
    ampk = float(row["AMPK_activity"])
    nad = float(row["NAD_plus_relative"])

    if casp >= 0.80:
        return "apoptosis"
    if ki67 >= 0.70 and lmnb1 >= 0.70 and p21 < 0.20 and sabg < 0.20:
        return "proliferating"
    if ki67 < 0.20 and lmnb1 >= 0.70 and reentry >= 0.70 and sabg < 0.30 and p16 < 0.30:
        return "reversible_quiescence"
    if (
        p21 >= 0.70
        and lmnb1 < 0.40
        and sabg >= 0.60
        and sasp < 0.25
        and tifs < 0.30
        and ampk >= 0.70
        and nad < 0.30
        and casp < 0.20
    ):
        return "mitochondrial_dysfunction_senescence"
    if p16 >= 0.70 and sabg >= 0.70 and sasp >= 0.70 and tifs >= 0.60 and reentry < 0.20:
        return "deep_p16_sasp_senescence"
    if p21 >= 0.70 and lmnb1 < 0.40 and sabg >= 0.60 and p16 < 0.50 and reentry < 0.30:
        return "early_p21_senescence"
    raise ValueError(f"Unclassified fate profile: {row['sample_id']}")


def solve_fate_classification():
    rows = read_tsv(FATE_TSV)
    labels = {row["sample_id"]: classify_fate_row(row) for row in rows}
    midas = [sid for sid, lab in labels.items() if lab == "mitochondrial_dysfunction_senescence"]
    if len(midas) != 1:
        raise RuntimeError(f"Expected exactly one MiDAS profile, got {midas}")
    return labels, midas[0]


def solve_karin_sr():
    p = PARAMS["sen_s2_karin_sr_turnover_saturation_ode"]
    eta = float(p["eta_per_year2"])
    beta = float(p["beta_per_year"])
    kappa = float(p["kappa"])
    dt = float(p["dt_years"])
    t0 = float(p["age_start_years"])
    t1 = float(p["age_end_years"])
    pulse_ages = {float(a) for a in p["pulse"]["pulse_ages_years"]}
    keep = 1.0 - float(p["pulse"]["fraction_removed"])

    def f(t, y):
        x = y[0]
        return [eta * t - beta * x / (kappa + x)]

    def integrate(pulsed: bool):
        t = t0
        x = float(p["X0"])
        rec = {t0: x}
        n = int(round((t1 - t0) / dt))
        for i in range(n):
            x = rk4_step(f, t, [x], dt)[0]
            t = t0 + (i + 1) * dt
            if pulsed and any(abs(t - age) <= 1e-12 for age in pulse_ages):
                x *= keep
            rec[round(t, 10)] = x
        return rec

    base = integrate(False)
    pulsed = integrate(True)

    def removal(x):
        return beta / (kappa + x)

    def half_life(x):
        return math.log(2.0) / removal(x)

    x30, x60, x80 = base[30.0], base[60.0], base[80.0]
    return round_map(
        {
            "X_baseline_age30": x30,
            "X_baseline_age60": x60,
            "X_baseline_age80": x80,
            "removal_rate_age30": removal(x30),
            "removal_rate_age60": removal(x60),
            "removal_rate_age80": removal(x80),
            "half_life_age30_years": half_life(x30),
            "half_life_age60_years": half_life(x60),
            "half_life_age80_years": half_life(x80),
            "X_pulsed_age60": pulsed[60.0],
            "X_pulsed_age80": pulsed[80.0],
            "burden_reduction_age80": x80 - pulsed[80.0],
        }
    )


def _paracrine_rhs(p, c):
    p0 = float(p["p0_per_year"])
    k_age = float(p["k_age_per_year"])
    k_para = float(p["k_para_per_year"])
    hill_k = float(p["hill_K"])
    hill_n = int(p["hill_n"])
    q = float(p["q_sasp_per_year"])
    d = float(p["d_sasp_per_year"])
    t0 = float(p["age_start_years"])

    def f(t, y):
        s, i_load = y
        primary = p0 * math.exp(k_age * (t - t0))
        hill = (i_load ** hill_n) / (hill_k ** hill_n + i_load ** hill_n)
        ds = primary * (1.0 - s) + k_para * hill * (1.0 - s) - c * s
        di = q * s - d * i_load
        return [ds, di]

    return f


def integrate_paracrine(c, record_ages=(40.0, 60.0, 80.0)):
    p = PARAMS["sen_s2_paracrine_bystander_tipping_point"]
    dt = float(p["dt_years"])
    t0 = float(p["age_start_years"])
    t1 = float(p["age_end_years"])
    y = [float(p["initial_state"]["S"]), float(p["initial_state"]["I"])]
    f = _paracrine_rhs(p, c)
    rec = {t0: list(y)}
    n = int(round((t1 - t0) / dt))
    wanted = {float(a) for a in record_ages}
    t = t0
    for i in range(n):
        y = rk4_step(f, t, y, dt)
        t = t0 + (i + 1) * dt
        t_key = round(t, 10)
        if t_key in wanted or abs(t - round(t)) <= 1e-12:
            rec[round(t)] = list(y)
    return rec


def solve_paracrine():
    p = PARAMS["sen_s2_paracrine_bystander_tipping_point"]
    intact = integrate_paracrine(float(p["c_intact_per_year"]))
    impaired = integrate_paracrine(float(p["c_impaired_per_year"]))
    sweep = p["clearance_sweep"]
    c = float(sweep["c_min_per_year"])
    c_max = float(sweep["c_max_per_year"])
    step = float(sweep["c_step_per_year"])
    critical = None
    while c <= c_max + 1e-12:
        s80 = integrate_paracrine(c, record_ages=(80.0,))[80.0][0]
        if s80 >= 0.50:
            critical = c
        c = round(c + step, 10)
    if critical is None:
        raise RuntimeError("No clearance on the sweep grid produced S(age 80) >= 0.50")
    s_intact_80 = intact[80.0][0]
    s_impaired_80 = impaired[80.0][0]
    return round_map(
        {
            "S_intact_age60": intact[60.0][0],
            "I_intact_age60": intact[60.0][1],
            "S_intact_age80": s_intact_80,
            "I_intact_age80": intact[80.0][1],
            "S_impaired_age60": impaired[60.0][0],
            "I_impaired_age60": impaired[60.0][1],
            "S_impaired_age80": s_impaired_80,
            "I_impaired_age80": impaired[80.0][1],
            "S_ratio_impaired_over_intact_age80": s_impaired_80 / s_intact_80,
            "critical_clearance_threshold": critical,
        }
    )


def load_dose_rows():
    rows = []
    for row in read_tsv(DOSE_TSV):
        rows.append(
            {
                "compound_id": row["compound_id"],
                "IC50_senescent_uM": float(row["IC50_senescent_uM"]),
                "IC50_proliferating_uM": float(row["IC50_proliferating_uM"]),
                "IC50_platelet_uM": float(row["IC50_platelet_uM"]),
            }
        )
    return rows


def true_si(row):
    return min(row["IC50_proliferating_uM"], row["IC50_platelet_uM"]) / row["IC50_senescent_uM"]


def apparent_si(row):
    return row["IC50_proliferating_uM"] / row["IC50_senescent_uM"]


def solve_selectivity():
    rows = load_dose_rows()
    scores = {row["compound_id"]: true_si(row) for row in rows}
    best_id = max(scores, key=scores.get)
    ratios = {row["compound_id"]: apparent_si(row) / true_si(row) for row in rows}
    toxic_id = max(ratios, key=ratios.get)
    return {
        "scores": round_map(scores, nd=8),
        "best_compound_id": best_id,
        "platelet_toxic_compound_id": toxic_id,
        "pipeline": round_map(
            {
                "best_compound_selectivity_index": scores[best_id],
                "platelet_toxic_compound_si": scores[toxic_id],
                "apparent_vs_true_si_ratio": ratios[toxic_id],
            }
        ),
    }


def all_gold():
    labels, midas = solve_fate_classification()
    return {
        "sen_s1_fate_state_classification": labels,
        "sen_s1_midas_vs_classical_sasp": midas,
        "sen_s2_karin_sr_turnover_saturation_ode": solve_karin_sr(),
        "sen_s2_paracrine_bystander_tipping_point": solve_paracrine(),
        "sen_s3_senolytic_selectivity_ranking": solve_selectivity()["scores"],
        "sen_s3_selectivity_metrics_pipeline": solve_selectivity()["pipeline"],
    }


if __name__ == "__main__":
    print(json.dumps(all_gold(), indent=2))
