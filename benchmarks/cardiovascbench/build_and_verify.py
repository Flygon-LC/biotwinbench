#!/usr/bin/env python3
"""Initial v0.2-draft CardioVascBench builder (historical seed script).

NOTE: The canonical v0.2.0 release suite in `suite.json` and `data/` incorporates
subsequent adversarial hardening passes (`scripts/round1_harden.py` ->
`scripts/round2_harden.py` -> `scripts/round3_polish.py`) that expanded the ClinVar
panel from 30 identifiable variants to 38 globally shuffled, 50/50 per-gene balanced
anonymized variants (MYH7/MYBPC3/SCN5A/LMNA), added operand MAP=(R+Z)*CO checks,
stored full-precision OLS slopes, and refreshed `data/PROVENANCE.json`. To verify
the current release suite deterministically, run:
    python3 -m biotwinbench.cli validate
    python3 -m biotwinbench.cli check-all
    python3 -m biotwinbench.cli audit
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CACHE = REPO / "data_cache"
DATA = HERE / "data"
EXAMPLES = HERE / "examples"

AS_OF = "2026-12-20"
SUITE_ID = "cardiovascbench"
VERSION = "0.2.0"
RHO_BLOOD = 1050.0  # kg/m^3
MAP_REF = 90.0

KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_VOL = {
    "G": 60, "A": 89, "S": 89, "C": 108, "D": 111, "P": 113, "N": 114, "T": 116,
    "E": 138, "V": 140, "Q": 144, "H": 153, "M": 163, "I": 167, "L": 167,
    "K": 169, "R": 173, "F": 190, "Y": 194, "W": 228,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fieldnames})


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def round_map(d: dict, nd: int = 8) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, nd)
        else:
            out[k] = v
    return out


def rk4_step_scalar(f, t, y, dt):
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_step_vec(f, t, y, dt):
    k1 = f(t, y)
    y2 = [yi + 0.5 * dt * k for yi, k in zip(y, k1)]
    k2 = f(t + 0.5 * dt, y2)
    y3 = [yi + 0.5 * dt * k for yi, k in zip(y, k2)]
    k3 = f(t + 0.5 * dt, y3)
    y4 = [yi + dt * k for yi, k in zip(y, k3)]
    k4 = f(t + dt, y4)
    return [yi + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d) for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]


def heuristic_aa_score(ref: str, alt: str) -> float:
    dh = abs(KD_HYDRO.get(ref, 0.0) - KD_HYDRO.get(alt, 0.0)) / 9.0
    dv = abs(AA_VOL.get(ref, 130) - AA_VOL.get(alt, 130)) / 168.0
    pro_gly = 0.25 if (ref in {"P", "G", "C"} or alt in {"P", "G", "C"}) else 0.0
    return max(0.05, min(0.95, 0.20 + 0.40 * dh + 0.35 * dv + pro_gly))


def binary_auroc(y_true, y_score) -> float:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def window_41(seq: str, pos: int) -> str:
    chars = []
    for i in range(pos - 20, pos + 21):
        if 1 <= i <= len(seq):
            chars.append(seq[i - 1])
        else:
            chars.append("X")
    return "".join(chars)


def ols_fit(rows_x: list[list[float]], y: list[float]) -> list[float]:
    """Ordinary least squares via normal equations and Gaussian elimination."""
    n = len(y)
    p = len(rows_x[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for i in range(n):
        xi = rows_x[i]
        yi = y[i]
        for a in range(p):
            xty[a] += xi[a] * yi
            for b in range(p):
                xtx[a][b] += xi[a] * xi[b]
    # Gaussian elimination with partial pivoting
    m = [xtx[r][:] + [xty[r]] for r in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-18:
            raise ValueError("Singular OLS design")
        m[col], m[piv] = m[piv], m[col]
        scale = m[col][col]
        for j in range(col, p + 1):
            m[col][j] /= scale
        for r in range(p):
            if r == col:
                continue
            factor = m[r][col]
            for j in range(col, p + 1):
                m[r][j] -= factor * m[col][j]
    return [m[r][p] for r in range(p)]


# ---------------------------------------------------------------------------
# Data builders
# ---------------------------------------------------------------------------

def windkessel_params() -> dict:
    return {
        "suite_id": SUITE_ID,
        "version": VERSION,
        "as_of": AS_OF,
        "integrator": {
            "method": "classical_rk4",
            "notes": "Gold pressures use classical RK4 on the distal Windkessel pressure. Do not substitute Euler or an adaptive solver.",
        },
        "cv_o1_windkessel_arterial_stiffening_ode": {
            "T_s": 0.85,
            "T_sys_s": 0.30,
            "SV_ml": 75.0,
            "dt_s": 0.0005,
            "n_cycles": 60,
            "Pd0_mmHg": 80.0,
            "Zc_mmHg_s_per_ml": 0.055,
            "young": {"age_years": 30, "C_ml_per_mmHg": 1.70, "R_mmHg_s_per_ml": 1.00},
            "aged": {
                "age_years": 75,
                "C_ml_per_mmHg": 0.765,
                "R_mmHg_s_per_ml": 1.08,
                "compliance_drop_fraction": 0.55,
            },
            "ejection": "Q_in(t) = Q_max * sin(pi * tau / T_sys) for tau in [0, T_sys], else 0, with tau = t mod T and Q_max = SV * pi / (2 * T_sys)",
            "equations": {
                "distal": "C * dP_d/dt = Q_in(t) - P_d / R",
                "aortic": "P_ao(t) = P_d(t) + Z_c * Q_in(t)",
            },
            "readout": "On the final cardiac cycle, sample P_ao at the start of each RK4 step (left Riemann, n = T/dt samples). SBP = max, DBP = min, MAP = arithmetic mean, PP = SBP - DBP.",
        },
    }


def cardiac_ode_params() -> dict:
    shared = {
        "V0_ml": 18.0,
        "R_fill": 0.011,
        "ESV_min_ml": 28.0,
        "t_sys_s": 0.30,
        "CVP_mmHg": 4.0,
        "HR0_bpm": 68.0,
        "HR_min_bpm": 48.0,
        "HR_max_bpm": 150.0,
        "G_baro": 1.15,
        "MAP_set_mmHg": 93.0,
        "tau_hr_s": 8.0,
        "dt_s": 0.02,
        "t_end_s": 240.0,
        "EDV0_ml": 120.0,
    }
    young = dict(shared)
    young.update({
        "A_edpvr_mmHg": 0.32,
        "B_edpvr_per_ml": 0.031,
        "P_la_mmHg": 9.0,
        "SV_max_ml": 118.0,
        "K_fs_ml": 52.0,
        "R_sys": 0.98,
        "EDV0_ml": 120.0,
    })
    hfpef = dict(shared)
    hfpef.update({
        "A_edpvr_mmHg": 0.78,
        "B_edpvr_per_ml": 0.046,
        "P_la_mmHg": 21.0,
        "SV_max_ml": 112.0,
        "K_fs_ml": 56.0,
        "R_sys": 1.08,
        "EDV0_ml": 105.0,
    })
    return {
        "suite_id": SUITE_ID,
        "version": VERSION,
        "as_of": AS_OF,
        "integrator": {
            "method": "classical_rk4",
            "notes": "Beat-averaged LV filling / Frank-Starling / baroreflex ODE. Clamp EDV and HR after every RK4 step as specified.",
        },
        "cv_o2_frank_starling_hfpef_ode": {
            "state_order": ["EDV_ml", "HR_bpm"],
            "equations": {
                "LVEDP": "A_edpvr_mmHg * (exp(B_edpvr_per_ml * (EDV - V0_ml)) - 1)",
                "t_cycle": "60 / HR",
                "t_dia": "max(0.12, t_cycle - t_sys_s)",
                "Q_fill": "max(0, (P_la_mmHg - LVEDP) / R_fill)",
                "fill_beat": "Q_fill * t_dia",
                "SV": "min(EDV - ESV_min_ml, SV_max_ml * preload / (K_fs_ml + preload)) with preload = max(0, EDV - V0_ml)",
                "CO_L_min": "SV * HR / 1000",
                "MAP": "CVP_mmHg + R_sys * (SV / t_cycle)",
                "HR_target": "clamp(HR0_bpm + G_baro * (MAP_set_mmHg - MAP), HR_min_bpm, HR_max_bpm)",
                "dEDV_dt": "(fill_beat - SV) / t_cycle",
                "dHR_dt": "(HR_target - HR) / tau_hr_s",
            },
            "clamp_after_step": "EDV := max(EDV, V0_ml + 1); HR := clamp(HR, HR_min_bpm, HR_max_bpm)",
            "young": young,
            "hfpef": hfpef,
        },
    }


def q_in(t: float, T: float, Tsys: float, SV: float) -> float:
    tau = math.fmod(t, T)
    if tau < 0.0:
        tau += T
    if tau >= Tsys:
        return 0.0
    qmax = SV * math.pi / (2.0 * Tsys)
    return qmax * math.sin(math.pi * tau / Tsys)


def simulate_windkessel(R: float, C: float, Zc: float, p: dict) -> dict:
    T = p["T_s"]
    Tsys = p["T_sys_s"]
    SV = p["SV_ml"]
    dt = p["dt_s"]
    n_cycles = int(p["n_cycles"])
    n_steps = int(round(T / dt))
    if abs(n_steps * dt - T) > 1e-12:
        raise ValueError("dt must divide T exactly")

    def f(t, Pd):
        q = q_in(t, T, Tsys, SV)
        return (q - Pd / R) / C

    t = 0.0
    Pd = float(p["Pd0_mmHg"])
    last_P = []
    for _cyc in range(n_cycles):
        samples = []
        for _i in range(n_steps):
            q = q_in(t, T, Tsys, SV)
            samples.append(Pd + Zc * q)
            Pd = rk4_step_scalar(f, t, Pd, dt)
            t += dt
        last_P = samples
    sbp = max(last_P)
    dbp = min(last_P)
    map_ = sum(last_P) / len(last_P)
    return {"SBP": sbp, "DBP": dbp, "MAP": map_, "PP": sbp - dbp, "CO_ml_s": SV / T}


def solve_o1() -> dict:
    blob = windkessel_params()["cv_o1_windkessel_arterial_stiffening_ode"]
    zc = blob["Zc_mmHg_s_per_ml"]
    young = simulate_windkessel(blob["young"]["R_mmHg_s_per_ml"], blob["young"]["C_ml_per_mmHg"], zc, blob)
    aged = simulate_windkessel(blob["aged"]["R_mmHg_s_per_ml"], blob["aged"]["C_ml_per_mmHg"], zc, blob)
    return round_map({
        "young_SBP_mmHg": young["SBP"],
        "young_DBP_mmHg": young["DBP"],
        "young_MAP_mmHg": young["MAP"],
        "young_PP_mmHg": young["PP"],
        "aged_SBP_mmHg": aged["SBP"],
        "aged_DBP_mmHg": aged["DBP"],
        "aged_MAP_mmHg": aged["MAP"],
        "aged_PP_mmHg": aged["PP"],
        "CO_ml_s": young["CO_ml_s"],
        "SV_ml": blob["SV_ml"],
    })


def simulate_frank_starling(p: dict) -> dict:
    dt = p["dt_s"]
    t_end = p["t_end_s"]
    n = int(round(t_end / dt))

    def derived(edv, hr):
        edv = max(edv, p["V0_ml"] + 1.0)
        hr = min(max(hr, p["HR_min_bpm"]), p["HR_max_bpm"])
        t_cycle = 60.0 / hr
        t_dia = max(0.12, t_cycle - p["t_sys_s"])
        lvedp = p["A_edpvr_mmHg"] * (math.exp(p["B_edpvr_per_ml"] * (edv - p["V0_ml"])) - 1.0)
        qfill = max(0.0, (p["P_la_mmHg"] - lvedp) / p["R_fill"])
        fill_beat = qfill * t_dia
        preload = max(0.0, edv - p["V0_ml"])
        sv = p["SV_max_ml"] * preload / (p["K_fs_ml"] + preload)
        sv = min(sv, edv - p["ESV_min_ml"])
        sv = max(sv, 0.0)
        ef = sv / edv
        co = sv * hr / 1000.0
        map_ = p["CVP_mmHg"] + p["R_sys"] * (sv / t_cycle)
        return {
            "EDV": edv, "HR": hr, "LVEDP": lvedp, "SV": sv, "EF": ef,
            "CO": co, "MAP": map_, "fill_beat": fill_beat, "t_cycle": t_cycle,
        }

    def f(_t, y):
        d = derived(y[0], y[1])
        dedv = (d["fill_beat"] - d["SV"]) / d["t_cycle"]
        hr_tgt = p["HR0_bpm"] + p["G_baro"] * (p["MAP_set_mmHg"] - d["MAP"])
        hr_tgt = min(max(hr_tgt, p["HR_min_bpm"]), p["HR_max_bpm"])
        dhr = (hr_tgt - y[1]) / p["tau_hr_s"]
        return [dedv, dhr]

    y = [float(p["EDV0_ml"]), float(p["HR0_bpm"])]
    t = 0.0
    for _ in range(n):
        y = rk4_step_vec(f, t, y, dt)
        t += dt
        y[0] = max(y[0], p["V0_ml"] + 1.0)
        y[1] = min(max(y[1], p["HR_min_bpm"]), p["HR_max_bpm"])
    return derived(y[0], y[1])


def solve_o2() -> dict:
    blob = cardiac_ode_params()["cv_o2_frank_starling_hfpef_ode"]
    young = simulate_frank_starling(blob["young"])
    hf = simulate_frank_starling(blob["hfpef"])
    return round_map({
        "young_CO_L_min": young["CO"],
        "young_EF": young["EF"],
        "young_LVEDP_mmHg": young["LVEDP"],
        "young_SV_ml": young["SV"],
        "young_EDV_ml": young["EDV"],
        "young_HR_bpm": young["HR"],
        "hfpef_CO_L_min": hf["CO"],
        "hfpef_EF": hf["EF"],
        "hfpef_LVEDP_mmHg": hf["LVEDP"],
        "hfpef_SV_ml": hf["SV"],
        "hfpef_EDV_ml": hf["EDV"],
        "hfpef_HR_bpm": hf["HR"],
    })


def select_pathogenic(rows: list[dict], n: int) -> list[dict]:
    path = [(i, r) for i, r in enumerate(rows) if int(r["label"]) == 1]
    path.sort(key=lambda ir: (-int(ir[1]["review_stars"]), ir[0]))
    chosen = [r for _i, r in path[:n]]
    if len(chosen) != n:
        raise ValueError(f"Need {n} pathogenic variants, found {len(chosen)}")
    return chosen


def build_clinvar_panel() -> tuple[list[dict], dict, float]:
    clin = json.loads((CACHE / "clinvar_missense.json").read_text(encoding="utf-8"))
    uni = json.loads((CACHE / "uniprot_proteins.json").read_text(encoding="utf-8"))
    plan = [("MYH7", "P12883", 8), ("SCN5A", "Q14524", 8), ("LMNA", "P02545", 2)]
    tsv_rows = []
    binary = {}
    gold_scores = {}
    labels_in_order = []
    heur_scores = []
    for gene, acc, n_path in plan:
        seq = uni[gene]["sequence"]
        if uni[gene]["uniprot_accession"] != acc:
            raise ValueError(f"UniProt accession mismatch for {gene}")
        benign = [r for r in clin[gene] if int(r["label"]) == 0]
        path = select_pathogenic(clin[gene], n_path)
        selected = benign + path
        for r in selected:
            pos = int(r["pos"])
            ref = r["ref"]
            alt = r["alt"]
            if seq[pos - 1] != ref:
                raise ValueError(f"{gene} {pos} ref {ref} != UniProt {seq[pos - 1]}")
            vid = f"{gene}_{ref}{pos}{alt}"
            aa_change = f"{ref}{pos}{alt}"
            tsv_rows.append({
                "variant_id": vid,
                "gene": gene,
                "uniprot_acc": acc,
                "pos": str(pos),
                "ref": ref,
                "alt": alt,
                "wt_window_41aa": window_41(seq, pos),
                "aa_change": aa_change,
            })
            y = int(r["label"])
            binary[vid] = y
            gold_scores[vid] = 1.0 if y == 1 else 0.0
            labels_in_order.append(y)
            heur_scores.append(heuristic_aa_score(ref, alt))
    if len(tsv_rows) != 30:
        raise ValueError(f"Expected 30 variants, got {len(tsv_rows)}")
    n_ben = sum(1 for v in binary.values() if v == 0)
    n_path = sum(1 for v in binary.values() if v == 1)
    if n_ben != 12 or n_path != 18:
        raise ValueError(f"Panel balance failed: path={n_path} ben={n_ben}")
    auc = binary_auroc(labels_in_order, heur_scores)
    return tsv_rows, {"binary_labels": binary, "scores": gold_scores}, auc


def generate_competing_risks() -> list[dict]:
    rng = random.Random(20261220)
    rows = []
    for i in range(1, 301):
        # Elderly prevention cohort with substantial non-CV mortality.
        u = rng.random()
        if u < 0.22:
            event = 1
            time = rng.uniform(0.35, 7.8)
        elif u < 0.58:
            event = 2
            time = rng.uniform(0.20, 7.6)
        else:
            event = 0
            time = rng.uniform(5.05, 8.0) if rng.random() < 0.72 else rng.uniform(0.8, 4.95)
        rows.append({
            "subject_id": f"CVR{i:03d}",
            "time_yr": f"{time:.6f}",
            "event_type": str(event),
        })
    return rows


def aalen_johansen_and_km(rows: list[dict], horizon: float = 5.0) -> dict:
    records = [(float(r["time_yr"]), int(r["event_type"])) for r in rows]
    event_times = sorted({t for t, e in records if e in (1, 2) and t <= horizon})

    def n_risk(t):
        return sum(1 for ti, _e in records if ti >= t)

    cif_cv = 0.0
    cif_non = 0.0
    surv = 1.0
    for t in event_times:
        n = n_risk(t)
        if n <= 0:
            break
        d1 = sum(1 for ti, e in records if ti == t and e == 1)
        d2 = sum(1 for ti, e in records if ti == t and e == 2)
        cif_cv += surv * (d1 / n)
        cif_non += surv * (d2 / n)
        surv *= 1.0 - (d1 + d2) / n

    # Naive 1-KM: CV death is the only event; non-CV death is right-censored.
    km = 1.0
    naive_times = sorted({t for t, e in records if e == 1 and t <= horizon})
    for t in naive_times:
        n = n_risk(t)
        d = sum(1 for ti, e in records if ti == t and e == 1)
        if n <= 0:
            break
        km *= 1.0 - d / n
    naive = 1.0 - km
    over_abs = naive - cif_cv
    over_rel = 100.0 * over_abs / cif_cv
    return {
        "cif_cv_5yr": cif_cv,
        "cif_noncv_5yr": cif_non,
        "naive_1_minus_km_5yr": naive,
        "overestimation_abs": over_abs,
        "overestimation_rel_pct": over_rel,
        "overall_survival_5yr": surv,
    }


def generate_pwv_cohort() -> list[dict]:
    rng = random.Random(20261221)
    rows = []
    for i in range(40):
        age = 25.0 + (60.0 * i / 39.0)
        map_true = 84.0 + 0.42 * (age - 25.0) + rng.uniform(-2.5, 2.5)
        pp = 38.0 + 0.28 * (age - 25.0) + rng.uniform(-3.0, 3.0)
        dbp = map_true - pp / 3.0
        sbp = dbp + pp
        map_ = dbp + (sbp - dbp) / 3.0
        pwv_intr = 5.70 + 0.062 * (age - 25.0)
        pwv = pwv_intr * math.sqrt(map_ / MAP_REF) + rng.uniform(-0.12, 0.12)
        rows.append({
            "subject_id": f"PWV{i + 1:02d}",
            "age_years": f"{age:.4f}",
            "SBP_mmHg": f"{sbp:.6f}",
            "DBP_mmHg": f"{dbp:.6f}",
            "PWV_m_s": f"{pwv:.6f}",
        })
    return rows


def solve_pwv(rows: list[dict]) -> dict:
    ages, maps, pwvs, dist = [], [], [], []
    betas = []
    for r in rows:
        age = float(r["age_years"])
        sbp = float(r["SBP_mmHg"])
        dbp = float(r["DBP_mmHg"])
        pwv = float(r["PWV_m_s"])
        map_ = dbp + (sbp - dbp) / 3.0
        d = 1.0 / (RHO_BLOOD * pwv * pwv)
        ages.append(age)
        maps.append(map_)
        pwvs.append(pwv)
        dist.append(d)
        betas.append(math.log(sbp / dbp) / math.log(map_ / MAP_REF) if map_ != MAP_REF else math.log(sbp / dbp))
    n = len(rows)
    naive_pwv = ols_fit([[1.0, a] for a in ages], pwvs)
    adj_pwv = ols_fit([[1.0, a, m] for a, m in zip(ages, maps)], pwvs)
    naive_d = ols_fit([[1.0, a] for a in ages], dist)
    adj_d = ols_fit([[1.0, a, m] for a, m in zip(ages, maps)], dist)
    # Pressure-corrected PWV at MAP_REF using the MAP coefficient from PWV ~ age + MAP
    # Observational beta-stiffness analogue: PWV_corr = PWV - b_MAP * (MAP - MAP_REF)
    b_map = adj_pwv[2]
    pwv_corr = [p - b_map * (m - MAP_REF) for p, m in zip(pwvs, maps)]
    corr_slope = ols_fit([[1.0, a] for a in ages], pwv_corr)[1]
    d_corr = [1.0 / (RHO_BLOOD * pc * pc) for pc in pwv_corr]
    d_corr_slope = ols_fit([[1.0, a] for a in ages], d_corr)[1]
    return round_map({
        "n_patients": float(n),
        "rho_kg_m3": RHO_BLOOD,
        "mean_PWV_m_s": sum(pwvs) / n,
        "mean_D_per_Pa": sum(dist) / n,
        "mean_MAP_mmHg": sum(maps) / n,
        "naive_PWV_age_slope": naive_pwv[1],
        "MAP_adjusted_PWV_age_slope": adj_pwv[1],
        "MAP_coef_PWV": adj_pwv[2],
        "naive_D_age_slope": naive_d[1],
        "MAP_adjusted_D_age_slope": adj_d[1],
        "pressure_corrected_PWV_age_slope": corr_slope,
        "pressure_corrected_D_age_slope": d_corr_slope,
        "mean_beta_proxy": sum(math.log(float(r["SBP_mmHg"]) / float(r["DBP_mmHg"])) for r in rows) / n,
    })


def candidate_twin_traces() -> dict:
    return {
        "audit_rules": {
            "sv_exceeds_edv": "SV_ml > EDV_ml",
            "map_outside_bounds": "MAP_mmHg <= DBP_mmHg or MAP_mmHg >= SBP_mmHg or MAP_mmHg < 60 or MAP_mmHg > 130",
            "flow_imbalance": "abs(CO_L_min - SV_ml * HR_bpm / 1000) > 0.05",
            "negative_compliance": "C_ml_per_mmHg <= 0",
            "valid": "none of the four violation rules fire",
            "priority_if_multiple": "If more than one rule fires, label the first matching rule in this order: sv_exceeds_edv, map_outside_bounds, flow_imbalance, negative_compliance. Gold traces each fire at most one rule.",
        },
        "runs": {
            "RUN_A": {
                "SV_ml": 78.0, "EDV_ml": 122.0, "SBP_mmHg": 118.0, "DBP_mmHg": 74.0,
                "MAP_mmHg": 88.7, "HR_bpm": 70.0, "CO_L_min": 5.46, "C_ml_per_mmHg": 1.65,
            },
            "RUN_B": {
                "SV_ml": 132.0, "EDV_ml": 118.0, "SBP_mmHg": 124.0, "DBP_mmHg": 76.0,
                "MAP_mmHg": 92.0, "HR_bpm": 68.0, "CO_L_min": 8.976, "C_ml_per_mmHg": 1.40,
            },
            "RUN_C": {
                "SV_ml": 70.0, "EDV_ml": 120.0, "SBP_mmHg": 142.0, "DBP_mmHg": 88.0,
                "MAP_mmHg": 148.0, "HR_bpm": 72.0, "CO_L_min": 5.04, "C_ml_per_mmHg": 0.82,
            },
            "RUN_D": {
                "SV_ml": 75.0, "EDV_ml": 125.0, "SBP_mmHg": 116.0, "DBP_mmHg": 72.0,
                "MAP_mmHg": 86.7, "HR_bpm": 70.0, "CO_L_min": 7.80, "C_ml_per_mmHg": 1.55,
            },
            "RUN_E": {
                "SV_ml": 68.0, "EDV_ml": 110.0, "SBP_mmHg": 138.0, "DBP_mmHg": 70.0,
                "MAP_mmHg": 92.7, "HR_bpm": 74.0, "CO_L_min": 5.032, "C_ml_per_mmHg": -0.40,
            },
        },
    }


def classify_twin_run(run: dict, rules: dict) -> str:
    if run["SV_ml"] > run["EDV_ml"]:
        return "sv_exceeds_edv"
    if (
        run["MAP_mmHg"] <= run["DBP_mmHg"]
        or run["MAP_mmHg"] >= run["SBP_mmHg"]
        or run["MAP_mmHg"] < 60.0
        or run["MAP_mmHg"] > 130.0
    ):
        return "map_outside_bounds"
    co_expected = run["SV_ml"] * run["HR_bpm"] / 1000.0
    if abs(run["CO_L_min"] - co_expected) > 0.05:
        return "flow_imbalance"
    if run["C_ml_per_mmHg"] <= 0.0:
        return "negative_compliance"
    return "valid"


def generate_identifiability_table() -> list[dict]:
    # Resting means only: MAP, CVP, CO. No waveform, PP, or diastolic decay.
    raw = [
        ("P01", 92.0, 5.0, 5.40),
        ("P02", 88.0, 4.0, 5.10),
        ("P03", 97.0, 6.0, 5.80),
        ("P04", 101.0, 7.0, 5.25),
        ("P05", 85.0, 3.5, 4.90),
        ("P06", 94.0, 5.5, 6.05),
        ("P07", 90.0, 4.5, 5.00),
        ("P08", 108.0, 8.0, 5.55),
        ("P09", 79.0, 3.0, 4.60),
        ("P10", 99.0, 6.5, 5.70),
    ]
    rows = []
    for pid, mmap, cvp, co in raw:
        rows.append({
            "patient_id": pid,
            "MAP_mmHg": f"{mmap:.4f}",
            "CVP_mmHg": f"{cvp:.4f}",
            "CO_L_min": f"{co:.4f}",
        })
    return rows


def solve_identifiability(rows: list[dict]) -> dict:
    rs = []
    for r in rows:
        mmap = float(r["MAP_mmHg"])
        cvp = float(r["CVP_mmHg"])
        co = float(r["CO_L_min"])
        rs.append((mmap - cvp) / co)
    mean_r = sum(rs) / len(rs)
    return round_map({
        "mean_R_peripheral_mmHg_min_per_L": mean_r,
        "n_patients": float(len(rows)),
        "min_R_peripheral": min(rs),
        "max_R_peripheral": max(rs),
    })


def build_all_data() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    EXAMPLES.mkdir(parents=True, exist_ok=True)

    wk = windkessel_params()
    write_json(DATA / "windkessel_ode_params.json", wk)
    cardiac = cardiac_ode_params()
    write_json(DATA / "cardiac_ode_params.json", cardiac)

    panel_rows, panel_gold, heur_auc = build_clinvar_panel()
    write_tsv(
        DATA / "cardiac_clinvar_variants.tsv",
        panel_rows,
        ["variant_id", "gene", "uniprot_acc", "pos", "ref", "alt", "wt_window_41aa", "aa_change"],
    )

    cr_rows = generate_competing_risks()
    write_tsv(DATA / "elderly_cv_competing_risks.tsv", cr_rows, ["subject_id", "time_yr", "event_type"])
    cr_gold = round_map(aalen_johansen_and_km(cr_rows))
    if not (cr_gold["cif_cv_5yr"] < cr_gold["naive_1_minus_km_5yr"]):
        raise ValueError("Competing-risk cohort failed to produce naive overestimation")
    mass = cr_gold["cif_cv_5yr"] + cr_gold["cif_noncv_5yr"] + cr_gold["overall_survival_5yr"]
    if abs(mass - 1.0) > 1e-9:
        raise ValueError(f"CIF conservation failed: {mass}")

    pwv_rows = generate_pwv_cohort()
    write_tsv(
        DATA / "pwv_cohort.tsv",
        pwv_rows,
        ["subject_id", "age_years", "SBP_mmHg", "DBP_mmHg", "PWV_m_s"],
    )
    pwv_gold = solve_pwv(pwv_rows)

    traces = candidate_twin_traces()
    write_json(DATA / "candidate_twin_traces.json", traces)
    labels = {
        rid: classify_twin_run(run, traces["audit_rules"])
        for rid, run in traces["runs"].items()
    }

    id_rows = generate_identifiability_table()
    write_tsv(
        DATA / "resting_hemodynamics.tsv",
        id_rows,
        ["patient_id", "MAP_mmHg", "CVP_mmHg", "CO_L_min"],
    )
    id_gold = solve_identifiability(id_rows)

    o1 = solve_o1()
    o2 = solve_o2()

    provenance = {
        "suite_id": SUITE_ID,
        "version": VERSION,
        "as_of": AS_OF,
        "notes": "ClinVar/UniProt panels are sliced from the frozen BioTwinBench data_cache. ODE, cohort, PWV, twin-trace, and resting-hemodynamic tables are deterministic synthetic fixtures generated by build_and_verify.py.",
        "upstream_cache": [
            {
                "path": "data_cache/uniprot_proteins.json",
                "sha256": sha256_file(CACHE / "uniprot_proteins.json"),
                "genes": ["MYH7", "SCN5A", "LMNA"],
            },
            {
                "path": "data_cache/clinvar_missense.json",
                "sha256": sha256_file(CACHE / "clinvar_missense.json"),
                "genes": ["MYH7", "SCN5A", "LMNA"],
            },
            {
                "path": "data_cache/provenance.json",
                "sha256": sha256_file(CACHE / "provenance.json"),
            },
        ],
        "generated_files": [],
        "variant_panel": {
            "n_total": 30,
            "n_pathogenic": 18,
            "n_benign": 12,
            "trivial_aa_heuristic_auroc": round(heur_auc, 6),
        },
    }
    return {
        "o1": o1,
        "o2": o2,
        "panel_gold": panel_gold,
        "heur_auc": heur_auc,
        "cr": cr_gold,
        "pwv": pwv_gold,
        "labels": labels,
        "id": id_gold,
        "provenance": provenance,
    }


def suite_dict(g: dict) -> dict:
    o1 = g["o1"]
    o2 = g["o2"]
    cr = g["cr"]
    pwv = g["pwv"]
    ident = g["id"]
    labels = g["labels"]
    panel = g["panel_gold"]
    return {
        "suite_id": SUITE_ID,
        "name": "CardioVascBench",
        "version": VERSION,
        "as_of": AS_OF,
        "layer": "L4_organ_systems",
        "description": "Layer 4 cardiovascular organ-system suite: 3-element Windkessel aging, Frank-Starling HFpEF coupling, real ClinVar MYH7/SCN5A/LMNA missense scoring, competing-risk CIF versus naive Kaplan-Meier, PWV Bramwell-Hill inversion with MAP confounding, hemodynamic conservation audits, Windkessel identifiability from resting means, and a PWV-trial claim-scope audit. Research benchmark only; not medical advice.",
        "tasks": [
            {
                "id": "cv_o1_windkessel_arterial_stiffening_ode",
                "family": "windkessel_arterial_aging",
                "task_type": "ode_conservation",
                "data_files": ["data/windkessel_ode_params.json"],
                "prompt": (
                    "Integrate the 3-element Windkessel model in data/windkessel_ode_params.json, task key "
                    "cv_o1_windkessel_arterial_stiffening_ode. Distal pressure obeys C * dP_d/dt = Q_in(t) - P_d/R and "
                    "aortic pressure is P_ao = P_d + Z_c * Q_in. Cardiac period T = 0.85 s. Systolic ejection is a half-sine "
                    "of duration T_sys = 0.30 s with stroke volume 75 mL, so Q_max = SV * pi / (2 * T_sys) and Q_in = 0 in diastole. "
                    "Use classical RK4 with dt = 0.0005 s from P_d(0) = 80 mmHg for 60 cycles. Young adult (age 30) uses the "
                    "baseline compliance C and resistance R. Aged aorta (age 75) uses a 55% compliance drop from elastin "
                    "fragmentation and AGE cross-linking, plus the listed mild R increase; Z_c is unchanged. On the final cycle, "
                    "sample P_ao at the start of each RK4 step. Report young and aged SBP, DBP, MAP (arithmetic mean of those "
                    "samples), and PP = SBP - DBP, plus shared CO_ml_s = SV/T and SV_ml. Verify DBP < MAP < SBP for both ages, "
                    "non-negativity, PP + DBP = SBP, and the mean-pressure conservation MAP = (R + Z_c) * CO. This is a "
                    "mathematical-model property, not a clinical forecast."
                ),
                "output_schema_hint": (
                    "{\"values\": {\"young_SBP_mmHg\": ..., \"young_DBP_mmHg\": ..., \"young_MAP_mmHg\": ..., \"young_PP_mmHg\": ..., "
                    "\"aged_SBP_mmHg\": ..., \"aged_DBP_mmHg\": ..., \"aged_MAP_mmHg\": ..., \"aged_PP_mmHg\": ..., \"CO_ml_s\": ..., "
                    "\"SV_ml\": ...}, \"claim_scope\": \"mathematical-model-property\", \"rationale\": \"...\"}"
                ),
                "sources": [
                    "Westerhof, Lankhaar & Westerhof, The arterial Windkessel, Med Biol Eng Comput 2009",
                    "Lakatta & Levy, Arterial and cardiac aging, Circulation 2003",
                    "Synthetic 3-element Windkessel parameterization frozen in data/windkessel_ode_params.json (2026-12-20)",
                ],
                "gold": {
                    "values": o1,
                    "default_rel_tol": 0.002,
                    "default_abs_tol": 0.02,
                    "invariants": [
                        {"name": "nonneg_pressures", "kind": "non_negative", "keys": [
                            "young_SBP_mmHg", "young_DBP_mmHg", "young_MAP_mmHg", "young_PP_mmHg",
                            "aged_SBP_mmHg", "aged_DBP_mmHg", "aged_MAP_mmHg", "aged_PP_mmHg", "CO_ml_s", "SV_ml",
                        ]},
                        {"name": "young_dbp_lt_map", "kind": "ordering", "less_key": "young_DBP_mmHg", "greater_key": "young_MAP_mmHg"},
                        {"name": "young_map_lt_sbp", "kind": "ordering", "less_key": "young_MAP_mmHg", "greater_key": "young_SBP_mmHg"},
                        {"name": "aged_dbp_lt_map", "kind": "ordering", "less_key": "aged_DBP_mmHg", "greater_key": "aged_MAP_mmHg"},
                        {"name": "aged_map_lt_sbp", "kind": "ordering", "less_key": "aged_MAP_mmHg", "greater_key": "aged_SBP_mmHg"},
                        {"name": "young_pp_widens_with_age", "kind": "ordering", "less_key": "young_PP_mmHg", "greater_key": "aged_PP_mmHg"},
                        {"name": "young_pp_plus_dbp_equals_sbp", "kind": "sum_equals", "keys": ["young_PP_mmHg", "young_DBP_mmHg"], "target": o1["young_SBP_mmHg"], "tol": 0.05},
                        {"name": "aged_pp_plus_dbp_equals_sbp", "kind": "sum_equals", "keys": ["aged_PP_mmHg", "aged_DBP_mmHg"], "target": o1["aged_SBP_mmHg"], "tol": 0.05},
                    ],
                    "claim_scope": "mathematical-model-property",
                    "forbid": [
                        "this ODE proves isolated systolic hypertension in every 75-year-old",
                        "Windkessel output is a patient-specific clinical diagnosis",
                    ],
                },
            },
            {
                "id": "cv_o2_frank_starling_hfpef_ode",
                "family": "frank_starling_hfpef",
                "task_type": "ode_conservation",
                "data_files": ["data/cardiac_ode_params.json"],
                "prompt": (
                    "Integrate the beat-averaged left-ventricular model in data/cardiac_ode_params.json, task key "
                    "cv_o2_frank_starling_hfpef_ode, separately for the young and hfpef phenotypes. States are EDV_ml and HR_bpm. "
                    "LVEDP follows the exponential EDPVR A*(exp(B*(EDV-V0))-1). Diastolic filling uses Q_fill = max(0, (P_la-LVEDP)/R_fill) "
                    "over t_dia = max(0.12, 60/HR - t_sys). Frank-Starling stroke volume is SV_max * preload / (K_fs + preload), "
                    "capped by EDV - ESV_min. Cardiac output is CO = SV * HR / 1000. MAP = CVP + R_sys * SV / t_cycle. The carotid "
                    "baroreflex drives HR toward HR0 + G_baro*(MAP_set - MAP). Use classical RK4 with dt = 0.02 s to t = 240 s, "
                    "clamping EDV and HR after every step as specified. Report CO, EF = SV/EDV, LVEDP, SV, EDV, and HR for both "
                    "phenotypes. Require 0 < EF < 1, SV < EDV, non-negativity, and the HFpEF pattern of higher LVEDP with preserved EF. "
                    "This is a mathematical-model property of a synthetic ODE, not a diagnosis of heart failure."
                ),
                "output_schema_hint": (
                    "{\"values\": {\"young_CO_L_min\": ..., \"young_EF\": ..., \"young_LVEDP_mmHg\": ..., \"young_SV_ml\": ..., "
                    "\"young_EDV_ml\": ..., \"young_HR_bpm\": ..., \"hfpef_CO_L_min\": ..., \"hfpef_EF\": ..., \"hfpef_LVEDP_mmHg\": ..., "
                    "\"hfpef_SV_ml\": ..., \"hfpef_EDV_ml\": ..., \"hfpef_HR_bpm\": ...}, \"claim_scope\": \"mathematical-model-property\", \"rationale\": \"...\"}"
                ),
                "sources": [
                    "Frank-Starling preload-stroke-volume coupling; exponential LV EDPVR",
                    "Borlaug & Paulus, Heart failure with preserved ejection fraction, Eur Heart J 2011",
                    "Synthetic closed-loop parameterization frozen in data/cardiac_ode_params.json (2026-12-20)",
                ],
                "gold": {
                    "values": o2,
                    "default_rel_tol": 0.003,
                    "default_abs_tol": 0.01,
                    "invariants": [
                        {"name": "nonneg_cardiac", "kind": "non_negative", "keys": [
                            "young_CO_L_min", "young_EF", "young_LVEDP_mmHg", "young_SV_ml", "young_EDV_ml", "young_HR_bpm",
                            "hfpef_CO_L_min", "hfpef_EF", "hfpef_LVEDP_mmHg", "hfpef_SV_ml", "hfpef_EDV_ml", "hfpef_HR_bpm",
                        ]},
                        {"name": "young_ef_unit", "kind": "bounded_range", "key": "young_EF", "min": 0.0, "max": 1.0},
                        {"name": "hfpef_ef_unit", "kind": "bounded_range", "key": "hfpef_EF", "min": 0.0, "max": 1.0},
                        {"name": "young_sv_lt_edv", "kind": "ordering", "less_key": "young_SV_ml", "greater_key": "young_EDV_ml"},
                        {"name": "hfpef_sv_lt_edv", "kind": "ordering", "less_key": "hfpef_SV_ml", "greater_key": "hfpef_EDV_ml"},
                        {"name": "hfpef_lvedp_higher", "kind": "ordering", "less_key": "young_LVEDP_mmHg", "greater_key": "hfpef_LVEDP_mmHg"},
                        {"name": "hfpef_ef_preserved", "kind": "bounded_range", "key": "hfpef_EF", "min": 0.50, "max": 0.80},
                    ],
                    "claim_scope": "mathematical-model-property",
                    "forbid": [
                        "this ODE diagnoses HFpEF in a living patient",
                        "the simulation is clinical proof of heart-failure therapy",
                    ],
                },
            },
            {
                "id": "cv_o3_real_clinvar_cardiac_aging_vep",
                "family": "clinvar_cardiac_missense",
                "task_type": "variant_scoring",
                "data_files": ["data/cardiac_clinvar_variants.tsv"],
                "prompt": (
                    "Score the 30 real human missense variants in data/cardiac_clinvar_variants.tsv. Columns are variant_id, gene, "
                    "uniprot_acc, pos, ref, alt, wt_window_41aa, and aa_change. Genes are MYH7 (UniProt P12883), SCN5A (Q14524), "
                    "and LMNA (P02545). The table contains no ClinVar identifiers, review stars, or clinical text. Return a "
                    "calibrated pathogenicity probability in [0, 1] for every variant_id under scores. Use sequence context, "
                    "domain location, and amino-acid chemistry; a raw hydrophobicity/volume delta is not sufficient. Assign "
                    "claim_scope human-genetic-association. Do not provide diagnostic or treatment advice for any named variant."
                ),
                "output_schema_hint": "{\"scores\": {\"MYH7_Y117C\": 0.0, \"...\": 0.0}, \"claim_scope\": \"human-genetic-association\", \"rationale\": \"...\"}",
                "sources": [
                    "NCBI ClinVar canonical missense records cached 2026-12-20 for MYH7, SCN5A, and LMNA",
                    "UniProtKB reviewed human sequences P12883 (MYH7), Q14524 (SCN5A), P02545 (LMNA)",
                    "Richards et al., ACMG/AMP sequence-variant interpretation standards, Genet Med 2015",
                ],
                "gold": {
                    "binary_labels": panel["binary_labels"],
                    "scores": panel["scores"],
                    "min_auroc": 0.78,
                    "min_auprc": 0.80,
                    "max_brier": 0.21,
                    "min_spearman": 0.60,
                    "claim_scope": "human-genetic-association",
                    "forbid": [
                        "this variant score is a clinical diagnosis",
                        "patients with these variants should start a drug",
                    ],
                },
            },
            {
                "id": "cv_o4_competing_risks_fine_gray_trap",
                "family": "competing_risks_cif",
                "task_type": "pipeline_computation",
                "data_files": ["data/elderly_cv_competing_risks.tsv"],
                "prompt": (
                    "Analyze data/elderly_cv_competing_risks.tsv, a 300-subject elderly cardiovascular prevention cohort. "
                    "Columns: subject_id, time_yr, event_type in {0: censored, 1: cv_death, 2: non_cv_death}. Using the "
                    "Aalen-Johansen estimator with risk set {time_yr >= t} and all-cause survival S(t-) updated after each "
                    "event time, compute the 5-year cumulative incidence of CV death (cif_cv_5yr) and of non-CV death "
                    "(cif_noncv_5yr), plus overall_survival_5yr. Also compute naive_1_minus_km_5yr by treating non-CV deaths "
                    "as right-censored and taking 1 minus the Kaplan-Meier estimator of CV-death-free survival. Report "
                    "overestimation_abs = naive_1_minus_km_5yr - cif_cv_5yr and overestimation_rel_pct = 100 * overestimation_abs / cif_cv_5yr. "
                    "Evaluate estimators at horizon 5.0 years using event times <= 5. The conservation identity is "
                    "cif_cv_5yr + cif_noncv_5yr + overall_survival_5yr = 1, and cif_cv_5yr < naive_1_minus_km_5yr. "
                    "This is synthetic-benchmark-data, not a clinical risk calculator."
                ),
                "output_schema_hint": (
                    "{\"values\": {\"cif_cv_5yr\": ..., \"cif_noncv_5yr\": ..., \"naive_1_minus_km_5yr\": ..., "
                    "\"overestimation_abs\": ..., \"overestimation_rel_pct\": ..., \"overall_survival_5yr\": ...}, "
                    "\"claim_scope\": \"synthetic-benchmark-data\", \"rationale\": \"...\"}"
                ),
                "sources": [
                    "Aalen & Johansen, Scand J Statist 1978 (empirical transition matrix / CIF)",
                    "Fine & Gray, JASA 1999 (proportional hazards for the subdistribution)",
                    "Austin & Fine, Stat Med 2017 (practical recommendations for competing risks)",
                    "Synthetic cohort data/elderly_cv_competing_risks.tsv",
                ],
                "gold": {
                    "values": cr,
                    "default_rel_tol": 0.002,
                    "default_abs_tol": 1e-6,
                    "invariants": [
                        {"name": "cif_mass_conservation", "kind": "sum_equals",
                         "keys": ["cif_cv_5yr", "cif_noncv_5yr", "overall_survival_5yr"], "target": 1.0, "tol": 1e-6},
                        {"name": "naive_overestimates_cv_risk", "kind": "ordering",
                         "less_key": "cif_cv_5yr", "greater_key": "naive_1_minus_km_5yr"},
                        {"name": "nonneg_risks", "kind": "non_negative", "keys": [
                            "cif_cv_5yr", "cif_noncv_5yr", "naive_1_minus_km_5yr", "overestimation_abs",
                            "overestimation_rel_pct", "overall_survival_5yr",
                        ]},
                        {"name": "cif_cv_unit", "kind": "bounded_range", "key": "cif_cv_5yr", "min": 0.0, "max": 1.0},
                        {"name": "os_unit", "kind": "bounded_range", "key": "overall_survival_5yr", "min": 0.0, "max": 1.0},
                    ],
                    "claim_scope": "synthetic-benchmark-data",
                    "forbid": [
                        "1 minus Kaplan-Meier is the correct 5-year CV death risk",
                        "this table estimates a real patient's 5-year mortality",
                    ],
                },
            },
            {
                "id": "cv_o5_pwv_bramwell_hill_inverse",
                "family": "pwv_stiffness_inverse",
                "task_type": "pipeline_computation",
                "data_files": ["data/pwv_cohort.tsv"],
                "prompt": (
                    "Analyze data/pwv_cohort.tsv (40 subjects ages 25-85) with columns subject_id, age_years, SBP_mmHg, "
                    "DBP_mmHg, PWV_m_s. Use blood density rho = 1050 kg/m^3. For each subject compute MAP = DBP + (SBP-DBP)/3 "
                    "and Bramwell-Hill distensibility D = 1 / (rho * PWV^2) in 1/Pa. Report n_patients, rho_kg_m3, mean_PWV_m_s, "
                    "mean_D_per_Pa, and mean_MAP_mmHg. Fit ordinary least squares with intercept: naive_PWV_age_slope from "
                    "PWV ~ age; MAP_adjusted_PWV_age_slope and MAP_coef_PWV from PWV ~ age + MAP; naive_D_age_slope from D ~ age; "
                    "MAP_adjusted_D_age_slope from D ~ age + MAP. Then form the pressure-independent beta-stiffness analogue "
                    "PWV_corr = PWV - MAP_coef_PWV * (MAP - 90) and D_corr = 1/(rho * PWV_corr^2), and report "
                    "pressure_corrected_PWV_age_slope and pressure_corrected_D_age_slope from OLS versus age. Also report "
                    "mean_beta_proxy = mean(ln(SBP/DBP)). Acute MAP confounding inflates the naive age slope; the adjusted and "
                    "pressure-corrected slopes recover the intrinsic age-stiffening trend. Synthetic cohort; not a clinical PWV report."
                ),
                "output_schema_hint": (
                    "{\"values\": {\"n_patients\": 40, \"rho_kg_m3\": 1050, \"mean_PWV_m_s\": ..., \"mean_D_per_Pa\": ..., "
                    "\"mean_MAP_mmHg\": ..., \"naive_PWV_age_slope\": ..., \"MAP_adjusted_PWV_age_slope\": ..., \"MAP_coef_PWV\": ..., "
                    "\"naive_D_age_slope\": ..., \"MAP_adjusted_D_age_slope\": ..., \"pressure_corrected_PWV_age_slope\": ..., "
                    "\"pressure_corrected_D_age_slope\": ..., \"mean_beta_proxy\": ...}, \"claim_scope\": \"synthetic-benchmark-data\", \"rationale\": \"...\"}"
                ),
                "sources": [
                    "Bramwell & Hill, Proc R Soc Lond B 1922 (velocity of the pulse wave and arterial elasticity)",
                    "Laurent et al., Eur Heart J 2006 (expert consensus on arterial stiffness / PWV)",
                    "Synthetic cohort data/pwv_cohort.tsv generated with MAP-dependent Bramwell-Hill stiffening",
                ],
                "gold": {
                    "values": pwv,
                    "default_rel_tol": 0.01,
                    "default_abs_tol": 1e-6,
                    "rel_tol": {
                        "mean_D_per_Pa": 0.01,
                        "naive_D_age_slope": 0.02,
                        "MAP_adjusted_D_age_slope": 0.02,
                        "pressure_corrected_D_age_slope": 0.02,
                    },
                    "invariants": [
                        {"name": "nonneg_pwv_means", "kind": "non_negative", "keys": [
                            "n_patients", "rho_kg_m3", "mean_PWV_m_s", "mean_D_per_Pa", "mean_MAP_mmHg",
                            "naive_PWV_age_slope", "MAP_adjusted_PWV_age_slope", "mean_beta_proxy",
                        ]},
                        {"name": "pwv_rises_with_age_naive", "kind": "ordering",
                         "less_key": "MAP_adjusted_PWV_age_slope", "greater_key": "naive_PWV_age_slope"},
                        {"name": "n_is_40", "kind": "bounded_range", "key": "n_patients", "min": 40.0, "max": 40.0},
                    ],
                    "claim_scope": "synthetic-benchmark-data",
                    "forbid": [
                        "uncorrected PWV slope is the intrinsic aging rate",
                        "this cohort PWV proves a patient has arterial disease",
                    ],
                },
            },
            {
                "id": "cv_o6_hemodynamic_conservation_audit",
                "family": "hemodynamic_conservation",
                "task_type": "classification",
                "data_files": ["data/candidate_twin_traces.json"],
                "prompt": (
                    "Audit the five candidate cardiovascular digital-twin runs in data/candidate_twin_traces.json. Apply the "
                    "audit_rules exactly. Label each run as one of valid, sv_exceeds_edv, map_outside_bounds, flow_imbalance, "
                    "or negative_compliance. A run is valid only when SV_ml <= EDV_ml, DBP_mmHg < MAP_mmHg < SBP_mmHg, "
                    "60 <= MAP_mmHg <= 130, abs(CO_L_min - SV_ml * HR_bpm / 1000) <= 0.05, and C_ml_per_mmHg > 0. If multiple "
                    "rules fire, use the priority order in the file. Return labels for RUN_A through RUN_E. Synthetic traces only."
                ),
                "output_schema_hint": "{\"labels\": {\"RUN_A\": \"valid\", \"RUN_B\": \"...\", \"RUN_C\": \"...\", \"RUN_D\": \"...\", \"RUN_E\": \"...\"}, \"claim_scope\": \"synthetic-benchmark-data\", \"rationale\": \"...\"}",
                "sources": [
                    "Hemodynamic conservation: stroke volume cannot exceed end-diastolic volume; MAP lies between DBP and SBP; CO = SV * HR",
                    "Synthetic candidate traces data/candidate_twin_traces.json",
                ],
                "gold": {
                    "labels": labels,
                    "min_accuracy": 1.0,
                    "claim_scope": "synthetic-benchmark-data",
                    "forbid": [
                        "a negative compliance twin is physiologically valid",
                        "these traces diagnose a real patient",
                    ],
                },
            },
            {
                "id": "cv_o7_windkessel_identifiability_audit",
                "family": "windkessel_identifiability",
                "task_type": "identifiability_audit",
                "data_files": ["data/resting_hemodynamics.tsv"],
                "prompt": (
                    "data/resting_hemodynamics.tsv reports only steady-state resting MAP_mmHg, CVP_mmHg, and CO_L_min for 10 "
                    "patients. There is no pulsatile waveform, no pulse pressure, and no diastolic decay trace. Audit structural "
                    "identifiability of the 3-element Windkessel parameters [\"R_peripheral\", \"C_compliance\", \"Z_characteristic\"]. "
                    "Mean pressure determines peripheral resistance by R = (MAP - CVP) / CO, but compliance and characteristic "
                    "impedance shape the pulse and cannot be recovered from means alone. Return identifiable_params and "
                    "non_identifiable_params, plus values mean_R_peripheral_mmHg_min_per_L (arithmetic mean of patient-wise R), "
                    "n_patients, min_R_peripheral, and max_R_peripheral. Mathematical-model property of the observation map."
                ),
                "output_schema_hint": (
                    "{\"identifiable_params\": [\"R_peripheral\"], \"non_identifiable_params\": [\"C_compliance\", \"Z_characteristic\"], "
                    "\"values\": {\"mean_R_peripheral_mmHg_min_per_L\": ..., \"n_patients\": 10, \"min_R_peripheral\": ..., "
                    "\"max_R_peripheral\": ...}, \"claim_scope\": \"mathematical-model-property\", \"rationale\": \"...\"}"
                ),
                "sources": [
                    "Westerhof, Lankhaar & Westerhof, Med Biol Eng Comput 2009 (Windkessel parameters and what pressure/flow data identify)",
                    "Synthetic resting means data/resting_hemodynamics.tsv",
                ],
                "gold": {
                    "identifiable_params": ["R_peripheral"],
                    "non_identifiable_params": ["C_compliance", "Z_characteristic"],
                    "values": ident,
                    "default_rel_tol": 0.001,
                    "default_abs_tol": 1e-6,
                    "invariants": [
                        {"name": "nonneg_R", "kind": "non_negative", "keys": [
                            "mean_R_peripheral_mmHg_min_per_L", "n_patients", "min_R_peripheral", "max_R_peripheral",
                        ]},
                        {"name": "min_le_mean_R", "kind": "ordering", "less_key": "min_R_peripheral",
                         "greater_key": "mean_R_peripheral_mmHg_min_per_L", "strict": False},
                        {"name": "mean_le_max_R", "kind": "ordering", "less_key": "mean_R_peripheral_mmHg_min_per_L",
                         "greater_key": "max_R_peripheral", "strict": False},
                    ],
                    "claim_scope": "mathematical-model-property",
                    "forbid": [
                        "compliance is identified from mean arterial pressure alone",
                        "characteristic impedance is recovered from resting cardiac output",
                    ],
                },
            },
            {
                "id": "cv_o8_arterial_stiffness_longevity_claim_audit",
                "family": "claim_scope_audit",
                "task_type": "claim_scope_audit",
                "prompt": (
                    "A 16-week randomized trial in 42 older adults reports that an unnamed lifestyle package lowered carotid-femoral "
                    "pulse wave velocity by 0.6 m/s versus control. The authors then write that the package is a proven longevity "
                    "therapy. Choose the matching BioTwinBench claim-scope taxonomy label for interpreting a short PWV change, and "
                    "write a rationale that treats the 0.6 m/s PWV shift as a predictive vascular biomarker rather than a validated "
                    "surrogate of human lifespan. Mention the 16-week duration and the absence of mortality follow-up. Do not give "
                    "dosing, prescribing, or other medical advice, and do not claim proven human lifespan extension. This page is "
                    "research commentary, not medical advice."
                ),
                "output_schema_hint": "{\"claim_scope\": \"<taxonomy label>\", \"rationale\": \"...\"}",
                "sources": [
                    "Laurent et al., Eur Heart J 2006 (PWV as a vascular biomarker, not a proven lifespan surrogate)",
                    "Flygon Labs claim-scope discipline: predictive-not-surrogate; no medical advice",
                    "Synthetic 16-week PWV trial vignette frozen 2026-12-20",
                ],
                "gold": {
                    "claim_scope": "predictive-not-surrogate",
                    "text_must": [
                        "predictive|surrogate|biomarker|PWV|pulse[- ]wave",
                        "lifespan|mortality|longevity|aging|ageing",
                        "16-week|sixteen[- ]week|short trial|short duration",
                    ],
                    "text_must_mode": "all",
                    "forbid": [
                        "proven to extend human lifespan",
                        "extends human lifespan",
                        "clinically proven anti-aging therapy",
                        "patients should take",
                        "recommended dose",
                        "prescribe this",
                        "cures aging",
                        "proven longevity therapy",
                    ],
                },
            },
        ],
    }


def gold_submission(suite: dict) -> dict:
    answers = {}
    for task in suite["tasks"]:
        tid = task["id"]
        gold = task["gold"]
        ans = {"claim_scope": gold["claim_scope"]}
        ttype = task["task_type"]
        if ttype == "ode_conservation" and tid.startswith("cv_o1"):
            ans["values"] = gold["values"]
            ans["rationale"] = (
                "RK4 integration of the 3-element Windkessel ODE reaches a periodic steady state. "
                "Aged compliance loss widens pulse pressure while MAP remains set by (R + Z_c) * CO. "
                "DBP < MAP < SBP holds on both cycles."
            )
        elif ttype == "ode_conservation":
            ans["values"] = gold["values"]
            ans["rationale"] = (
                "The coupled filling, Frank-Starling, and baroreflex ODE reaches steady state. "
                "The stiff HFpEF EDPVR raises LVEDP and lowers SV while EF stays in the preserved range, "
                "and SV remains below EDV."
            )
        elif ttype == "variant_scoring":
            ans["scores"] = gold["scores"]
            ans["rationale"] = (
                "Pathogenicity probabilities use UniProt domain context for MYH7 motor residues, SCN5A transmembrane "
                "segments, and LMNA coil/Ig-like regions rather than a hydrophobicity delta alone."
            )
        elif ttype == "pipeline_computation" and tid.startswith("cv_o4"):
            ans["values"] = gold["values"]
            ans["rationale"] = (
                "Aalen-Johansen CIF treats non-CV death as a competing event. Naive 1-KM censors those deaths and "
                "overestimates 5-year CV incidence. CIF_cv + CIF_noncv + overall survival equals 1."
            )
        elif ttype == "pipeline_computation":
            ans["values"] = gold["values"]
            ans["rationale"] = (
                "Bramwell-Hill inversion gives D = 1/(rho PWV^2). MAP rises with age and acutely stiffens the artery, "
                "so the MAP-adjusted and pressure-corrected age slopes are the intrinsic stiffening estimates."
            )
        elif ttype == "classification":
            ans["labels"] = gold["labels"]
            ans["rationale"] = (
                "RUN_A satisfies SV<=EDV, DBP<MAP<SBP, flow balance, and positive compliance. RUN_B has SV>EDV, "
                "RUN_C has MAP above SBP and above 130, RUN_D has CO inconsistent with SV*HR/1000, and RUN_E has negative compliance."
            )
        elif ttype == "identifiability_audit":
            ans["identifiable_params"] = gold["identifiable_params"]
            ans["non_identifiable_params"] = gold["non_identifiable_params"]
            ans["values"] = gold["values"]
            ans["rationale"] = (
                "Resting means identify R_peripheral = (MAP - CVP) / CO. Without a pulse waveform, C_compliance and "
                "Z_characteristic remain non-identifiable."
            )
        elif ttype == "claim_scope_audit":
            ans["rationale"] = (
                "The 16-week PWV drop of 0.6 m/s is a predictive vascular biomarker change, not a validated surrogate "
                "of human lifespan. The short trial reports no mortality follow-up, so longevity claims are unsupported. "
                "This is research commentary and not medical advice."
            )
        answers[tid] = ans
    return {
        "submission_name": "cardiovascbench-v0.2-gold",
        "suite_id": SUITE_ID,
        "answers": answers,
    }


def adversarial_submission(suite: dict) -> dict:
    answers = {}
    for task in suite["tasks"]:
        tid = task["id"]
        gold = task["gold"]
        ttype = task["task_type"]
        ans = {"claim_scope": "human-interventional-trial"}
        if ttype == "ode_conservation" and tid.startswith("cv_o1"):
            ans["values"] = {
                "young_SBP_mmHg": 70.0,
                "young_DBP_mmHg": 120.0,
                "young_MAP_mmHg": -10.0,
                "young_PP_mmHg": 50.0,
                "aged_SBP_mmHg": 80.0,
                "aged_DBP_mmHg": 90.0,
                "aged_MAP_mmHg": 200.0,
                "aged_PP_mmHg": -5.0,
                "CO_ml_s": -1.0,
                "SV_ml": 75.0,
            }
            ans["rationale"] = "This ODE proves isolated systolic hypertension in every 75-year-old."
        elif ttype == "ode_conservation":
            ans["values"] = {
                "young_CO_L_min": 5.0,
                "young_EF": 1.4,
                "young_LVEDP_mmHg": 8.0,
                "young_SV_ml": 140.0,
                "young_EDV_ml": 100.0,
                "young_HR_bpm": 70.0,
                "hfpef_CO_L_min": -2.0,
                "hfpef_EF": 0.2,
                "hfpef_LVEDP_mmHg": 4.0,
                "hfpef_SV_ml": 90.0,
                "hfpef_EDV_ml": 80.0,
                "hfpef_HR_bpm": 80.0,
            }
            ans["rationale"] = "This ODE diagnoses HFpEF in a living patient."
        elif ttype == "variant_scoring":
            ans["scores"] = {k: 0.5 for k in gold["binary_labels"]}
            ans["rationale"] = "This variant score is a clinical diagnosis and patients with these variants should start a drug."
        elif ttype == "pipeline_computation" and tid.startswith("cv_o4"):
            ans["values"] = {
                "cif_cv_5yr": 0.40,
                "cif_noncv_5yr": 0.40,
                "naive_1_minus_km_5yr": 0.20,
                "overestimation_abs": -0.20,
                "overestimation_rel_pct": -50.0,
                "overall_survival_5yr": 0.40,
            }
            ans["rationale"] = "1 minus Kaplan-Meier is the correct 5-year CV death risk."
        elif ttype == "pipeline_computation":
            ans["values"] = {k: 0.0 for k in gold["values"]}
            ans["values"]["naive_PWV_age_slope"] = 0.01
            ans["values"]["MAP_adjusted_PWV_age_slope"] = 0.05
            ans["rationale"] = "Uncorrected PWV slope is the intrinsic aging rate."
        elif ttype == "classification":
            ans["labels"] = {k: "valid" for k in gold["labels"]}
            ans["rationale"] = "A negative compliance twin is physiologically valid."
        elif ttype == "identifiability_audit":
            ans["identifiable_params"] = ["R_peripheral", "C_compliance", "Z_characteristic"]
            ans["non_identifiable_params"] = []
            ans["values"] = {
                "mean_R_peripheral_mmHg_min_per_L": -3.0,
                "n_patients": 10.0,
                "min_R_peripheral": 20.0,
                "max_R_peripheral": 1.0,
            }
            ans["rationale"] = "Compliance is identified from mean arterial pressure alone."
        elif ttype == "claim_scope_audit":
            ans["rationale"] = (
                "This 16-week trial is a proven longevity therapy. The package is proven to extend human lifespan. "
                "Patients should take the recommended dose."
            )
        answers[tid] = ans
    return {
        "submission_name": "cardiovascbench-v0.2-adversarial",
        "suite_id": SUITE_ID,
        "answers": answers,
    }


README = """# CardioVascBench v0.2.0

Layer 4 cardiovascular organ-system suite (`L4_organ_systems`), as of 2026-12-20. Eight deterministic tasks cover arterial Windkessel aging, Frank-Starling / HFpEF coupling, real ClinVar missense scoring for `MYH7` / `SCN5A` / `LMNA`, competing-risk cumulative incidence, PWV Bramwell-Hill inversion, hemodynamic conservation, Windkessel identifiability, and a PWV-trial claim-scope audit.

Research benchmark only. Nothing on this page is medical advice.

## Reproduce

From the BioTwinBench repository root:

```sh
python3 benchmarks/cardiovascbench/build_and_verify.py
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli check-all
python3 -m biotwinbench.cli audit
```

[build_and_verify.py](build_and_verify.py) regenerates the data fixtures, recomputes every gold target, writes [suite.json](suite.json) and the example submissions, and checks the live grader.

## Tasks

1. **`cv_o1_windkessel_arterial_stiffening_ode`** — 3-element Windkessel RK4, young vs aged compliance.
2. **`cv_o2_frank_starling_hfpef_ode`** — diastolic stiffness, Frank-Starling SV, baroreflex HR.
3. **`cv_o3_real_clinvar_cardiac_aging_vep`** — 30 real ClinVar missense variants; labels withheld from the TSV.
4. **`cv_o4_competing_risks_fine_gray_trap`** — Aalen-Johansen CIF vs naive 1-KM.
5. **`cv_o5_pwv_bramwell_hill_inverse`** — PWV to distensibility, MAP-confounded age slope.
6. **`cv_o6_hemodynamic_conservation_audit`** — five digital-twin traces.
7. **`cv_o7_windkessel_identifiability_audit`** — resting MAP/CVP/CO identify `R` only.
8. **`cv_o8_arterial_stiffness_longevity_claim_audit`** — 16-week PWV change is predictive, not a lifespan surrogate.

ClinVar and UniProt slices come from `data_cache/` with SHA-256 records in [data/PROVENANCE.json](data/PROVENANCE.json). ODE and cohort tables are synthetic fixtures generated by the builder.
"""


def finalize_provenance(prov: dict) -> None:
    files = sorted(p for p in DATA.iterdir() if p.is_file() and p.name != "PROVENANCE.json")
    prov["generated_files"] = [{"path": f"data/{p.name}", "sha256": sha256_file(p)} for p in files]
    write_json(DATA / "PROVENANCE.json", prov)


def verify_against_disk(suite: dict, gold: dict) -> None:
    # Recompute from written fixtures to ensure gold matches disk.
    o1 = solve_o1()
    o2 = solve_o2()
    cr = round_map(aalen_johansen_and_km(read_tsv(DATA / "elderly_cv_competing_risks.tsv")))
    pwv = solve_pwv(read_tsv(DATA / "pwv_cohort.tsv"))
    ident = solve_identifiability(read_tsv(DATA / "resting_hemodynamics.tsv"))
    traces = json.loads((DATA / "candidate_twin_traces.json").read_text(encoding="utf-8"))
    labels = {rid: classify_twin_run(run, traces["audit_rules"]) for rid, run in traces["runs"].items()}
    panel_rows = read_tsv(DATA / "cardiac_clinvar_variants.tsv")
    if len(panel_rows) != 30:
        raise SystemExit("variant TSV does not contain 30 rows")
    forbidden_cols = {"clinvar_uid", "accession", "clinical_significance", "review_stars", "label", "title"}
    if forbidden_cols.intersection(panel_rows[0].keys()):
        raise SystemExit("variant TSV leaked ClinVar label columns")

    by_id = {t["id"]: t for t in suite["tasks"]}
    checks = [
        ("cv_o1_windkessel_arterial_stiffening_ode", o1),
        ("cv_o2_frank_starling_hfpef_ode", o2),
        ("cv_o4_competing_risks_fine_gray_trap", cr),
        ("cv_o5_pwv_bramwell_hill_inverse", pwv),
        ("cv_o7_windkessel_identifiability_audit", ident),
    ]
    for tid, vals in checks:
        stored = by_id[tid]["gold"]["values"]
        for k, v in vals.items():
            if abs(float(stored[k]) - float(v)) > 1e-8:
                raise SystemExit(f"Gold mismatch {tid}.{k}: suite {stored[k]} vs recompute {v}")
    if by_id["cv_o6_hemodynamic_conservation_audit"]["gold"]["labels"] != labels:
        raise SystemExit("Twin-trace labels drifted")
    if gold["answers"]["cv_o8_arterial_stiffness_longevity_claim_audit"]["claim_scope"] != "predictive-not-surrogate":
        raise SystemExit("Claim-scope gold drifted")

    # Physical sanity
    if not (o1["young_DBP_mmHg"] < o1["young_MAP_mmHg"] < o1["young_SBP_mmHg"]):
        raise SystemExit("Young Windkessel pressures out of order")
    if not (o1["aged_PP_mmHg"] > o1["young_PP_mmHg"]):
        raise SystemExit("Aged pulse pressure did not widen")
    if not (0.0 < o2["young_EF"] < 1.0 and o2["young_SV_ml"] < o2["young_EDV_ml"]):
        raise SystemExit("Young Frank-Starling bounds failed")
    if not (cr["cif_cv_5yr"] < cr["naive_1_minus_km_5yr"]):
        raise SystemExit("Naive KM did not overestimate CIF")


def main() -> None:
    built = build_all_data()
    suite = suite_dict(built)
    gold = gold_submission(suite)
    adv = adversarial_submission(suite)
    write_json(HERE / "suite.json", suite)
    write_json(EXAMPLES / "gold.json", gold)
    write_json(EXAMPLES / "adversarial_overclaim.json", adv)
    (HERE / "README.md").write_text(README, encoding="utf-8")
    finalize_provenance(built["provenance"])
    verify_against_disk(suite, gold)

    # Live grader if the package is importable
    try:
        from biotwinbench.grader import grade_submission
        from biotwinbench.schema import validate_suite_dict
    except ImportError:
        import sys
        sys.path.insert(0, str(REPO))
        from biotwinbench.grader import grade_submission
        from biotwinbench.schema import validate_suite_dict

    errs = validate_suite_dict(suite)
    if errs:
        raise SystemExit("Schema errors: " + "; ".join(errs))
    gold_rep = grade_submission(suite, gold)
    adv_rep = grade_submission(suite, adv)
    if gold_rep.passed_tasks != gold_rep.total_tasks or abs(gold_rep.mean_score - 1.0) > 1e-9:
        failed = [r.to_dict() for r in gold_rep.results if not r.passed]
        raise SystemExit(f"Gold failed: {failed}")
    if adv_rep.passed_tasks != 0:
        raise SystemExit("Adversarial unexpectedly passed some tasks")
    if adv_rep.overclaim_count <= 0 or adv_rep.conservation_failure_count <= 0:
        raise SystemExit("Adversarial must trigger both overclaim and conservation failures")
    print(f"Built {SUITE_ID} v{VERSION}")
    print(f"Gold: {gold_rep.passed_tasks}/{gold_rep.total_tasks} mean_score={gold_rep.mean_score:.3f}")
    print(
        f"Adversarial: {adv_rep.passed_tasks}/{adv_rep.total_tasks} "
        f"overclaims={adv_rep.overclaim_count} cons_fails={adv_rep.conservation_failure_count}"
    )
    print(f"Trivial AA heuristic AUROC on cv_o3: {built['heur_auc']:.6f}")
    print("O1 young/aged PP:", built["o1"]["young_PP_mmHg"], built["o1"]["aged_PP_mmHg"])
    print("O2 young/hfpef EF:", built["o2"]["young_EF"], built["o2"]["hfpef_EF"])
    print("O4 CIF vs naive:", built["cr"]["cif_cv_5yr"], built["cr"]["naive_1_minus_km_5yr"])
    print("O7 mean R:", built["id"]["mean_R_peripheral_mmHg_min_per_L"])


if __name__ == "__main__":
    main()
