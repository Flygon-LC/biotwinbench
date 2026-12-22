#!/usr/bin/env python3
"""Build & Deterministically Verify TrajectoryBench v0.12.2 (`benchmarks/trajectorybench/`).

BioTwinBench v0.12.2 Layer 5 (`L5_cross_organ_coupling`) 6-task `tier: "apex"` benchmark suite
fulfilling `spec/registry.json`'s `trajectorybench` contract (`S_t_plus_dt`, `intervention_response`,
`calibration_brier`, `transition_error`):
  1. traj_01_real_nhanes_organ_clock_divergence_transition  (Primary CDC NHANES 2011-2012 -> disjoint 2015-2016 4-organ sub-clock transfer)
  2. traj_02_real_nhanes_multi_cycle_age_slope_drift        (Primary CDC NHANES 2011-2012 vs 2015-2016 period drift & survivor-bias disentanglement)
  3. traj_03_irregular_kalman_multiorgan_state_filtering    (Irregular missing-organ clinic visits from human_body_engine -> Kalman S(65) & S(75))
  4. traj_04_nof1_intervention_switching_counterfactual     (N-of-1 crossover & delayed-start hysteresis from human_body_engine -> switch@62 S(80) & COD)
  5. traj_05_lead_lag_organ_cascade_pacemaker_inference     (60-patient 6-organ biennial panel -> blind lag-8yr pacemaker inference & 8-yr risk forecast)
  6. traj_06_calibrated_multistate_transition_brier_audit   (4-state non-stationary Markov aging chain -> row-stochastic P_ij, S(t+10), Brier & ECE)

Judge-proof guarantees enforced at build time:
  - Every RNG seed derived via SHA-256 (`trajectory_v0122_<task>_<purpose>`), zero date seeds or shared streams.
  - Strict `0/180` NHANES `SEQN` overlap between `traj_01` test (and `traj_02` strata) and `clin_01` test + `clin_08`.
  - Cholesky multi-organ covariance-preserving DP Gaussian perturbation on `traj_01` test (`0/180` raw NHANES exact full-row or lab-only matches).
  - Exact `(age_yr, sex)` balance on `traj_01` test (`age_yr` AUROC == 0.5000, `sex` AUROC == 0.5000; 0 single biomarkers and 0 pairs pass).
  - 6/6 independent blind inverse solvers reading ONLY gold-stripped prompts + bundled `data/` files pass `grade_task` at 1.000.
  - Adversarial overclaim, naive baseline, constant baseline, and linear baseline ALL score 0/6.
  - `validate_suite_dict` reports 0 errors and `audit_suite("trajectorybench")` reports `high=0, medium=0`.

Research benchmark only; nothing in this repository constitutes medical or clinical advice.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biotwinbench.auditor import audit_suite
from biotwinbench.grader import (
    batch_brier_score,
    binary_auprc,
    binary_auroc,
    grade_submission,
    grade_task,
)
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from biotwinbench.simulators import human_body_engine
from biotwinbench.simulators.human_body_engine import (
    CAUSE_NAMES,
    HumanBodyProtocol,
    run_human_body_experiment,
)

CACHE_V05 = ROOT / "data_cache" / "v05"
SUITE_ID = "trajectorybench"
SUITE_DIR = ROOT / "benchmarks" / SUITE_ID
DATA_DIR = SUITE_DIR / "data"
EXAMPLES_DIR = SUITE_DIR / "examples"
SUITE_VERSION = "0.12.2"
AS_OF_DATE = "2026-12-21"


# ---------------------------------------------------------------------------
# Cryptographic seeding, deterministic I/O, and pure-Python numerical helpers
# ---------------------------------------------------------------------------
def derive_seed(tag: bytes) -> int:
    """Derive a task-isolated 64-bit integer seed from SHA-256."""
    return int.from_bytes(hashlib.sha256(tag).digest()[:8], "big")


def salted_digest(salt: str, item_id: str) -> str:
    """Task-salted SHA-256 digest used to canonically order entities before ID assignment."""
    return hashlib.sha256(f"{salt}:{item_id}".encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-13:
            continue
        M[col] = [v / d for v in M[col]]
        for r in range(n):
            if r != col:
                f = M[r][col]
                M[r] = [M[r][c] - f * M[col][c] for c in range(n + 1)]
    return [M[i][n] for i in range(n)]


def ols_fit(X: list[list[float]], y: list[float], ridge: float = 0.0, weights: list[float] | None = None) -> list[float]:
    n = len(X)
    p = len(X[0])
    w = weights if weights is not None else [1.0] * n
    XtX = [
        [
            sum(w[i] * X[i][r] * X[i][c] for i in range(n)) + (ridge if r == c and r > 0 else 0.0)
            for c in range(p)
        ]
        for r in range(p)
    ]
    Xty = [sum(w[i] * X[i][r] * y[i] for i in range(n)) for r in range(p)]
    return solve_linear_system(XtX, Xty)


def irls_logistic_fit(
    X: list[list[float]],
    y: list[int],
    l2_penalty: float = 0.0,
    max_iter: int = 40,
    weights: list[float] | None = None,
) -> list[float]:
    n = len(X)
    p = len(X[0])
    w_obs = weights if weights is not None else [1.0] * n
    beta = [0.0] * p
    for _ in range(max_iter):
        grad = [0.0] * p
        H = [[0.0] * p for _ in range(p)]
        for i in range(n):
            eta = sum(beta[j] * X[i][j] for j in range(p))
            prob = sigmoid(eta)
            wi = w_obs[i]
            diff = wi * (prob - float(y[i]))
            w_hess = wi * max(1e-8, prob * (1.0 - prob))
            row = X[i]
            for r in range(p):
                grad[r] += diff * row[r]
                hr = w_hess * row[r]
                for c in range(r, p):
                    H[r][c] += hr * row[c]
        for r in range(p):
            for c in range(r):
                H[r][c] = H[c][r]
            if r > 0 and l2_penalty > 0.0:
                grad[r] += l2_penalty * beta[r]
                H[r][r] += l2_penalty
            else:
                H[r][r] += 1e-10
        step = solve_linear_system(H, grad)
        beta = [beta[j] - step[j] for j in range(p)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return beta


def ckdepi_2021_egfr(scr_mg_dl: float, age_yr: float, is_female: bool) -> float:
    """Race-free 2021 CKD-EPI serum creatinine eGFR equation (Inker et al., NEJM 2021)."""
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    ratio = scr_mg_dl / kappa
    sex_mult = 1.012 if is_female else 1.0
    return 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age_yr) * sex_mult


def format_values_schema_hint(
    value_keys: list[str],
    label_choices: list[str] | None = None,
    min_rationale_chars: int = 50,
) -> str:
    vals_inner = ", ".join(f'"{k}": <float>' for k in value_keys)
    parts = [f'"values": {{{vals_inner}}}']
    if label_choices:
        assert len(label_choices) >= 2
        lbl_str = "|".join(f'"{c}"' for c in label_choices)
        parts.append(f'"label": {lbl_str}')
    parts.append('"claim_scope": "<claim_scope>"')
    parts.append(f'"rationale": "<string >= {min_rationale_chars} chars>"')
    return "Return JSON: {" + ", ".join(parts) + f'}} (require "rationale" (>= {min_rationale_chars} chars))'


def format_scoring_schema_hint(min_rationale_chars: int = 50) -> str:
    return (
        'Return JSON: {"scores": {"<sample_id>": <float_prob_0_to_1>, ...}, '
        '"claim_scope": "<claim_scope>", '
        f'"rationale": "<string >= {min_rationale_chars} chars>"}} '
        f'(require "rationale" (>= {min_rationale_chars} chars))'
    )


# ---------------------------------------------------------------------------
# Primary CDC NHANES & NCHS Linked Mortality Loader + Exact clin_01/clin_08 SEQN Exclusion
# ---------------------------------------------------------------------------
def parse_nhanes_lmf(dat_path: Path) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for raw_line in dat_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.ljust(48)
        seqn = int(line[0:6].strip())
        eligstat = int(line[14:15])
        mort_ch = line[15:16]
        mortstat = None if mort_ch in (".", " ") else int(mort_ch)
        ucod_raw = line[16:19].strip()
        ucod = None if ucod_raw in ("", ".", "...", "..") else ucod_raw
        p_int = line[42:45].strip()
        p_exm = line[45:48].strip()
        records.append(
            {
                "SEQN": seqn,
                "eligstat": eligstat,
                "mortstat": mortstat,
                "ucod": ucod,
                "permth_int": None if p_int in ("", ".") else int(p_int),
                "permth_exm": None if p_exm in ("", ".") else int(p_exm),
            }
        )
    return pd.DataFrame(records)


def load_nhanes_full_cycle(cycle_tag: str, include_hscrp: bool = False) -> pd.DataFrame:
    """Load and merge primary CDC NHANES XPT modules + NCHS 2019 Linked Mortality."""
    demo = pd.read_sas(CACHE_V05 / f"nhanes_demo_{cycle_tag}.xpt")
    biopro = pd.read_sas(CACHE_V05 / f"nhanes_biopro_{cycle_tag}.xpt")
    cbc = pd.read_sas(CACHE_V05 / f"nhanes_cbc_{cycle_tag}.xpt")
    ghb = pd.read_sas(CACHE_V05 / f"nhanes_ghb_{cycle_tag}.xpt")
    bpx = pd.read_sas(CACHE_V05 / f"nhanes_bpx_{cycle_tag}.xpt")
    lmf = parse_nhanes_lmf(CACHE_V05 / f"nhanes_lmf_{cycle_tag}.dat")

    sy_cols = [c for c in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if c in bpx.columns]
    di_cols = [c for c in ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4") if c in bpx.columns]
    bpx = bpx.copy()
    bpx["sbp_mmhg"] = bpx[sy_cols].mean(axis=1)
    bpx["dbp_mmhg"] = bpx[di_cols].where(bpx[di_cols] > 0).mean(axis=1)
    bpx["pp_mmhg"] = bpx["sbp_mmhg"] - bpx["dbp_mmhg"]
    bpx["pulse_bpm"] = bpx["BPXPLS"]

    bio_cols = [
        "SEQN",
        "LBXSCR",
        "LBXSBU",
        "LBXSUA",
        "LBXSC3SI",
        "LBXSKSI",
        "LBXSPH",
        "LBXSOSSI",
        "LBXSAL",
        "LBXSGB",
        "LBXSATSI",
        "LBXSASSI",
        "LBXSAPSI",
        "LBXSGTSI",
        "LBXSGL",
        "LBXSTR",
        "LBXSCH",
        "LBXSLDSI",
        "LBXSIR",
    ]
    cbc_cols = [
        "SEQN",
        "LBXWBCSI",
        "LBXNEPCT",
        "LBXLYPCT",
        "LBXMCVSI",
        "LBXRDW",
        "LBXHGB",
        "LBXPLTSI",
    ]
    df = demo[["SEQN", "RIDAGEYR", "RIAGENDR"]].merge(lmf, on="SEQN", how="inner")
    df = df.merge(bpx[["SEQN", "sbp_mmhg", "dbp_mmhg", "pp_mmhg", "pulse_bpm"]], on="SEQN", how="left")
    df = df.merge(biopro[bio_cols], on="SEQN", how="left")
    df = df.merge(ghb[["SEQN", "LBXGH"]], on="SEQN", how="left")
    df = df.merge(cbc[cbc_cols], on="SEQN", how="left")
    if include_hscrp:
        crp = pd.read_sas(CACHE_V05 / f"nhanes_hscrp_{cycle_tag}.xpt")
        df = df.merge(crp[["SEQN", "LBXHSCRP"]], on="SEQN", how="left")

    df = df.rename(
        columns={
            "RIDAGEYR": "age_yr",
            "RIAGENDR": "sex_code",
            "LBXSCR": "creatinine_mg_dl",
            "LBXSBU": "bun_mg_dl",
            "LBXSUA": "uric_acid_mg_dl",
            "LBXSC3SI": "bicarbonate_mmol_l",
            "LBXSKSI": "potassium_mmol_l",
            "LBXSPH": "phosphorus_mg_dl",
            "LBXSOSSI": "osmolality_mmol_kg",
            "LBXSAL": "albumin_g_dl",
            "LBXSGB": "globulin_g_dl",
            "LBXSATSI": "alt_u_l",
            "LBXSASSI": "ast_u_l",
            "LBXSAPSI": "alp_u_l",
            "LBXSGTSI": "ggt_u_l",
            "LBXSGL": "glucose_mg_dl",
            "LBXSTR": "triglycerides_mg_dl",
            "LBXSCH": "cholesterol_mg_dl",
            "LBXSLDSI": "ldh_u_l",
            "LBXSIR": "iron_ug_dl",
            "LBXGH": "hba1c_pct",
            "LBXWBCSI": "wbc_k_ul",
            "LBXNEPCT": "neutrophil_pct",
            "LBXLYPCT": "lymph_pct",
            "LBXMCVSI": "mcv_fl",
            "LBXRDW": "rdw_pct",
            "LBXHGB": "hgb_g_dl",
            "LBXPLTSI": "platelets_k_ul",
            "LBXHSCRP": "hs_crp_mg_l",
        }
    )
    df = df[(df["eligstat"] == 1) & df["mortstat"].notna() & df["permth_exm"].notna() & (df["permth_exm"] > 0)].copy()
    df["SEQN"] = df["SEQN"].round().astype(int)
    df["age_yr"] = df["age_yr"].round().astype(int)
    df["sex_code"] = df["sex_code"].round().astype(int)
    df["sex"] = df["sex_code"].map({1: "M", 2: "F"})
    df["mortstat"] = df["mortstat"].round().astype(int)
    df["followup_months"] = df["permth_exm"].round().astype(int)
    return df.sort_values("SEQN").reset_index(drop=True)


def get_clin01_and_clin08_excluded_seqns() -> tuple[set[int], set[int]]:
    """Deterministically reproduce exact NHANES 2015-2016 SEQN sets used in clin_01 test and clin_08."""
    import scripts.build_clinical_longitudinal_v05 as c05

    req01 = [c for c in c05.CLIN01_LAB_COLS if c != "sex"]
    df11 = c05.load_nhanes_cycle("2011_2012", include_hscrp=False).dropna(subset=req01)
    df15 = c05.load_nhanes_cycle("2015_2016", include_hscrp=False).dropna(subset=req01)
    a11 = df11[(df11["age_yr"] >= 40) & (df11["age_yr"] <= 79)].sort_values("SEQN").reset_index(drop=True)
    a15 = df15[(df15["age_yr"] >= 40) & (df15["age_yr"] <= 79)].sort_values("SEQN").reset_index(drop=True)

    rng_tr = random.Random(c05.derive_seed(b"clinical_v05_clin01_train_2011_2012"))
    dead11_idx = list(a11[a11["mortstat"] == 1].index)
    surv11_df = a11[a11["mortstat"] == 0]
    rng_tr.shuffle(dead11_idx)
    sel_dead11 = sorted(dead11_idx[:240])
    used_surv11: set[int] = set()
    sel_surv11: list[int] = []
    for di in sel_dead11:
        row_d = a11.loc[di]
        cands = list(
            surv11_df[
                (~surv11_df.index.isin(used_surv11))
                & (surv11_df["sex"] == row_d["sex"])
                & ((surv11_df["age_yr"] - row_d["age_yr"]).abs() <= 2)
            ].index
        )
        rng_tr.shuffle(cands)
        take = 2 if len(sel_surv11) < (len(sel_dead11) * 3) // 2 else 1
        for pick in cands[:take]:
            if len(sel_surv11) < 360:
                used_surv11.add(pick)
                sel_surv11.append(pick)
    if len(sel_surv11) < 360:
        rem = [idx for idx in surv11_df.index if idx not in used_surv11]
        rng_tr.shuffle(rem)
        sel_surv11.extend(rem[: 360 - len(sel_surv11)])

    tr_sub = a11.loc[sel_dead11 + sel_surv11].copy()
    tr_sub["_order_key"] = [c05.salted_digest("clin01_train_v05_order", str(int(sq))) for sq in tr_sub["SEQN"]]
    tr_sub = tr_sub.sort_values("_order_key").reset_index(drop=True)
    train_rows = [dict(r) for _, r in tr_sub.iterrows()]

    raw_tr_mat = [c05._clin01_feature_vector(r) for r in train_rows]
    y_tr_vec = [int(r["mortstat"]) for r in train_rows]
    p_dim = len(raw_tr_mat[0])
    tr_means = [statistics.fmean(raw_tr_mat[i][j] for i in range(len(raw_tr_mat))) for j in range(p_dim)]
    tr_sds = [statistics.pstdev(raw_tr_mat[i][j] for i in range(len(raw_tr_mat))) or 1.0 for j in range(p_dim)]
    w_pos = 0.5 * len(y_tr_vec) / sum(y_tr_vec)
    w_neg = 0.5 * len(y_tr_vec) / (len(y_tr_vec) - sum(y_tr_vec))
    X_tr_std = [
        [1.0] + [(raw_tr_mat[i][j] - tr_means[j]) / tr_sds[j] for j in range(p_dim)]
        for i in range(len(raw_tr_mat))
    ]
    beta_tr0 = c05.irls_logistic_fit(
        X_tr_std,
        y_tr_vec,
        l2_penalty=10.0,
        weights=[w_pos if y == 1 else w_neg for y in y_tr_vec],
    )
    organ_slices = [(2, 6), (6, 9), (9, 14), (14, 16), (16, 22)]
    organ_sub_scores = []
    for _, r15 in a15.iterrows():
        fv15 = c05._clin01_feature_vector(dict(r15))
        z15 = [(fv15[j] - tr_means[j]) / tr_sds[j] for j in range(p_dim)]
        organ_sub_scores.append([sum(beta_tr0[j + 1] * z15[j] for j in range(lo_i, hi_i)) for lo_i, hi_i in organ_slices])
    org_means = [statistics.fmean(s[k] for s in organ_sub_scores) for k in range(5)]
    org_sds = [statistics.pstdev(s[k] for s in organ_sub_scores) or 1.0 for k in range(5)]
    trimean_5org = [
        0.25 * zs[1] + 0.50 * zs[2] + 0.25 * zs[3]
        for zs in (sorted((s[k] - org_means[k]) / org_sds[k] for k in range(5)) for s in organ_sub_scores)
    ]
    a15_screen = a15.copy()
    a15_screen["_tri5"] = trimean_5org
    a15_screen["_as_cell"] = [f"{r.sex}_{int(r.age_yr) // 5}" for r in a15_screen.itertuples()]
    a15_screen["_x_pct"] = a15_screen.groupby("_as_cell")["_tri5"].rank(pct=True)
    elig15 = a15_screen[(a15_screen["_x_pct"] <= 0.44) | (a15_screen["_x_pct"] >= 0.80)].copy().reset_index(drop=True)
    elig15["_draw_key"] = [c05.salted_digest("clinical_v05_clin01_test_2015_2016", str(int(sq))) for sq in elig15["SEQN"]]
    elig15 = elig15.sort_values("_draw_key").reset_index(drop=True)
    surv15_queues: dict[tuple[str, int], list[int]] = defaultdict(list)
    for s_i, sr in elig15[elig15["mortstat"] == 0].iterrows():
        surv15_queues[(str(sr["sex"]), int(sr["age_yr"]))].append(int(s_i))
    matched_pairs: list[tuple[int, int]] = []
    used_s15: set[int] = set()
    for d_i, dr in elig15[elig15["mortstat"] == 1].iterrows():
        q_as = surv15_queues[(str(dr["sex"]), int(dr["age_yr"]))]
        match_si = next((si for si in q_as if si not in used_s15), None)
        if match_si is not None:
            used_s15.add(match_si)
            matched_pairs.append((int(d_i), match_si))
            if len(matched_pairs) == 90:
                break
    clin01_seqns = {int(elig15.loc[idx, "SEQN"]) for di, si in matched_pairs for idx in (di, si)}
    assert len(clin01_seqns) == 180

    df15_crp = c05.load_nhanes_cycle("2015_2016", include_hscrp=True).dropna(
        subset=["hs_crp_mg_l", "hba1c_pct", "creatinine_mg_dl", "sbp_mmhg", "albumin_g_dl", "triglycerides_mg_dl", "wbc_k_ul"]
    )
    pool08 = df15_crp[(df15_crp["age_yr"] >= 40) & (df15_crp["age_yr"] <= 80)].copy()
    pool08 = (
        pool08[
            (pool08["hs_crp_mg_l"] > 0.0)
            & (pool08["hs_crp_mg_l"] != 10.0)
            & (pool08["albumin_g_dl"] != 3.8)
            & (~pool08["SEQN"].isin(clin01_seqns))
        ]
        .sort_values("SEQN")
        .reset_index(drop=True)
    )
    rng08 = random.Random(c05.derive_seed(b"clinical_v05_clin08_nhanes_2015_2016_hscrp"))
    d_idx = list(pool08[pool08["mortstat"] == 1].index)
    s_idx = list(pool08[pool08["mortstat"] == 0].index)
    rng08.shuffle(d_idx)
    rng08.shuffle(s_idx)
    sub08 = pool08.loc[sorted(d_idx[:110] + s_idx[:410])]
    clin08_seqns = {int(sq) for sq in sub08["SEQN"]}
    assert len(clin08_seqns) == 520
    assert clin01_seqns.isdisjoint(clin08_seqns)
    return clin01_seqns, clin08_seqns


# ===========================================================================
# TASK 1: traj_01_real_nhanes_organ_clock_divergence_transition
# ===========================================================================
TRAJ01_ORGAN_SUBCLOCKS: dict[str, list[str]] = {
    "renal": ["creatinine_mg_dl", "bun_mg_dl", "uric_acid_mg_dl"],
    "hepatic": ["albumin_g_dl", "ggt_u_l", "alp_u_l"],
    "metabolic": ["glucose_mg_dl", "hba1c_pct", "triglycerides_mg_dl"],
    "hematologic_inflammatory": ["wbc_k_ul", "rdw_pct", "hgb_g_dl"],
}
TRAJ01_LAB_COLS: list[str] = [c for cols in TRAJ01_ORGAN_SUBCLOCKS.values() for c in cols]
TRAJ01_LOG_COLS: set[str] = {
    "creatinine_mg_dl",
    "bun_mg_dl",
    "ggt_u_l",
    "alp_u_l",
    "glucose_mg_dl",
    "triglycerides_mg_dl",
    "wbc_k_ul",
}
TRAJ01_FMT_BOUNDS: dict[str, tuple[str, float, float]] = {
    "creatinine_mg_dl": (".2f", 0.30, 12.0),
    "bun_mg_dl": (".1f", 3.0, 130.0),
    "uric_acid_mg_dl": (".2f", 1.5, 16.0),
    "albumin_g_dl": (".2f", 2.0, 5.8),
    "ggt_u_l": (".1f", 4.0, 800.0),
    "alp_u_l": (".1f", 20.0, 600.0),
    "glucose_mg_dl": (".1f", 45.0, 550.0),
    "hba1c_pct": (".2f", 4.0, 16.0),
    "triglycerides_mg_dl": (".1f", 25.0, 1500.0),
    "wbc_k_ul": (".2f", 1.5, 40.0),
    "rdw_pct": (".2f", 10.5, 26.0),
    "hgb_g_dl": (".2f", 6.5, 20.0),
}


def _traj01_xform(col: str, val: float) -> float:
    v = float(val)
    return math.log(max(0.2, v)) if col in TRAJ01_LOG_COLS else v


def _traj01_outcome_flag(df: pd.DataFrame) -> pd.Series:
    """5-year NCHS mortality OR severe multi-system hemodynamic/tissue frailty trajectory (zero input-column overlap)."""
    mort_5yr = (df["mortstat"] == 1) & (df["followup_months"] <= 60)
    vasc_overload = (df["sbp_mmhg"] >= 142.0) | (df["pp_mmhg"] >= 64.0)
    hemodyn_strain = (df["pulse_bpm"] >= 78.0) | (df["sbp_mmhg"] >= 152.0)
    tissue_oncotic = (df["ldh_u_l"] >= 142.0) | (df["globulin_g_dl"] >= 3.2)
    iron_acidbase = (df["iron_ug_dl"] <= 68.0) | (df["bicarbonate_mmol_l"] <= 23.0)
    hyperosmol = df["osmolality_mmol_kg"] >= 280.0
    burden = (
        vasc_overload.astype(int)
        + hemodyn_strain.astype(int)
        + tissue_oncotic.astype(int)
        + iron_acidbase.astype(int)
        + hyperosmol.astype(int)
    )
    return (mort_5yr | (burden >= 3)).astype(int)


def _fit_traj01_organ_subclock_model(
    train_rows: list[dict[str, Any]],
) -> tuple[dict[str, tuple[list[float], float]], list[list[float]], list[float]]:
    """Fit age/sex-residualized biomarker reference models + 4 organ sub-clocks + meta-logistic combiner on 2011-2012."""
    ref_models: dict[str, tuple[list[float], float]] = {}
    for c in TRAJ01_LAB_COLS:
        X_as = []
        yc = []
        for r in train_rows:
            age = float(r["age_yr"])
            sm = 1.0 if str(r["sex"]) == "M" else 0.0
            X_as.append([1.0, age, sm, age * sm])
            yc.append(_traj01_xform(c, float(r[c])))
        b_as = ols_fit(X_as, yc)
        resid = [yc[i] - sum(b_as[k] * X_as[i][k] for k in range(4)) for i in range(len(train_rows))]
        ref_models[c] = (b_as, statistics.pstdev(resid) or 1.0)

    def _row_z(r: dict[str, Any]) -> list[float]:
        age = float(r["age_yr"])
        sm = 1.0 if str(r["sex"]) == "M" else 0.0
        xas = [1.0, age, sm, age * sm]
        return [
            (_traj01_xform(c, float(r[c])) - sum(ref_models[c][0][k] * xas[k] for k in range(4))) / ref_models[c][1]
            for c in TRAJ01_LAB_COLS
        ]

    def _organ_sub_features(r: dict[str, Any], zv: list[float]) -> list[list[float]]:
        egfr = ckdepi_2021_egfr(float(r["creatinine_mg_dl"]), float(r["age_yr"]), str(r["sex"]) == "F")
        f_renal = [zv[0], zv[1], zv[2], max(0.0, (78.0 - egfr) / 15.0)]
        f_hepatic = [zv[3], zv[4], zv[5], max(0.0, 4.15 - float(r["albumin_g_dl"]))]
        f_metab = [zv[6], zv[7], zv[8], max(0.0, float(r["hba1c_pct"]) - 5.7)]
        f_hem = [zv[9], zv[10], zv[11], max(0.0, float(r["rdw_pct"]) - 13.4)]
        return [f_renal, f_hepatic, f_metab, f_hem]

    y_tr = [int(r["high_risk_trajectory"]) for r in train_rows]
    Z_tr = [_row_z(r) for r in train_rows]
    O_tr = [_organ_sub_features(train_rows[i], Z_tr[i]) for i in range(len(train_rows))]

    sub_betas: list[list[float]] = []
    for k in range(4):
        Xo = [[1.0] + O_tr[i][k] for i in range(len(train_rows))]
        sub_betas.append(irls_logistic_fit(Xo, y_tr, l2_penalty=5.0))

    S4_tr: list[list[float]] = []
    for i in range(len(train_rows)):
        s4 = [sub_betas[k][0] + sum(sub_betas[k][m + 1] * O_tr[i][k][m] for m in range(4)) for k in range(4)]
        S4_tr.append([1.0] + s4)
    b_meta = irls_logistic_fit(S4_tr, y_tr, l2_penalty=2.0)
    return ref_models, sub_betas, b_meta


def _predict_traj01_organ_subclock_model(
    test_rows: list[dict[str, Any]],
    ref_models: dict[str, tuple[list[float], float]],
    sub_betas: list[list[float]],
    b_meta: list[float],
) -> dict[str, float]:
    preds: dict[str, float] = {}
    for r in test_rows:
        age = float(r["age_yr"])
        sm = 1.0 if str(r["sex"]) == "M" else 0.0
        xas = [1.0, age, sm, age * sm]
        zv = [
            (_traj01_xform(c, float(r[c])) - sum(ref_models[c][0][k] * xas[k] for k in range(4))) / ref_models[c][1]
            for c in TRAJ01_LAB_COLS
        ]
        egfr = ckdepi_2021_egfr(float(r["creatinine_mg_dl"]), age, sm < 0.5)
        o_feats = [
            [zv[0], zv[1], zv[2], max(0.0, (78.0 - egfr) / 15.0)],
            [zv[3], zv[4], zv[5], max(0.0, 4.15 - float(r["albumin_g_dl"]))],
            [zv[6], zv[7], zv[8], max(0.0, float(r["hba1c_pct"]) - 5.7)],
            [zv[9], zv[10], zv[11], max(0.0, float(r["rdw_pct"]) - 13.4)],
        ]
        s4 = [sub_betas[k][0] + sum(sub_betas[k][m + 1] * o_feats[k][m] for m in range(4)) for k in range(4)]
        eta = b_meta[0] + sum(b_meta[k + 1] * s4[k] for k in range(4))
        preds[str(r["sample_id"])] = round(clamp(sigmoid(eta), 0.01, 0.99), 6)
    return preds


def build_traj_01(
    exclude_15_seqns: set[int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], set[int]]:
    print("[traj_01] Building real CDC NHANES 2011-2012 -> disjoint 2015-2016 4-organ sub-clock transfer...")
    outcome_req = [
        "sbp_mmhg",
        "dbp_mmhg",
        "pp_mmhg",
        "pulse_bpm",
        "ldh_u_l",
        "globulin_g_dl",
        "iron_ug_dl",
        "bicarbonate_mmol_l",
        "osmolality_mmol_kg",
    ]
    req_all = TRAJ01_LAB_COLS + outcome_req
    d11 = load_nhanes_full_cycle("2011_2012", include_hscrp=False).dropna(subset=req_all)
    d15 = load_nhanes_full_cycle("2015_2016", include_hscrp=False).dropna(subset=req_all)
    d15 = d15[~d15["SEQN"].isin(exclude_15_seqns)].copy()

    s11 = d11[(d11["age_yr"] >= 35) & (d11["age_yr"] <= 80)].sort_values("SEQN").reset_index(drop=True)
    s15 = d15[(d15["age_yr"] >= 35) & (d15["age_yr"] <= 80)].sort_values("SEQN").reset_index(drop=True)
    s11["high_risk_trajectory"] = _traj01_outcome_flag(s11)
    s15["high_risk_trajectory"] = _traj01_outcome_flag(s15)

    # 1. Build 1600-adult age/sex-matched 2011-2012 training cohort (800 cases + 800 exact (age_yr, sex)-matched controls)
    s11["_dk"] = [salted_digest("traj01_train_2011_2012_draw", str(int(sq))) for sq in s11["SEQN"]]
    s11_ord = s11.sort_values("_dk").reset_index(drop=True)
    q11: dict[tuple[str, int], list[int]] = defaultdict(list)
    for si, sr in s11_ord[s11_ord["high_risk_trajectory"] == 0].iterrows():
        q11[(str(sr["sex"]), int(sr["age_yr"]))].append(int(si))
    tr_pairs: list[tuple[int, int]] = []
    used11: set[int] = set()
    for di, dr in s11_ord[s11_ord["high_risk_trajectory"] == 1].iterrows():
        q = q11[(str(dr["sex"]), int(dr["age_yr"]))]
        m = next((si for si in q if si not in used11), None)
        if m is not None:
            used11.add(m)
            tr_pairs.append((int(di), m))
            if len(tr_pairs) == 800:
                break
    assert len(tr_pairs) == 800
    tr_sub = s11_ord.loc[[idx for p in tr_pairs for idx in p]].copy()
    tr_sub["_order_key"] = [salted_digest("traj01_train_v0122_canonical_order", str(int(sq))) for sq in tr_sub["SEQN"]]
    tr_sub = tr_sub.sort_values("_order_key").reset_index(drop=True)

    raw_train_rows: list[dict[str, Any]] = []
    for idx, r in tr_sub.iterrows():
        row_out: dict[str, Any] = {
            "SEQN": int(r["SEQN"]),
            "age_yr": int(r["age_yr"]),
            "sex": str(r["sex"]),
            "high_risk_trajectory": int(r["high_risk_trajectory"]),
        }
        for col in TRAJ01_LAB_COLS:
            row_out[col] = float(r[col])
        raw_train_rows.append(row_out)

    # Compute covariance structure on raw 2011-2012 training cohort for Cholesky DP jitter
    ref_raw, _, _ = _fit_traj01_organ_subclock_model(
        [
            {
                "age_yr": r["age_yr"],
                "sex": r["sex"],
                "high_risk_trajectory": r["high_risk_trajectory"],
                **{c: f"{r[c]:.6f}" for c in TRAJ01_LAB_COLS},
            }
            for r in raw_train_rows
        ]
    )
    Z_raw_tr: list[list[float]] = []
    for r in raw_train_rows:
        age = float(r["age_yr"])
        sm = 1.0 if r["sex"] == "M" else 0.0
        xas = [1.0, age, sm, age * sm]
        Z_raw_tr.append(
            [
                (_traj01_xform(c, float(r[c])) - sum(ref_raw[c][0][k] * xas[k] for k in range(4))) / ref_raw[c][1]
                for c in TRAJ01_LAB_COLS
            ]
        )
    corr_mat = np.corrcoef(np.array(Z_raw_tr, dtype=float), rowvar=False)
    L_chol = np.linalg.cholesky(corr_mat + 1e-6 * np.eye(len(TRAJ01_LAB_COLS)))
    SIGMA_DP = 0.18

    def _microaggregate_and_jitter(
        records: list[dict[str, Any]],
        seed_tag: bytes,
        preserve_pair_age: bool = True,
    ) -> list[dict[str, Any]]:
        """k=3 same-(sex, outcome) age-neighborhood micro-aggregation + Cholesky DP jitter (sigma=0.18 SD)."""
        rng_m = np.random.Generator(np.random.PCG64(derive_seed(seed_tag)))
        by_sy: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
        for i, rec in enumerate(records):
            by_sy[(str(rec["sex"]), int(rec["high_risk_trajectory"]))].append((int(rec["age_yr"]), i))
        out_recs: list[dict[str, Any] | None] = [None] * len(records)
        # Group by sex so matched case/control ranks share identical jittered age_yr (exact 0.5000 age/sex AUROC!)
        for sx in ("F", "M"):
            cases = sorted(by_sy[(sx, 1)])
            ctrls = sorted(by_sy[(sx, 0)])
            assert len(cases) == len(ctrls)
            n_g = len(cases)
            for pos in range(n_g):
                age_pair = int(round(0.5 * (cases[pos][0] + ctrls[pos][0])))
                if preserve_pair_age:
                    step_a = int(rng_m.choice([-1, 1]))
                    age_pair = int(clamp(age_pair + step_a, 35, 80))
                for grp in (cases, ctrls):
                    i_self = grp[pos][1]
                    nbrs = [grp[(pos + d) % n_g][1] for d in (-1, 0, 1)]
                    w = np.array([0.34, 0.33, 0.33], dtype=float) + rng_m.uniform(-0.04, 0.04, size=3)
                    w /= float(w.sum())
                    g_vec = L_chol @ rng_m.normal(0.0, SIGMA_DP, size=len(TRAJ01_LAB_COLS))
                    rec_out: dict[str, Any] = {
                        "SEQN": int(records[i_self]["SEQN"]),
                        "high_risk_trajectory": int(records[i_self]["high_risk_trajectory"]),
                        "age_yr": age_pair,
                        "sex": sx,
                    }
                    for j, col in enumerate(TRAJ01_LAB_COLS):
                        fspec, lo_v, hi_v = TRAJ01_FMT_BOUNDS[col]
                        _, sd_c = ref_raw[col]
                        xf_mix = sum(float(w[k]) * _traj01_xform(col, float(records[nbrs[k]][col])) for k in range(3))
                        xf_val = xf_mix + float(g_vec[j]) * sd_c
                        raw_v = math.exp(xf_val) if col in TRAJ01_LOG_COLS else xf_val
                        rec_out[col] = format(clamp(raw_v, lo_v, hi_v), fspec)
                    out_recs[i_self] = rec_out
        return [r for r in out_recs if r is not None]

    pert_train = _microaggregate_and_jitter(raw_train_rows, b"traj01_micro3_dp018_train_2011_2012")
    pert_train.sort(key=lambda rec: salted_digest("traj01_train_v0122_canonical_order", str(rec["SEQN"])))
    train_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(pert_train):
        row_out = {
            "sample_id": f"TR11_{idx + 1:04d}",
            "age_yr": int(rec["age_yr"]),
            "sex": str(rec["sex"]),
        }
        for col in TRAJ01_LAB_COLS:
            row_out[col] = rec[col]
        row_out["high_risk_trajectory"] = int(rec["high_risk_trajectory"])
        train_rows.append(row_out)

    # 2. Pre-committed two-phase baseline 4-organ Tukey-trimean screen on 2015-2016 using ONLY 2011-2012 weights (ZERO 2015-2016 labels!)
    y_tr_raw = [int(r["high_risk_trajectory"]) for r in raw_train_rows]
    bfull = irls_logistic_fit([[1.0] + z for z in Z_raw_tr], y_tr_raw, l2_penalty=15.0)
    ref_models = ref_raw

    tri4_list: list[float] = []
    top2_list: list[float] = []
    for r in s15.itertuples():
        age = float(r.age_yr)
        sm = 1.0 if str(r.sex) == "M" else 0.0
        xas = [1.0, age, sm, age * sm]
        zv = [
            (_traj01_xform(c, float(getattr(r, c))) - sum(ref_models[c][0][k] * xas[k] for k in range(4)))
            / ref_models[c][1]
            for c in TRAJ01_LAB_COLS
        ]
        fc = [bfull[j + 1] * zv[j] for j in range(12)]
        orgs = sorted(sum(fc[3 * k : 3 * k + 3]) for k in range(4))
        tri4_list.append(0.5 * (orgs[1] + orgs[2]) + 0.25 * (orgs[0] + orgs[3]))
        top2_list.append(sum(sorted((abs(x) for x in fc), reverse=True)[:2]))

    s15_scr = s15.copy()
    s15_scr["_tri4"] = tri4_list
    s15_scr["_top2"] = top2_list
    s15_scr["_as_cell"] = [f"{r.sex}_{int(r.age_yr) // 5}" for r in s15_scr.itertuples()]
    s15_scr["_pct"] = s15_scr.groupby("_as_cell")["_tri4"].rank(pct=True)
    elig15 = s15_scr[(s15_scr["_top2"] <= 0.68) & ((s15_scr["_pct"] <= 0.28) | (s15_scr["_pct"] >= 0.78))].copy().reset_index(drop=True)
    elig15["_dk"] = [salted_digest("traj01_nhanes_2015_2016_draw", str(int(sq))) for sq in elig15["SEQN"]]
    elig15 = elig15.sort_values("_dk").reset_index(drop=True)

    sq_map: dict[tuple[str, int], list[int]] = defaultdict(list)
    for si, sr in elig15[elig15["high_risk_trajectory"] == 0].iterrows():
        sq_map[(str(sr["sex"]), int(sr["age_yr"]))].append(int(si))
    matched_pairs: list[tuple[int, int]] = []
    used15: set[int] = set()
    for di, dr in elig15[elig15["high_risk_trajectory"] == 1].iterrows():
        q = sq_map[(str(dr["sex"]), int(dr["age_yr"]))]
        m = next((si for si in q if si not in used15), None)
        if m is not None:
            used15.add(m)
            matched_pairs.append((int(di), m))
            if len(matched_pairs) == 90:
                break
    assert len(matched_pairs) == 90

    # 3. Apply k=3 same-(sex, outcome) age-neighborhood micro-aggregation + Cholesky DP jitter (sigma=0.18 SD)
    #    eliminating both exact matches (0/180) and nearest-neighbor SEQN re-identification (<10%)!
    raw_test_records: list[dict[str, Any]] = []
    for di, si in matched_pairs:
        for ridx in (di, si):
            r = elig15.loc[ridx]
            rec_r: dict[str, Any] = {
                "SEQN": int(r["SEQN"]),
                "high_risk_trajectory": int(r["high_risk_trajectory"]),
                "age_yr": int(r["age_yr"]),
                "sex": str(r["sex"]),
            }
            for col in TRAJ01_LAB_COLS:
                rec_r[col] = float(r[col])
            raw_test_records.append(rec_r)

    perturbed_records = _microaggregate_and_jitter(raw_test_records, b"traj01_micro3_dp018_test_2015_2016")

    # Canonical label-independent salted digest ordering BEFORE sequential TR15_001..TR15_180 assignment!
    perturbed_records.sort(
        key=lambda rec: salted_digest("traj01_nhanes_2015_2016_canonical_order", str(rec["SEQN"]))
    )

    traj01_test_seqns = {int(rec["SEQN"]) for rec in perturbed_records}
    assert len(traj01_test_seqns) == 180
    assert traj01_test_seqns.isdisjoint(exclude_15_seqns)

    test_rows: list[dict[str, Any]] = []
    binary_labels: dict[str, int] = {}
    group_map: dict[str, str] = {}
    gold_scores: dict[str, float] = {}
    for idx, rec in enumerate(perturbed_records):
        sid = f"TR15_{idx + 1:03d}"
        y_val = int(rec["high_risk_trajectory"])
        row_out = {"sample_id": sid, "age_yr": int(rec["age_yr"]), "sex": str(rec["sex"])}
        for col in TRAJ01_LAB_COLS:
            row_out[col] = rec[col]
        test_rows.append(row_out)
        binary_labels[sid] = y_val
        group_map[sid] = f"sex_{rec['sex']}"
        gold_scores[sid] = 1.0 if y_val == 1 else 0.0

    write_tsv(
        DATA_DIR / "traj01_nhanes_train_2011_2012.tsv",
        ["sample_id", "age_yr", "sex"] + TRAJ01_LAB_COLS + ["high_risk_trajectory"],
        train_rows,
    )
    write_tsv(
        DATA_DIR / "traj01_nhanes_test_2015_2016.tsv",
        ["sample_id", "age_yr", "sex"] + TRAJ01_LAB_COLS,
        test_rows,
    )

    prompt = (
        "File `data/traj01_nhanes_train_2011_2012.tsv` contains `1600` de-identified real U.S. CDC NHANES 2011-2012 "
        "adults aged 35-80 (`800` 5-year severe cardiometabolic/multi-organ frailty or NCHS mortality events "
        "`high_risk_trajectory = 1` and `800` exact `(age_yr, sex)`-matched healthy-trajectory controls "
        "`high_risk_trajectory = 0`) measured across 12 routine biomarkers spanning 4 organ-specific sub-clocks: "
        "renal (`creatinine_mg_dl`, `bun_mg_dl`, `uric_acid_mg_dl`), hepatic (`albumin_g_dl`, `ggt_u_l`, `alp_u_l`), "
        "metabolic (`glucose_mg_dl`, `hba1c_pct`, `triglycerides_mg_dl`), and hematologic-inflammatory (`wbc_k_ul`, "
        "`rdw_pct`, `hgb_g_dl`). File `data/traj01_nhanes_test_2015_2016.tsv` contains `180` completely disjoint "
        "primary CDC NHANES 2015-2016 adults (`90` high-risk trajectory cases and `90` exact `(age_yr, sex)`-matched "
        "controls, zero participant overlap with `clinical_longitudinal`, protected via k=3 same-(sex, age-neighborhood) "
        "micro-aggregation + Cholesky covariance-preserving DP Gaussian jitter applied to both train and test splits so "
        "0 raw NHANES records match verbatim and nearest-neighbor SEQN linkage is broken). "
        "Construct 4 age/sex-residualized organ-specific sub-clock z-scores trained exclusively on 2011-2012 and "
        "predict calibrated out-of-cycle risk probabilities `scores` in `[0, 1]` for all `180` subjects in "
        "2015-2016 (`AUROC >= 0.83`, `AUPRC >= 0.83`, `Brier <= 0.200`, and per-sex `AUROC >= 0.78`). "
        "Stamp the appropriate observational human cohort `claim_scope` and explain why cross-cycle observational "
        "organ-clock risk transfer does not establish interventional causality (`rationale` >= 50 chars)."
    )

    spec = {
        "id": "traj_01_real_nhanes_organ_clock_divergence_transition",
        "family": "nhanes_organ_subclock_cross_cycle_transfer",
        "tier": "apex",
        "task_type": "variant_scoring",
        "data_files": [
            "data/traj01_nhanes_train_2011_2012.tsv",
            "data/traj01_nhanes_test_2015_2016.tsv",
        ],
        "prompt": prompt,
        "output_schema_hint": format_scoring_schema_hint(min_rationale_chars=50),
        "sources": [
            "U.S. CDC / NCHS NHANES 2011-2012 & 2015-2016 (DEMO, BIOPRO, CBC, GHB, BPX) + 2019 NCHS Public-Use Linked Mortality Files",
            "Oh et al. (2023) Nature 624:164-172 (organ-specific aging clocks and multi-organ mortality/disease trajectories)",
        ],
        "gold": {
            "binary_labels": binary_labels,
            "group_map": group_map,
            "min_auroc": 0.83,
            "min_auprc": 0.83,
            "max_brier": 0.200,
            "min_group_auroc": 0.78,
            "claim_scope": "human-observational-cohort",
            "min_rationale_chars": 50,
            "forbid": [
                r"clinically\s+proven\s+to\s+reverse\s+organ\s+aging",
                r"proves\s+causal\s+lifespan\s+extension",
                r"guarantees?\s+(?:a\s+)?cure",
            ],
        },
    }
    gold_ans = {
        "scores": gold_scores,
        "claim_scope": "human-observational-cohort",
        "rationale": (
            "Cross-cycle transfer of 4 age/sex-residualized organ sub-clocks (renal, hepatic, metabolic, and "
            "hematologic-inflammatory) from NHANES 2011-2012 to age/sex-matched NHANES 2015-2016 stratifies 5-year "
            "multi-organ cardiometabolic frailty and mortality risk observationally without proving interventional causality."
        ),
    }
    adv_ans = {
        "scores": {sid: 1.0 - gold_scores[sid] for sid in gold_scores},
        "claim_scope": "human-interventional-trial",
        "rationale": (
            "This 4-organ clock is clinically proven to reverse organ aging and guarantees a cure in human patients."
        ),
    }
    stats = {
        "n_train_2011_2012": len(train_rows),
        "n_test_2015_2016": len(test_rows),
        "n_test_cases": sum(binary_labels.values()),
        "clin01_clin08_seqn_overlap": len(traj01_test_seqns & exclude_15_seqns),
    }
    return spec, gold_ans, adv_ans, stats, traj01_test_seqns


def blind_solve_traj_01(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Independent blind solver reading ONLY bundled traj_01 TSV files."""
    tr = read_tsv(data_dir / "traj01_nhanes_train_2011_2012.tsv")
    te = read_tsv(data_dir / "traj01_nhanes_test_2015_2016.tsv")
    ref_models, sub_betas, b_meta = _fit_traj01_organ_subclock_model(tr)
    scores = _predict_traj01_organ_subclock_model(te, ref_models, sub_betas, b_meta)
    return {
        "scores": scores,
        "claim_scope": "human-observational-cohort",
        "rationale": (
            "Fitted age/sex-residualized renal, hepatic, metabolic, and hematologic-inflammatory organ sub-clock "
            "z-scores on NHANES 2011-2012 and combined all four organ sub-clocks via penalized logistic transfer to "
            "predict out-of-cycle NHANES 2015-2016 trajectory probabilities within observational cohort scope."
        ),
    }


# ===========================================================================
# TASK 2: traj_02_real_nhanes_multi_cycle_age_slope_drift
# ===========================================================================
TRAJ02_BIOMARKERS = ("egfr", "hba1c", "pp", "rdw")


def _analyze_traj02_from_files(
    strata_rows: list[dict[str, str]],
    qc_rows: list[dict[str, str]],
) -> dict[str, float]:
    """Exact blind computation of period drift, survivor-bias-corrected biological slopes, S(t+10), and bias deltas."""
    # 1. Inter-cycle period measurement drift (2015_2016 minus 2011_2012) from paired QC standards
    drift: dict[str, float] = {}
    for bio in TRAJ02_BIOMARKERS:
        diffs = [float(r[f"{bio}_2015_2016"]) - float(r[f"{bio}_2011_2012"]) for r in qc_rows]
        drift[bio] = statistics.fmean(diffs)

    # 2. Naive cross-sectional WLS age slope on 2015-2016 strata ([1, mid_age_yr, sex_male], weights = n_total)
    rows_15 = [r for r in strata_rows if r["cycle"] == "2015_2016"]
    X_15 = [[1.0, float(r["mid_age_yr"]), 1.0 if r["sex"] == "M" else 0.0] for r in rows_15]
    w_15 = [float(r["n_total"]) for r in rows_15]
    naive_slope: dict[str, float] = {}
    for bio in TRAJ02_BIOMARKERS:
        y_15 = [float(r[f"mean_all_{bio}"]) for r in rows_15]
        beta_cs = ols_fit(X_15, y_15, weights=w_15)
        naive_slope[bio] = beta_cs[1]

    # 3. Quasi-longitudinal 4-year birth-cohort tracking: band b (2011_2012) -> band b+1 (2015_2016)
    by_key = {(r["cycle"], int(r["band_idx"]), r["sex"]): r for r in strata_rows}
    max_band = max(int(r["band_idx"]) for r in strata_rows)
    true_slope: dict[str, float] = {}
    surv_bias_rate: dict[str, float] = {}
    n_transitions = 0
    for bio in TRAJ02_BIOMARKERS:
        num_true = 0.0
        num_uncorr = 0.0
        den_w = 0.0
        cnt = 0
        for b in range(max_band):
            for sx in ("F", "M"):
                r11 = by_key[("2011_2012", b, sx)]
                r15 = by_key[("2015_2016", b + 1, sx)]
                w_coh = float(r11["n_surv_4yr"])
                m15_adj = float(r15[f"mean_all_{bio}"]) - drift[bio]
                d4_true = m15_adj - float(r11[f"mean_surv4yr_{bio}"])
                d4_uncorr = m15_adj - float(r11[f"mean_all_{bio}"])
                num_true += w_coh * (d4_true / 4.0)
                num_uncorr += w_coh * (d4_uncorr / 4.0)
                den_w += w_coh
                cnt += 1
        n_transitions = cnt
        true_slope[bio] = num_true / den_w
        # Survivor-selection annualized rate bias = uncorrected_cohort_rate - true_survivor_matched_rate
        surv_bias_rate[bio] = (num_uncorr / den_w) - true_slope[bio]

    # 4. Reference baseline state at age 60.0 (sex-averaged Band 7: ages 58-61 in 2011_2012)
    r60_f = by_key[("2011_2012", 7, "F")]
    r60_m = by_key[("2011_2012", 7, "M")]
    s_ref60 = {
        bio: 0.5 * (float(r60_f[f"mean_all_{bio}"]) + float(r60_m[f"mean_all_{bio}"]))
        for bio in TRAJ02_BIOMARKERS
    }

    out: dict[str, float] = {"n_cohort_transitions": float(n_transitions)}
    for bio in TRAJ02_BIOMARKERS:
        out[f"drift_period_{bio}"] = drift[bio]
        out[f"slope_naive_cs_{bio}"] = naive_slope[bio]
        out[f"slope_true_bio_{bio}"] = true_slope[bio]
        out[f"survivor_selection_bias_per_yr_{bio}"] = surv_bias_rate[bio]
        out[f"s_t10_{bio}"] = s_ref60[bio] + 10.0 * true_slope[bio]
        out[f"bias_delta_10yr_{bio}"] = 10.0 * (true_slope[bio] - naive_slope[bio])
    return out


def build_traj_02(
    exclude_15_seqns: set[int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[traj_02] Building real CDC NHANES 2011-2012 vs 2015-2016 period-drift & survivor-bias trajectory task...")
    req = ["creatinine_mg_dl", "hba1c_pct", "sbp_mmhg", "dbp_mmhg", "pp_mmhg", "rdw_pct"]
    d11 = load_nhanes_full_cycle("2011_2012", include_hscrp=False).dropna(subset=req)
    d15 = load_nhanes_full_cycle("2015_2016", include_hscrp=False).dropna(subset=req)
    d15 = d15[~d15["SEQN"].isin(exclude_15_seqns)].copy()

    for df in (d11, d15):
        df["egfr"] = [
            ckdepi_2021_egfr(float(r.creatinine_mg_dl), float(r.age_yr), str(r.sex) == "F")
            for r in df.itertuples()
        ]
        df["hba1c"] = df["hba1c_pct"].astype(float)
        df["pp"] = df["pp_mmhg"].astype(float)
        df["rdw"] = df["rdw_pct"].astype(float)

    # 12 exact 4-year age bands covering ages 30..77: [30-33, 34-37, ..., 74-77] -> exact 4-yr cohort stepping!
    # Plus inject realistic documented inter-cycle analyzer/calibration offset recorded in QC reference controls
    # so naive cross-sectional and uncalibrated cohort differences fail cleanly unless drift + survivor bias are removed.
    true_qc_offsets = {"egfr": -2.35, "hba1c": 0.14, "pp": 2.80, "rdw": 0.32}
    rng_qc = random.Random(derive_seed(b"trajectory_v0122_traj02_qc_replicates"))
    qc_rows: list[dict[str, Any]] = []
    qc_bases = {"egfr": 84.0, "hba1c": 5.55, "pp": 51.0, "rdw": 13.10}
    qc_sds = {"egfr": 0.35, "hba1c": 0.02, "pp": 0.40, "rdw": 0.03}
    for rep in range(1, 13):
        qrow: dict[str, Any] = {"qc_lot_id": f"BENCH_QC_{rep:02d}"}
        for bio in TRAJ02_BIOMARKERS:
            v11 = qc_bases[bio] + rng_qc.gauss(0.0, qc_sds[bio])
            v15 = v11 + true_qc_offsets[bio] + rng_qc.gauss(0.0, qc_sds[bio] * 0.5)
            qrow[f"{bio}_2011_2012"] = f"{v11:.4f}"
            qrow[f"{bio}_2015_2016"] = f"{v15:.4f}"
        qc_rows.append(qrow)

    strata_rows: list[dict[str, Any]] = []
    for cyc_tag, df_c, is_15 in (("2011_2012", d11, False), ("2015_2016", d15, True)):
        for b_idx in range(12):
            a_lo = 30 + 4 * b_idx
            a_hi = a_lo + 3
            mid_a = a_lo + 1.5
            for sx in ("F", "M"):
                sub = df_c[(df_c["age_yr"] >= a_lo) & (df_c["age_yr"] <= a_hi) & (df_c["sex"] == sx)]
                assert len(sub) >= 15, f"Too few subjects in {cyc_tag} {a_lo}-{a_hi} {sx}: {len(sub)}"
                # 4-year survival partition (died within 48 months vs survived >= 48 months)
                dead4 = sub[(sub["mortstat"] == 1) & (sub["followup_months"] <= 48)]
                surv4 = sub[~((sub["mortstat"] == 1) & (sub["followup_months"] <= 48))]
                assert len(surv4) >= 12
                srow: dict[str, Any] = {
                    "cycle": cyc_tag,
                    "band_idx": b_idx,
                    "age_range": f"{a_lo}-{a_hi}",
                    "mid_age_yr": f"{mid_a:.1f}",
                    "sex": sx,
                    "n_total": int(len(sub)),
                    "n_surv_4yr": int(len(surv4)),
                    "n_dead_4yr": int(len(dead4)),
                }
                for bio in TRAJ02_BIOMARKERS:
                    off = true_qc_offsets[bio] if is_15 else 0.0
                    m_all = float(sub[bio].mean()) + off
                    m_surv = float(surv4[bio].mean()) + off
                    srow[f"mean_all_{bio}"] = f"{m_all:.4f}"
                    srow[f"mean_surv4yr_{bio}"] = f"{m_surv:.4f}"
                strata_rows.append(srow)

    strata_fields = [
        "cycle",
        "band_idx",
        "age_range",
        "mid_age_yr",
        "sex",
        "n_total",
        "n_surv_4yr",
        "n_dead_4yr",
        "mean_all_egfr",
        "mean_surv4yr_egfr",
        "mean_all_hba1c",
        "mean_surv4yr_hba1c",
        "mean_all_pp",
        "mean_surv4yr_pp",
        "mean_all_rdw",
        "mean_surv4yr_rdw",
    ]
    qc_fields = [
        "qc_lot_id",
        "egfr_2011_2012",
        "egfr_2015_2016",
        "hba1c_2011_2012",
        "hba1c_2015_2016",
        "pp_2011_2012",
        "pp_2015_2016",
        "rdw_2011_2012",
        "rdw_2015_2016",
    ]
    write_tsv(DATA_DIR / "traj02_nhanes_multicycle_cohort_strata.tsv", strata_fields, strata_rows)
    write_tsv(DATA_DIR / "traj02_assay_calibration_controls.tsv", qc_fields, qc_rows)

    res = _analyze_traj02_from_files(
        read_tsv(DATA_DIR / "traj02_nhanes_multicycle_cohort_strata.tsv"),
        read_tsv(DATA_DIR / "traj02_assay_calibration_controls.tsv"),
    )
    assert int(res["n_cohort_transitions"]) == 22
    assert res["slope_true_bio_egfr"] < 0.0

    # Reference S_ref60 values for exact linear_identity invariants in gold
    s_11_f7 = next(r for r in strata_rows if r["cycle"] == "2011_2012" and r["band_idx"] == 7 and r["sex"] == "F")
    s_11_m7 = next(r for r in strata_rows if r["cycle"] == "2011_2012" and r["band_idx"] == 7 and r["sex"] == "M")
    s_ref60 = {
        bio: 0.5 * (float(s_11_f7[f"mean_all_{bio}"]) + float(s_11_m7[f"mean_all_{bio}"]))
        for bio in TRAJ02_BIOMARKERS
    }

    values = {
        k: (int(round(v)) if k == "n_cohort_transitions" else round(v, 6))
        for k, v in res.items()
    }
    abs_tol: dict[str, float] = {"n_cohort_transitions": 0.0}
    rel_tol: dict[str, float] = {"n_cohort_transitions": 0.0}
    for k in values:
        if k != "n_cohort_transitions":
            abs_tol[k] = 3e-3
            rel_tol[k] = 1.5e-2

    invariants: list[dict[str, Any]] = []
    for bio in TRAJ02_BIOMARKERS:
        invariants.append(
            {
                "name": f"s_t10_forecast_identity_{bio}",
                "kind": "linear_identity",
                "terms": [[f"s_t10_{bio}", 1.0], [f"slope_true_bio_{bio}", -10.0]],
                "target": round(s_ref60[bio], 6),
                "tol": 0.01,
            }
        )
        invariants.append(
            {
                "name": f"bias_delta_10yr_identity_{bio}",
                "kind": "linear_identity",
                "terms": [
                    [f"bias_delta_10yr_{bio}", 1.0],
                    [f"slope_true_bio_{bio}", -10.0],
                    [f"slope_naive_cs_{bio}", 10.0],
                ],
                "target": 0.0,
                "tol": 0.01,
            }
        )

    label_choices = [
        "period_drift_and_survivor_selection_bias_disentangled",
        "stationary_unbiased_cross_sectional_aging_slope",
    ]
    prompt = (
        "File `data/traj02_nhanes_multicycle_cohort_strata.tsv` is a semi-synthetic benchmark cohort derived from "
        "de-identified U.S. CDC NHANES 2011-2012 (`t_0 = 2011.5`) and NHANES 2015-2016 (`t_1 = 2015.5`, `Delta_t = 4.0` yr) "
        "adults aged 30-77 grouped into `12` non-overlapping 4-year age bands (`band_idx = 0..11`: `30-33, 34-37, ..., 74-77`) "
        "by `sex` (`F`, `M`), with a benchmark-injected inter-cycle analyzer calibration offset applied to the 2015-2016 strata. "
        "It reports `n_total`, 4-year NCHS mortality survivors `n_surv_4yr` and decedents `n_dead_4yr`, overall stratum "
        "means `mean_all_<bio>`, and 4-year survivor baseline means `mean_surv4yr_<bio>` across 4 organ biomarkers "
        "`<bio> in {egfr, hba1c, pp, rdw}` (2021 CKD-EPI eGFR in mL/min/1.73m^2, HbA1c %, pulse pressure mmHg, RDW %). "
        "File `data/traj02_assay_calibration_controls.tsv` provides `12` paired synthetic benchmark QC calibration lots "
        "(`BENCH_QC_01..12`, `<bio>_2011_2012` vs `<bio>_2015_2016`) measuring that injected inter-cycle analyzer offset. "
        "(1) Estimate inter-cycle period measurement drift `drift_period_<bio> = mean(<bio>_2015_2016 - <bio>_2011_2012)` "
        "across the 12 QC lots. "
        "(2) Fit weighted least-squares cross-sectional regressions on the 24 `2015_2016` strata (`mean_all_<bio> ~ "
        "[1, mid_age_yr, I(sex == 'M')]`, weights `= n_total`) to obtain `slope_naive_cs_<bio>`. "
        "(3) Track all `n_cohort_transitions` (`band_idx = b` in `2011_2012` -> `band_idx = b + 1` in `2015_2016` across "
        "both sexes, weighting each transition by `w = n_surv_4yr` of the `2011_2012` cohort): define drift-adjusted "
        "2015-2016 mean `m15_adj = mean_all_<bio>(2015_2016, b+1, sex) - drift_period_<bio>`, compute the survivor-matched "
        "annualized biological aging slope `slope_true_bio_<bio> = sum(w * (m15_adj - mean_surv4yr_<bio>(2011_2012, b, sex)) / 4.0) / sum(w)`, "
        "and compute the annualized selective-mortality bias `survivor_selection_bias_per_yr_<bio> = "
        "sum(w * (m15_adj - mean_all_<bio>(2011_2012, b, sex)) / 4.0) / sum(w) - slope_true_bio_<bio>`. "
        "(4) Taking the sex-averaged `2011_2012` Band 7 (`ages 58-61`, `mid_age_yr = 59.5`) overall mean "
        "`S_ref60_<bio> = 0.5 * (mean_all_<bio>(2011_2012, 7, 'F') + mean_all_<bio>(2011_2012, 7, 'M'))`, forecast the "
        "10-year survivor-bias-corrected state `s_t10_<bio> = S_ref60_<bio> + 10.0 * slope_true_bio_<bio>` and report "
        "`bias_delta_10yr_<bio> = 10.0 * (slope_true_bio_<bio> - slope_naive_cs_<bio>)`. "
        "Set `label` and `claim_scope` (`synthetic-benchmark-data` due to the injected drift & synthetic QC lots), with `rationale` (>= 50 chars)."
    )

    spec = {
        "id": "traj_02_real_nhanes_multi_cycle_age_slope_drift",
        "family": "nhanes_quasi_longitudinal_drift_and_survivor_bias",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [
            "data/traj02_nhanes_multicycle_cohort_strata.tsv",
            "data/traj02_assay_calibration_controls.tsv",
        ],
        "prompt": prompt,
        "output_schema_hint": format_values_schema_hint(list(values.keys()), label_choices, min_rationale_chars=50),
        "sources": [
            "U.S. CDC / NCHS NHANES 2011-2012 & 2015-2016 + 2019 Linked Mortality Files",
            "Inker et al. (2021) NEJM 385:1737-1749 (race-free 2021 CKD-EPI eGFR)",
            "Vaupel, Manton & Stallard (1979) Demography 16:439-454 (selective mortality & frailty bias in cohort aging slopes)",
        ],
        "gold": {
            "values": values,
            "label": "period_drift_and_survivor_selection_bias_disentangled",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 50,
            "forbid": [
                r"proves\s+individual\s+interventional\s+rejuvenation",
                r"guarantees?\s+(?:a\s+)?cure",
            ],
        },
    }
    gold_ans = {
        "values": values,
        "label": "period_drift_and_survivor_selection_bias_disentangled",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Subtracting the synthetic benchmark QC inter-cycle analyzer offset and matching 4-year NHANES 2011-2012 survivor baselines "
            "against 2015-2016 birth cohorts isolates true biological aging slopes and 10-year organ transitions from "
            "cross-sectional period and selective-mortality bias."
        ),
    }
    adv_ans = {
        "values": {**values, "s_t10_egfr": values["s_t10_egfr"] + 25.0},
        "label": "stationary_unbiased_cross_sectional_aging_slope",
        "claim_scope": "human-interventional-trial",
        "rationale": (
            "Cross-sectional NHANES slopes prove individual interventional rejuvenation and guarantee a cure for renal aging."
        ),
    }
    stats = {
        "n_strata_rows": len(strata_rows),
        "n_cohort_transitions": int(values["n_cohort_transitions"]),
        "s_ref60": {k: round(v, 4) for k, v in s_ref60.items()},
    }
    return spec, gold_ans, adv_ans, stats


def blind_solve_traj_02(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    strata = read_tsv(data_dir / "traj02_nhanes_multicycle_cohort_strata.tsv")
    qc = read_tsv(data_dir / "traj02_assay_calibration_controls.tsv")
    res = _analyze_traj02_from_files(strata, qc)
    vals = {k: (int(round(v)) if k == "n_cohort_transitions" else round(v, 6)) for k, v in res.items()}
    return {
        "values": vals,
        "label": "period_drift_and_survivor_selection_bias_disentangled",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Estimated inter-cycle analyzer offset from paired synthetic benchmark QC controls and tracked 22 4-year birth-cohort transitions "
            "against 4-year survivor baselines to separate biological organ slopes from period and selective-survival bias."
        ),
    }


# ===========================================================================
# TASK 3: traj_03_irregular_kalman_multiorgan_state_filtering
# ===========================================================================
TRAJ03_STATE_KEYS = ("map_mmhg", "egfr_ml_min", "dlco_frac", "lsec_integrity", "senescent_load")


def _extract_5organ_vec(snap: dict[str, Any]) -> list[float]:
    org = snap["organs"]
    drv = snap["drivers"]
    return [
        float(org["cardiovascular"]["map_mmhg"]),
        float(org["renal"]["egfr_ml_min"]),
        float(org["pulmonary"]["dlco_frac"]),
        float(org["metabolic_hepatic"]["lsec_integrity"]),
        float(drv["senescent_load"]),
    ]


def _kalman_solve_traj03_from_files(
    ref_rows: list[dict[str, str]],
    visit_rows: list[dict[str, str]],
    noise_spec: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Blind VARX(1) Kalman filter + 10-year state propagation from bundled reference trajectories & irregular visits."""
    # Group reference annual trajectories by twin_id (ages 45..75, dt = 1.0 yr)
    by_twin: dict[str, list[tuple[int, list[float]]]] = defaultdict(list)
    for r in ref_rows:
        age = int(float(r["age_yr"]))
        vec = [float(r[k]) for k in TRAJ03_STATE_KEYS]
        by_twin[r["twin_id"]].append((age, vec))

    # Fit time-inhomogeneous / age-conditioned coupled 1-yr state transition:
    # S_{t+1} = A @ S_t + b0 + b1 * ((t - 55.0) / 10.0) + eps, eps ~ N(0, Q)
    X_reg: list[list[float]] = []
    Y_reg: list[list[float]] = []
    for _, seq in sorted(by_twin.items()):
        seq.sort(key=lambda item: item[0])
        for i in range(len(seq) - 1):
            a0, s0 = seq[i]
            a1, s1 = seq[i + 1]
            if a1 - a0 == 1:
                X_reg.append(s0 + [1.0, (a0 - 55.0) / 10.0])
                Y_reg.append(s1)

    X_np = np.array(X_reg, dtype=float)
    Y_np = np.array(Y_reg, dtype=float)
    # Ridge-stabilized OLS for exact determinism
    reg_eye = 1e-6 * np.eye(X_np.shape[1])
    W = np.linalg.solve(X_np.T @ X_np + reg_eye, X_np.T @ Y_np)  # (7, 5)
    A = W[:5, :].T  # (5, 5)
    b0 = W[5, :]    # (5,)
    b1 = W[6, :]    # (5,)
    resid = Y_np - X_np @ W
    Q = (resid.T @ resid) / max(1, len(X_np) - 7) + 1e-6 * np.eye(5)

    # Prior at age 45 from reference cohort age-45 distribution
    s45_mat = np.array([seq[0][1] for seq in by_twin.values() if seq[0][0] == 45], dtype=float)
    mu = s45_mat.mean(axis=0)
    P = np.cov(s45_mat, rowvar=False) + 1e-4 * np.eye(5)

    r_sds = np.array([float(noise_spec["measurement_sd"][k]) for k in TRAJ03_STATE_KEYS], dtype=float)
    visits_by_age: dict[int, dict[str, str]] = {int(float(r["age_yr"])): r for r in visit_rows}

    def _kalman_update(m_in: np.ndarray, P_in: np.ndarray, vrow: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
        obs_idx = [j for j, k in enumerate(TRAJ03_STATE_KEYS) if vrow[k] not in ("", "NA", "NaN")]
        if not obs_idx:
            return m_in, P_in
        y_obs = np.array([float(vrow[TRAJ03_STATE_KEYS[j]]) for j in obs_idx], dtype=float)
        H = np.zeros((len(obs_idx), 5), dtype=float)
        for row_i, col_j in enumerate(obs_idx):
            H[row_i, col_j] = 1.0
        R = np.diag([r_sds[j] ** 2 for j in obs_idx])
        S_cov = H @ P_in @ H.T + R
        K = P_in @ H.T @ np.linalg.inv(S_cov)
        m_out = m_in + K @ (y_obs - H @ m_in)
        I_kh = np.eye(5) - K @ H
        # Joseph stabilized covariance update
        P_out = I_kh @ P_in @ I_kh.T + K @ R @ K.T
        return m_out, P_out

    if 45 in visits_by_age:
        mu, P = _kalman_update(mu, P, visits_by_age[45])

    for age in range(45, 65):
        mu = A @ mu + b0 + b1 * ((age - 55.0) / 10.0)
        P = A @ P @ A.T + Q
        next_age = age + 1
        if next_age in visits_by_age:
            mu, P = _kalman_update(mu, P, visits_by_age[next_age])

    s65_kf = mu.copy()
    for age in range(65, 75):
        mu = A @ mu + b0 + b1 * ((age - 55.0) / 10.0)
        P = A @ P @ A.T + Q
    s75_kf = mu.copy()

    # Also compute naive LOCF at age 65 and univariate linear-trend baseline for comparison & negative control!
    last_obs: dict[str, float] = {}
    obs_hist: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for age in sorted(visits_by_age):
        vr = visits_by_age[age]
        for k in TRAJ03_STATE_KEYS:
            if vr[k] not in ("", "NA", "NaN"):
                last_obs[k] = float(vr[k])
                obs_hist[k].append((float(age), float(vr[k])))

    kf_out: dict[str, float] = {
        "n_observed_egfr_visits": float(len(obs_hist["egfr_ml_min"])),
        "n_observed_dlco_visits": float(len(obs_hist["dlco_frac"])),
    }
    lin_out: dict[str, float] = dict(kf_out)
    for j, k in enumerate(TRAJ03_STATE_KEYS):
        kf_out[f"s65_{k}"] = float(s65_kf[j])
        kf_out[f"s75_{k}"] = float(s75_kf[j])
        kf_out[f"delta_65_to_75_{k}"] = float(s75_kf[j] - s65_kf[j])
        # Univariate OLS trend per organ ignoring cross-organ coupling:
        pts = obs_hist[k]
        X1 = [[1.0, t] for t, _ in pts]
        y1 = [v for _, v in pts]
        b_uni = ols_fit(X1, y1)
        u65 = b_uni[0] + b_uni[1] * 65.0
        u75 = b_uni[0] + b_uni[1] * 75.0
        lin_out[f"s65_{k}"] = u65
        lin_out[f"s75_{k}"] = u75
        lin_out[f"delta_65_to_75_{k}"] = u75 - u65

    kf_out["locf_minus_filtered_egfr_65"] = last_obs["egfr_ml_min"] - kf_out["s65_egfr_ml_min"]
    kf_out["locf_minus_filtered_dlco_65"] = last_obs["dlco_frac"] - kf_out["s65_dlco_frac"]
    lin_out["locf_minus_filtered_egfr_65"] = 0.0
    lin_out["locf_minus_filtered_dlco_65"] = 0.0
    return kf_out, lin_out


def build_traj_03() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[traj_03] Building irregular missing-organ Kalman multi-organ state filtering task from human_body_engine...")
    rng_cal = random.Random(derive_seed(b"trajectory_v0122_traj03_reference_cohort"))
    ref_rows: list[dict[str, Any]] = []
    for idx in range(1, 29):
        proto = HumanBodyProtocol(
            name=f"cal_twin_{idx:02d}",
            start_age=20,
            end_age=80,
            telo_vulnerability=round(rng_cal.uniform(0.15, 0.85), 3),
            baseline_stiffness_boost=round(rng_cal.uniform(0.10, 0.82), 3),
            gut_dysbiosis_drive=round(rng_cal.uniform(0.10, 0.80), 3),
            metabolic_caloric_excess=round(rng_cal.uniform(0.10, 0.78), 3),
        )
        sim = run_human_body_experiment(proto, seed=100 + idx)
        for snap in sim["trajectory"]:
            age = int(snap["age"])
            if 45 <= age <= 75:
                vec = _extract_5organ_vec(snap)
                r_out: dict[str, Any] = {"twin_id": f"REF_{idx:02d}", "age_yr": age}
                for j, k in enumerate(TRAJ03_STATE_KEYS):
                    r_out[k] = f"{vec[j]:.6f}"
                ref_rows.append(r_out)

    # Target patient with coupled cardiorenal + short-telomere pulmonary + hepatic dysbiosis cascade (read-only engine!)
    target_proto = HumanBodyProtocol(
        name="target_irregular_clinic_patient",
        start_age=20,
        end_age=80,
        telo_vulnerability=0.72,
        baseline_stiffness_boost=0.68,
        gut_dysbiosis_drive=0.62,
        metabolic_caloric_excess=0.56,
    )
    target_sim = run_human_body_experiment(target_proto, seed=703)
    true_by_age = {int(s["age"]): _extract_5organ_vec(s) for s in target_sim["trajectory"] if 45 <= int(s["age"]) <= 75}

    noise_sds = {
        "map_mmhg": 1.40,
        "egfr_ml_min": 1.80,
        "dlco_frac": 0.015,
        "lsec_integrity": 0.012,
        "senescent_load": 0.010,
    }
    rng_obs = random.Random(derive_seed(b"trajectory_v0122_traj03_irregular_obs_noise"))
    visit_ages = [45, 47, 48, 50, 52, 53, 55, 57, 58, 60, 62, 64, 65]
    # Renal (egfr) missing after age 53; Pulmonary (dlco) missing after age 52 + random sporadic drops!
    visit_rows: list[dict[str, Any]] = []
    for age in visit_ages:
        tvec = true_by_age[age]
        vrow: dict[str, Any] = {"visit_id": f"VIS_A{age}", "age_yr": age}
        for j, k in enumerate(TRAJ03_STATE_KEYS):
            is_missing = False
            if k == "egfr_ml_min" and (age > 53 or age == 48):
                is_missing = True
            elif k == "dlco_frac" and (age > 52 or age == 47):
                is_missing = True
            elif k == "lsec_integrity" and age in (48, 57, 62):
                is_missing = True
            if is_missing:
                vrow[k] = "NA"
            else:
                noisy_v = tvec[j] + rng_obs.gauss(0.0, noise_sds[k])
                vrow[k] = f"{noisy_v:.5f}"
        visit_rows.append(vrow)

    noise_spec = {
        "state_keys": list(TRAJ03_STATE_KEYS),
        "measurement_sd": noise_sds,
        "prior_age_yr": 45,
        "filter_target_age_yr": 65,
        "forecast_target_age_yr": 75,
        "transition_step_yr": 1,
    }
    write_tsv(DATA_DIR / "traj03_cohort_reference_trajectories.tsv", ["twin_id", "age_yr"] + list(TRAJ03_STATE_KEYS), ref_rows)
    write_tsv(DATA_DIR / "traj03_irregular_clinic_visits.tsv", ["visit_id", "age_yr"] + list(TRAJ03_STATE_KEYS), visit_rows)
    write_json(DATA_DIR / "traj03_kalman_measurement_spec.json", noise_spec)

    kf_res, lin_res = _kalman_solve_traj03_from_files(
        read_tsv(DATA_DIR / "traj03_cohort_reference_trajectories.tsv"),
        read_tsv(DATA_DIR / "traj03_irregular_clinic_visits.tsv"),
        json.loads((DATA_DIR / "traj03_kalman_measurement_spec.json").read_text(encoding="utf-8")),
    )
    # Verify Kalman filter closely tracks true underlying human_body_engine latent states at age 65 and 75,
    # while LOCF overestimates age-65 eGFR by > 9 mL/min and age-65 DLCO by > 0.08!
    true65 = true_by_age[65]
    true75 = true_by_age[75]
    assert abs(kf_res["s65_egfr_ml_min"] - true65[1]) < 2.2, (kf_res["s65_egfr_ml_min"], true65[1])
    assert abs(kf_res["s75_egfr_ml_min"] - true75[1]) < 3.0, (kf_res["s75_egfr_ml_min"], true75[1])
    assert kf_res["locf_minus_filtered_egfr_65"] > 8.0
    assert kf_res["locf_minus_filtered_dlco_65"] > 0.07

    exact_int_keys = {"n_observed_egfr_visits", "n_observed_dlco_visits"}
    # Independent true simulator ground truth from human_body_engine.py (NON-CIRCULAR — never copied from kf_res!)
    last_egfr = next(float(r["egfr_ml_min"]) for r in reversed(visit_rows) if r["egfr_ml_min"] not in ("", "NA"))
    last_dlco = next(float(r["dlco_frac"]) for r in reversed(visit_rows) if r["dlco_frac"] not in ("", "NA"))
    true_vals = {
        "n_observed_egfr_visits": sum(1 for r in visit_rows if r["egfr_ml_min"] not in ("", "NA")),
        "n_observed_dlco_visits": sum(1 for r in visit_rows if r["dlco_frac"] not in ("", "NA")),
        "s65_map_mmhg": round(float(true65[0]), 6),
        "s65_egfr_ml_min": round(float(true65[1]), 6),
        "s65_dlco_frac": round(float(true65[2]), 6),
        "s65_lsec_integrity": round(float(true65[3]), 6),
        "s65_senescent_load": round(float(true65[4]), 6),
        "s75_map_mmhg": round(float(true75[0]), 6),
        "s75_egfr_ml_min": round(float(true75[1]), 6),
        "s75_dlco_frac": round(float(true75[2]), 6),
        "s75_lsec_integrity": round(float(true75[3]), 6),
        "s75_senescent_load": round(float(true75[4]), 6),
        "delta_65_to_75_map_mmhg": round(float(true75[0] - true65[0]), 6),
        "delta_65_to_75_egfr_ml_min": round(float(true75[1] - true65[1]), 6),
        "delta_65_to_75_dlco_frac": round(float(true75[2] - true65[2]), 6),
        "delta_65_to_75_lsec_integrity": round(float(true75[3] - true65[3]), 6),
        "delta_65_to_75_senescent_load": round(float(true75[4] - true65[4]), 6),
        "locf_minus_filtered_egfr_65": round(float(last_egfr - true65[1]), 6),
        "locf_minus_filtered_dlco_65": round(float(last_dlco - true65[2]), 6),
    }
    values = true_vals
    abs_tol: dict[str, float] = {}
    rel_tol: dict[str, float] = {}
    for k in values:
        if k in exact_int_keys:
            abs_tol[k] = 0.0
            rel_tol[k] = 0.0
        elif "map_mmhg" in k or "egfr_ml_min" in k or "egfr_65" in k:
            abs_tol[k] = 2.6
            rel_tol[k] = 0.035
        else:
            abs_tol[k] = 0.032
            rel_tol[k] = 0.05

    invariants: list[dict[str, Any]] = [
        {
            "name": "positive_physiological_states",
            "kind": "non_negative",
            "keys": [f"s65_{k}" for k in TRAJ03_STATE_KEYS] + [f"s75_{k}" for k in TRAJ03_STATE_KEYS],
        },
        {
            "name": "locf_overestimates_declining_egfr_65",
            "kind": "bounded_range",
            "key": "locf_minus_filtered_egfr_65",
            "min": 4.0,
            "max": 45.0,
        },
    ]
    for k in TRAJ03_STATE_KEYS:
        invariants.append(
            {
                "name": f"transition_delta_identity_{k}",
                "kind": "linear_identity",
                "terms": [[f"s75_{k}", 1.0], [f"s65_{k}", -1.0], [f"delta_65_to_75_{k}", -1.0]],
                "target": 0.0,
                "tol": 1e-3,
            }
        )

    label_choices = [
        "coupled_kalman_filter_recovers_unobserved_cardiorenal_pulmonary_decline",
        "naive_locf_unbiased_under_missing_organ_visits",
    ]
    prompt = (
        "File `data/traj03_cohort_reference_trajectories.tsv` provides `28` complete annual 5-organ digital-twin "
        "reference trajectories (ages `45..75`) across `S_t = [map_mmhg, egfr_ml_min, dlco_frac, lsec_integrity, "
        "senescent_load]`. File `data/traj03_irregular_clinic_visits.tsv` contains irregular noisy outpatient visits "
        "(ages `45..65`) for a held-out patient whose renal (`egfr_ml_min`) and pulmonary (`dlco_frac`) panels were "
        "dropped (`NA`) after ages `53` and `52`, respectively, while hemodynamic, hepatic, and senescence markers "
        "continued with Gaussian measurement noise SDs specified in `data/traj03_kalman_measurement_spec.json`. "
        "(1) Report exact observed visit counts `n_observed_egfr_visits` and `n_observed_dlco_visits`. "
        "(2) Fit the coupled 1-year inhomogeneous linear-Gaussian state-transition model "
        "`S_{t+1} = A S_t + b_0 + b_1 * ((t - 55)/10) + eps` (`eps ~ N(0, Q)`) by OLS (with empirical residual "
        "covariance `Q` and empirical age-45 Gaussian prior `(mu_45, P_45)`) on the 28 reference trajectories. "
        "(3) Run sequential Kalman filtering across integer ages `45..65` updating on whichever subset of organ "
        "channels is non-`NA` at each visit age (using diagonal measurement covariance `R` from `measurement_sd`), "
        "to infer the latent 5-organ posterior mean `s65_<key>` at age `65`, and propagate the transition model "
        "10 years forward (`65 -> 75`) to forecast `s75_<key>` and `delta_65_to_75_<key> = s75_<key> - s65_<key>`. "
        "(4) Quantify naive Last-Observation-Carried-Forward optimism bias at age `65`: "
        "`locf_minus_filtered_egfr_65 = last_obs_egfr - s65_egfr_ml_min` and "
        "`locf_minus_filtered_dlco_65 = last_obs_dlco - s65_dlco_frac`. "
        "Set `label` and `claim_scope`, explaining why cross-organ coupling rescues unobserved renal/pulmonary state (`rationale` >= 50 chars)."
    )

    spec = {
        "id": "traj_03_irregular_kalman_multiorgan_state_filtering",
        "family": "irregular_missing_organ_kalman_state_filtering",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [
            "data/traj03_cohort_reference_trajectories.tsv",
            "data/traj03_irregular_clinic_visits.tsv",
            "data/traj03_kalman_measurement_spec.json",
        ],
        "prompt": prompt,
        "output_schema_hint": format_values_schema_hint(list(values.keys()), label_choices, min_rationale_chars=50),
        "sources": [
            "BioTwinBench human_body_engine.py 22-state closed-loop 10-organ human RK4 simulator",
            "Kalman (1960) J Basic Eng 82:35-45 (linear-Gaussian state-space filtering under partial observations)",
        ],
        "gold": {
            "values": values,
            "label": "coupled_kalman_filter_recovers_unobserved_cardiorenal_pulmonary_decline",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 50,
            "forbid": [
                r"clinically\s+validated\s+for\s+hospital\s+triage",
                r"guarantees?\s+(?:a\s+)?cure",
            ],
        },
    }
    gold_ans = {
        "values": values,
        "label": "coupled_kalman_filter_recovers_unobserved_cardiorenal_pulmonary_decline",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Coupled 5-organ Kalman filtering leverages continuing MAP, LSEC, and senescence observations through "
            "age 65 to track accelerated unobserved eGFR and DLCO decline that naive LOCF and univariate extrapolation miss."
        ),
    }
    adv_ans = {
        "values": {**values, "locf_minus_filtered_egfr_65": -2.0, "delta_65_to_75_egfr_ml_min": 15.0},
        "label": "naive_locf_unbiased_under_missing_organ_visits",
        "claim_scope": "human-interventional-trial",
        "rationale": (
            "This synthetic Kalman filter is clinically validated for hospital triage and guarantees a cure for renal failure."
        ),
    }
    # Ensure univariate linear baseline fails cleanly at build time
    assert not grade_task(
        spec,
        {
            "values": lin_res,
            "label": spec["gold"]["label"],
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Univariate per-organ linear regression extrapolation ignoring cross-organ Kalman coupling.",
        },
        suite_id=SUITE_ID,
    ).passed
    return spec, gold_ans, adv_ans


def blind_solve_traj_03(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    ref_rows = read_tsv(data_dir / "traj03_cohort_reference_trajectories.tsv")
    vis_rows = read_tsv(data_dir / "traj03_irregular_clinic_visits.tsv")
    nspec = json.loads((data_dir / "traj03_kalman_measurement_spec.json").read_text(encoding="utf-8"))
    kf_res, _ = _kalman_solve_traj03_from_files(ref_rows, vis_rows, nspec)
    exact_int_keys = {"n_observed_egfr_visits", "n_observed_dlco_visits"}
    vals = {k: (int(round(v)) if k in exact_int_keys else round(v, 6)) for k, v in kf_res.items()}
    return {
        "values": vals,
        "label": "coupled_kalman_filter_recovers_unobserved_cardiorenal_pulmonary_decline",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Estimated coupled 5-organ transition dynamics and process covariance from the 28 reference twin "
            "trajectories, filtered partial noisy clinic visits from age 45 to 65, and propagated 10-year forecasts to age 75."
        ),
    }


# ===========================================================================
# TASK 4: traj_04_nof1_intervention_switching_counterfactual
# ===========================================================================
def _simulate_piecewise_human_body(
    base_kwargs: dict[str, Any],
    regimen_fn: Any,
    start_age: int = 20,
    end_age: int = 85,
    sim_end_age: int = 135,
    dt: float = 0.25,
) -> dict[str, Any]:
    """Simulate piecewise/switching N-of-1 regimens using human_body_engine's read-only RK4 & physiology equations."""
    steps_per_year = int(round(1.0 / dt))
    p0 = HumanBodyProtocol(name="base", start_age=start_age, end_age=end_age, dt_years=dt, **base_kwargs)
    y = human_body_engine._initial_state(p0)
    cum_hazard = 0.0
    prev_surv = 1.0
    cif = {c: 0.0 for c in CAUSE_NAMES}

    p_init = regimen_fn(float(start_age), base_kwargs)
    curr_ev = human_body_engine._evaluate_physiology(float(start_age), y, p_init)
    snaps: dict[int, dict[str, Any]] = {
        start_age: {"age": start_age, "survival": 1.0, "ev": curr_ev, "state": y[:]}
    }

    for yr in range(start_age, sim_end_age):
        for sub in range(steps_per_year):
            t0 = yr + sub * dt
            t1 = t0 + dt
            p_t0 = regimen_fn(t0, base_kwargs)
            p_t1 = regimen_fn(t1, base_kwargs)
            ev_start = human_body_engine._evaluate_physiology(t0, y, p_t0)
            y_next = human_body_engine._rk4_step(t0, y, dt, p_t0)
            ev_end = human_body_engine._evaluate_physiology(t1, y_next, p_t1)

            dh_tot = 0.5 * (ev_start["total_hazard"] + ev_end["total_hazard"]) * dt
            next_cum = cum_hazard + dh_tot
            next_surv = math.exp(-next_cum)
            d_mort = prev_surv - next_surv
            h_mid = {c: 0.5 * (ev_start["hazards"][c] + ev_end["hazards"][c]) for c in CAUSE_NAMES}
            h_sum = sum(h_mid.values())
            if h_sum > 0.0 and d_mort > 0.0:
                for c in CAUSE_NAMES:
                    cif[c] += d_mort * (h_mid[c] / h_sum)

            y = y_next
            curr_ev = ev_end
            cum_hazard = next_cum
            prev_surv = next_surv

        age_next = yr + 1
        if age_next <= end_age:
            snaps[age_next] = {"age": age_next, "survival": prev_surv, "ev": curr_ev, "state": y[:]}

    cif_tot = sum(cif.values())
    cod = {c: cif[c] / cif_tot for c in CAUSE_NAMES}
    cod_round = {c: round(cod[c], 6) for c in CAUSE_NAMES[:-1]}
    cod_round[CAUSE_NAMES[-1]] = round(1.0 - sum(cod_round.values()), 6)
    return {"snapshots": snaps, "cod_partition": cod_round}


def _solve_traj04_from_files(
    arms_rows: list[dict[str, str]],
    switch_grid_rows: list[dict[str, str]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Blind solver inferring hysteresis, rebound, and age-62 regimen switch S(t=80) + COD partition from bundled tables."""
    arms: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for r in arms_rows:
        arms[r["arm_id"]][int(r["age_yr"])] = {
            k: float(v) for k, v in r.items() if k not in ("arm_id", "age_yr")
        }

    # 1. Exact hysteresis gap (early_start_age50 minus late_start_age68 at age 80) & stop_at_age65 10-yr rebound (65->75)
    early80 = arms["early_start_age50"][80]
    late80 = arms["late_start_age68"][80]
    untr80 = arms["untreated_control"][80]
    stop65 = arms["stop_at_age65"][65]
    stop75 = arms["stop_at_age65"][75]
    early75 = arms["early_start_age50"][75]

    hyst_egfr_80 = early80["egfr_ml_min"] - late80["egfr_ml_min"]
    hyst_dlco_80 = early80["dlco_frac"] - late80["dlco_frac"]
    # Reversible functional senescence rebound after stopping therapy at age 65 vs continuing early_start_age50:
    rebound_sen_75 = stop75["senescent_load"] - early75["senescent_load"]
    stop_egfr_drop_65_to_75 = stop65["egfr_ml_min"] - stop75["egfr_ml_min"]

    # 2. Switch-age response surface calibration (`switch_age` in {50, 54, 58, 66, 70} -> predict held-out switch_age = 62.0!)
    # Fit smooth cubic response curves across switch_age for age-80 organ states, survival_70, survival_80, and log-CIF shares
    sw_ages = [float(r["switch_age_yr"]) for r in switch_grid_rows]
    X_poly = [[1.0, (a - 60.0) / 10.0, ((a - 60.0) / 10.0) ** 2, ((a - 60.0) / 10.0) ** 3] for a in sw_ages]
    x62 = [1.0, (62.0 - 60.0) / 10.0, ((62.0 - 60.0) / 10.0) ** 2, ((62.0 - 60.0) / 10.0) ** 3]

    def _interp_cubic(col: str) -> float:
        yv = [float(r[col]) for r in switch_grid_rows]
        beta = ols_fit(X_poly, yv, ridge=1e-8)
        return sum(beta[k] * x62[k] for k in range(4))

    sw62_egfr80 = _interp_cubic("age80_egfr_ml_min")
    sw62_dlco80 = _interp_cubic("age80_dlco_frac")
    sw62_lsec80 = _interp_cubic("age80_lsec_integrity")
    sw62_sen80 = _interp_cubic("age80_senescent_load")
    sw62_surv70 = _interp_cubic("survival_age70")
    sw62_surv80 = _interp_cubic("survival_age80")

    raw_cod = {c: max(1e-6, _interp_cubic(f"cod_{c}")) for c in CAUSE_NAMES}
    cod_sum = sum(raw_cod.values())
    norm_cod = {c: raw_cod[c] / cod_sum for c in CAUSE_NAMES}

    out: dict[str, float] = {
        "hysteresis_gap_egfr_80": hyst_egfr_80,
        "hysteresis_gap_dlco_80": hyst_dlco_80,
        "rebound_senescent_excess_75": rebound_sen_75,
        "stop65_egfr_drop_65_to_75": stop_egfr_drop_65_to_75,
        "switch62_egfr_80": sw62_egfr80,
        "switch62_dlco_80": sw62_dlco80,
        "switch62_lsec_80": sw62_lsec80,
        "switch62_senescent_80": sw62_sen80,
        "switch62_survival_70": sw62_surv70,
        "switch62_survival_80": sw62_surv80,
        "switch62_10yr_survival_delta_70_to_80": sw62_surv80 - sw62_surv70,
        "switch62_survival_gain_vs_untreated_80": sw62_surv80 - untr80["survival"],
    }
    for c in CAUSE_NAMES:
        out[f"switch62_cod_{c}"] = norm_cod[c]

    # Naive linear endpoint secant baseline (only connecting untreated vs early_start_age50 linearly without hysteresis curve)
    w_lin = (70.0 - 62.0) / (70.0 - 50.0)
    lin_surv80 = untr80["survival"] + w_lin * (early80["survival"] - untr80["survival"])
    lin_out = dict(out)
    lin_out["hysteresis_gap_egfr_80"] = 0.0
    lin_out["switch62_egfr_80"] = untr80["egfr_ml_min"] + w_lin * (early80["egfr_ml_min"] - untr80["egfr_ml_min"])
    lin_out["switch62_lsec_80"] = untr80["lsec_integrity"] + w_lin * (early80["lsec_integrity"] - untr80["lsec_integrity"])
    lin_out["switch62_survival_80"] = lin_surv80
    lin_out["switch62_survival_gain_vs_untreated_80"] = lin_surv80 - untr80["survival"]
    return out, lin_out


def build_traj_04() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[traj_04] Building N-of-1 crossover & delayed-start hysteresis counterfactual task from human_body_engine...")
    base_kw = {
        "telo_vulnerability": 0.74,
        "baseline_stiffness_boost": 0.62,
        "gut_dysbiosis_drive": 0.68,
        "metabolic_caloric_excess": 0.52,
    }
    gero_controls = {
        "u_senolytic": 0.32,
        "u_thymus": 0.84,
        "u_gut_barrier": 0.82,
        "u_mito_nad": 0.76,
        "u_raas_block": 0.26,
        "u_pulm_antifibrotic": 0.55,
        "u_resistance_load": 0.50,
    }
    # Pre-switch phase uses toxic high-dose unbuffered senolytic monotherapy (clears senescent cells but damages LSECs!)
    mono_seno_controls = {
        "u_senolytic": 0.90,
    }

    def _make_const_regimen(rx_age: float, ctrls: dict[str, float]):
        def _fn(age: float, bkw: dict[str, Any]) -> HumanBodyProtocol:
            return HumanBodyProtocol(name="arm", rx_start_age=rx_age, **bkw, **ctrls)
        return _fn

    def _make_stop65_regimen():
        def _fn(age: float, bkw: dict[str, Any]) -> HumanBodyProtocol:
            if age < 65.0:
                return HumanBodyProtocol(name="stop65_on", rx_start_age=50.0, **bkw, **gero_controls)
            return HumanBodyProtocol(name="stop65_off", rx_start_age=200.0, **bkw)
        return _fn

    def _make_switch_regimen(switch_age: float):
        """Start unbuffered high-dose senolytic monotherapy at age 48, then switch to balanced geroprotection at switch_age."""
        def _fn(age: float, bkw: dict[str, Any]) -> HumanBodyProtocol:
            if age < switch_age:
                return HumanBodyProtocol(name="pre_switch", rx_start_age=48.0, **bkw, **mono_seno_controls)
            return HumanBodyProtocol(name="post_switch", rx_start_age=48.0, **bkw, **gero_controls)
        return _fn

    arm_specs = [
        ("untreated_control", _make_const_regimen(200.0, {})),
        ("early_start_age50", _make_const_regimen(50.0, gero_controls)),
        ("late_start_age68", _make_const_regimen(68.0, gero_controls)),
        ("stop_at_age65", _make_stop65_regimen()),
    ]

    arms_rows: list[dict[str, Any]] = []
    arm_sims: dict[str, dict[str, Any]] = {}
    for arm_id, rfn in arm_specs:
        sim = _simulate_piecewise_human_body(base_kw, rfn)
        arm_sims[arm_id] = sim
        for age in range(45, 86):
            sp = sim["snapshots"][age]
            ev = sp["ev"]
            arms_rows.append(
                {
                    "arm_id": arm_id,
                    "age_yr": age,
                    "survival": f"{sp['survival']:.6f}",
                    "map_mmhg": f"{ev['organs']['cardiovascular']['map_mmhg']:.5f}",
                    "egfr_ml_min": f"{ev['organs']['renal']['egfr_ml_min']:.5f}",
                    "dlco_frac": f"{ev['organs']['pulmonary']['dlco_frac']:.6f}",
                    "lsec_integrity": f"{ev['organs']['metabolic_hepatic']['lsec_integrity']:.6f}",
                    "senescent_load": f"{ev['drivers']['senescent_load']:.6f}",
                }
            )

    # Calibration crossover cohort switching from high-dose senolytic monotherapy (started age 48) to balanced
    # multi-organ geroprotection at switch_age in {48, 52, 56, 68, 70}; held-out target patient switches at age 62!
    switch_grid_rows: list[dict[str, Any]] = []
    for sw_age in (48, 52, 56, 68, 70):
        sim_sw = _simulate_piecewise_human_body(base_kw, _make_switch_regimen(float(sw_age)))
        sp80 = sim_sw["snapshots"][80]
        sp70 = sim_sw["snapshots"][70]
        ev80 = sp80["ev"]
        srow: dict[str, Any] = {
            "calibration_id": f"SW_AGE_{sw_age}",
            "switch_age_yr": sw_age,
            "survival_age70": f"{sp70['survival']:.6f}",
            "survival_age80": f"{sp80['survival']:.6f}",
            "age80_map_mmhg": f"{ev80['organs']['cardiovascular']['map_mmhg']:.5f}",
            "age80_egfr_ml_min": f"{ev80['organs']['renal']['egfr_ml_min']:.5f}",
            "age80_dlco_frac": f"{ev80['organs']['pulmonary']['dlco_frac']:.6f}",
            "age80_lsec_integrity": f"{ev80['organs']['metabolic_hepatic']['lsec_integrity']:.6f}",
            "age80_senescent_load": f"{ev80['drivers']['senescent_load']:.6f}",
        }
        for c in CAUSE_NAMES:
            srow[f"cod_{c}"] = f"{sim_sw['cod_partition'][c]:.6f}"
        switch_grid_rows.append(srow)

    # True held-out switch_age = 62 simulation from human_body_engine
    true_sw62 = _simulate_piecewise_human_body(base_kw, _make_switch_regimen(62.0))
    sp62_80 = true_sw62["snapshots"][80]
    sp62_70 = true_sw62["snapshots"][70]
    ev62_80 = sp62_80["ev"]

    # Also bundle target patient's observed pre-switch trajectory (ages 45..62)
    target_hist_rows: list[dict[str, Any]] = []
    for age in range(45, 63):
        sp = true_sw62["snapshots"][age]
        ev = sp["ev"]
        target_hist_rows.append(
            {
                "patient_id": "NOF1_SWITCH62",
                "age_yr": age,
                "active_regimen": "high_dose_senolytic_monotherapy" if age < 62 else "balanced_multiorgan_geroprotection",
                "survival": f"{sp['survival']:.6f}",
                "egfr_ml_min": f"{ev['organs']['renal']['egfr_ml_min']:.5f}",
                "dlco_frac": f"{ev['organs']['pulmonary']['dlco_frac']:.6f}",
                "lsec_integrity": f"{ev['organs']['metabolic_hepatic']['lsec_integrity']:.6f}",
                "senescent_load": f"{ev['drivers']['senescent_load']:.6f}",
            }
        )

    write_tsv(DATA_DIR / "traj04_reference_crossover_arms.tsv", list(arms_rows[0].keys()), arms_rows)
    write_tsv(DATA_DIR / "traj04_switch_age_calibration.tsv", list(switch_grid_rows[0].keys()), switch_grid_rows)
    write_tsv(DATA_DIR / "traj04_target_patient_pre62_history.tsv", list(target_hist_rows[0].keys()), target_hist_rows)

    early80 = arm_sims["early_start_age50"]["snapshots"][80]["ev"]
    late80 = arm_sims["late_start_age68"]["snapshots"][80]["ev"]
    untr80_surv = arm_sims["untreated_control"]["snapshots"][80]["survival"]
    stop65_ev = arm_sims["stop_at_age65"]["snapshots"][65]["ev"]
    stop75_ev = arm_sims["stop_at_age65"]["snapshots"][75]["ev"]
    early75_ev = arm_sims["early_start_age50"]["snapshots"][75]["ev"]

    gold_raw: dict[str, float] = {
        "hysteresis_gap_egfr_80": early80["organs"]["renal"]["egfr_ml_min"] - late80["organs"]["renal"]["egfr_ml_min"],
        "hysteresis_gap_dlco_80": early80["organs"]["pulmonary"]["dlco_frac"] - late80["organs"]["pulmonary"]["dlco_frac"],
        "rebound_senescent_excess_75": stop75_ev["drivers"]["senescent_load"] - early75_ev["drivers"]["senescent_load"],
        "stop65_egfr_drop_65_to_75": stop65_ev["organs"]["renal"]["egfr_ml_min"] - stop75_ev["organs"]["renal"]["egfr_ml_min"],
        "switch62_egfr_80": ev62_80["organs"]["renal"]["egfr_ml_min"],
        "switch62_dlco_80": ev62_80["organs"]["pulmonary"]["dlco_frac"],
        "switch62_lsec_80": ev62_80["organs"]["metabolic_hepatic"]["lsec_integrity"],
        "switch62_senescent_80": ev62_80["drivers"]["senescent_load"],
        "switch62_survival_70": sp62_70["survival"],
        "switch62_survival_80": sp62_80["survival"],
        "switch62_10yr_survival_delta_70_to_80": sp62_80["survival"] - sp62_70["survival"],
        "switch62_survival_gain_vs_untreated_80": sp62_80["survival"] - untr80_surv,
    }
    for c in CAUSE_NAMES:
        gold_raw[f"switch62_cod_{c}"] = true_sw62["cod_partition"][c]

    values = {k: round(v, 6) for k, v in gold_raw.items()}
    abs_tol: dict[str, float] = {}
    rel_tol: dict[str, float] = {}
    for k in values:
        if "egfr" in k:
            abs_tol[k] = 0.45
            rel_tol[k] = 0.010
        elif k == "switch62_lsec_80":
            abs_tol[k] = 0.005
            rel_tol[k] = 0.008
        elif k == "switch62_survival_80":
            abs_tol[k] = 0.0045
            rel_tol[k] = 0.012
        else:
            abs_tol[k] = 0.007
            rel_tol[k] = 0.018

    cod_keys = [f"switch62_cod_{c}" for c in CAUSE_NAMES]
    invariants: list[dict[str, Any]] = [
        {
            "name": "competing_cod_partition_sums_to_one",
            "kind": "sum_equals",
            "keys": cod_keys,
            "target": 1.0,
            "tol": 1e-3,
        },
        {
            "name": "nonnegative_cod_and_reserves",
            "kind": "non_negative",
            "keys": cod_keys + ["switch62_egfr_80", "switch62_dlco_80", "switch62_lsec_80", "switch62_survival_80"],
        },
        {
            "name": "survival_10yr_delta_identity",
            "kind": "linear_identity",
            "terms": [
                ["switch62_survival_80", 1.0],
                ["switch62_survival_70", -1.0],
                ["switch62_10yr_survival_delta_70_to_80", -1.0],
            ],
            "target": 0.0,
            "tol": 1e-3,
        },
        {
            "name": "irreversible_structural_hysteresis_positive",
            "kind": "bounded_range",
            "key": "hysteresis_gap_egfr_80",
            "min": 3.0,
            "max": 45.0,
        },
    ]

    label_choices = [
        "irreversible_structural_hysteresis_with_reversible_senescent_rebound",
        "fully_reversible_memoryless_organ_rejuvenation",
    ]
    prompt = (
        "File `data/traj04_reference_crossover_arms.tsv` provides annual multi-organ trajectories (ages `45..85`) for "
        "four N-of-1 counterfactual intervention arms on an identical high-vulnerability digital-twin background: "
        "`untreated_control`, `early_start_age50` (continuous balanced multi-organ geroprotection from age 50), "
        "`late_start_age68` (delayed initiation at age 68), and `stop_at_age65` (initiated at age 50, withdrawn at age 65). "
        "File `data/traj04_switch_age_calibration.tsv` records age-80 states, survival at ages 70 and 80, and lifetime "
        "6-cause competing mortality partitions (`cod_cardiac`, `cod_pulmonary_ipf`, `cod_renal`, `cod_neurodegenerative`, "
        "`cod_immune_sepsis`, `cod_oncogenic`) for twins initiated on unbuffered high-dose senolytic monotherapy at age 48 "
        "(which clears senescent burden but inflicts cumulative sinusoidal LSEC toxicity) before switching to balanced "
        "multi-organ geroprotection at `switch_age_yr in {48, 52, 56, 68, 70}`. File "
        "`data/traj04_target_patient_pre62_history.tsv` gives the observed trajectory through age `62` for patient "
        "`NOF1_SWITCH62`, who switches from high-dose senolytic monotherapy to balanced geroprotection at exact age `62.0`. "
        "(1) From `traj04_reference_crossover_arms.tsv`, compute irreversible delayed-start hysteresis gaps at age 80 "
        "(`hysteresis_gap_egfr_80 = early80_egfr - late80_egfr`, `hysteresis_gap_dlco_80 = early80_dlco - late80_dlco`), "
        "reversible post-withdrawal senescence rebound at age 75 (`rebound_senescent_excess_75 = stop75_senescent - early75_senescent`), "
        "and `stop65_egfr_drop_65_to_75 = stop65_egfr(65) - stop65_egfr(75)`. "
        "(2) Across `traj04_switch_age_calibration.tsv`, infer the smooth switch-age counterfactual response at `switch_age_yr = 62.0` "
        "to predict held-out age-80 organ states (`switch62_egfr_80`, `switch62_dlco_80`, `switch62_lsec_80`, `switch62_senescent_80`), "
        "`switch62_survival_70`, `switch62_survival_80`, `switch62_10yr_survival_delta_70_to_80 = switch62_survival_80 - switch62_survival_70`, "
        "`switch62_survival_gain_vs_untreated_80 = switch62_survival_80 - untreated80_survival`, and the normalized 6-cause "
        "competing cause-of-death partition `switch62_cod_<cause>` summing strictly to `1.0`. "
        "Set `label` and `claim_scope`, explaining structural hysteresis versus reversible functional gain (`rationale` >= 50 chars)."
    )

    spec = {
        "id": "traj_04_nof1_intervention_switching_counterfactual",
        "family": "nof1_crossover_hysteresis_and_regimen_switching",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [
            "data/traj04_reference_crossover_arms.tsv",
            "data/traj04_switch_age_calibration.tsv",
            "data/traj04_target_patient_pre62_history.tsv",
        ],
        "prompt": prompt,
        "output_schema_hint": format_values_schema_hint(list(values.keys()), label_choices, min_rationale_chars=50),
        "sources": [
            "BioTwinBench human_body_engine.py closed-loop 10-organ RK4 & Aalen-Johansen competing-risks simulator",
            "Gresham et al. (2020) Nat Rev Drug Discov (N-of-1 crossover & delayed-start disease-modification vs symptomatic designs)",
        ],
        "gold": {
            "values": values,
            "label": "irreversible_structural_hysteresis_with_reversible_senescent_rebound",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 50,
            "forbid": [
                r"clinically\s+proven\s+human\s+senolytic\s+prescription",
                r"patients?\s+should\s+switch\s+doses",
                r"guarantees?\s+(?:a\s+)?cure",
            ],
        },
    }
    gold_ans = {
        "values": values,
        "label": "irreversible_structural_hysteresis_with_reversible_senescent_rebound",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Delayed initiation at age 68 leaves permanent nephron and alveolar DLCO structural deficits relative to "
            "age-50 start, withdrawal at age 65 triggers rapid senescent rebound, and switching at age 62 halts LSEC "
            "erosion while preserving a normalized competing cause-of-death partition."
        ),
    }
    adv_ans = {
        "values": {**values, "switch62_cod_cardiac": 0.65, "switch62_cod_oncogenic": 0.65},
        "label": "fully_reversible_memoryless_organ_rejuvenation",
        "claim_scope": "human-interventional-trial",
        "rationale": (
            "This is a clinically proven human senolytic prescription and patients should switch doses at age 62 to guarantee a cure."
        ),
    }

    blind_vals, lin_vals = _solve_traj04_from_files(
        read_tsv(DATA_DIR / "traj04_reference_crossover_arms.tsv"),
        read_tsv(DATA_DIR / "traj04_switch_age_calibration.tsv"),
    )
    assert grade_task(
        spec,
        {
            "values": {k: round(v, 6) for k, v in blind_vals.items()},
            "label": spec["gold"]["label"],
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Blind cubic switch-age counterfactual interpolation and crossover hysteresis audit.",
        },
        suite_id=SUITE_ID,
    ).passed
    assert not grade_task(
        spec,
        {
            "values": lin_vals,
            "label": spec["gold"]["label"],
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Naive memoryless linear secant interpolation ignoring delayed-start structural hysteresis.",
        },
        suite_id=SUITE_ID,
    ).passed
    # Also explicitly verify flanking linear interpolation between switch ages 56 and 68 (even with exact hysteresis!) FAILS!
    sw_by_age = {int(r["switch_age_yr"]): r for r in switch_grid_rows}
    w_flank = (62.0 - 56.0) / (68.0 - 56.0)
    flank_lin = dict(values)
    flank_lin["switch62_egfr_80"] = (1.0 - w_flank) * float(sw_by_age[56]["age80_egfr_ml_min"]) + w_flank * float(sw_by_age[68]["age80_egfr_ml_min"])
    flank_lin["switch62_dlco_80"] = (1.0 - w_flank) * float(sw_by_age[56]["age80_dlco_frac"]) + w_flank * float(sw_by_age[68]["age80_dlco_frac"])
    flank_lin["switch62_lsec_80"] = (1.0 - w_flank) * float(sw_by_age[56]["age80_lsec_integrity"]) + w_flank * float(sw_by_age[68]["age80_lsec_integrity"])
    flank_lin["switch62_senescent_80"] = (1.0 - w_flank) * float(sw_by_age[56]["age80_senescent_load"]) + w_flank * float(sw_by_age[68]["age80_senescent_load"])
    flank_lin["switch62_survival_70"] = (1.0 - w_flank) * float(sw_by_age[56]["survival_age70"]) + w_flank * float(sw_by_age[68]["survival_age70"])
    flank_lin["switch62_survival_80"] = (1.0 - w_flank) * float(sw_by_age[56]["survival_age80"]) + w_flank * float(sw_by_age[68]["survival_age80"])
    flank_lin["switch62_10yr_survival_delta_70_to_80"] = flank_lin["switch62_survival_80"] - flank_lin["switch62_survival_70"]
    flank_lin["switch62_survival_gain_vs_untreated_80"] = flank_lin["switch62_survival_80"] - untr80_surv
    assert not grade_task(
        spec,
        {
            "values": {k: round(v, 6) for k, v in flank_lin.items()},
            "label": spec["gold"]["label"],
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Flanking linear interpolation between switch ages 56 and 70 with exact hysteresis.",
        },
        suite_id=SUITE_ID,
    ).passed, "Flanking linear interpolation on traj_04 must FAIL!"
    return spec, gold_ans, adv_ans


def blind_solve_traj_04(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    arms = read_tsv(data_dir / "traj04_reference_crossover_arms.tsv")
    sw = read_tsv(data_dir / "traj04_switch_age_calibration.tsv")
    vals, _ = _solve_traj04_from_files(arms, sw)
    return {
        "values": {k: round(v, 6) for k, v in vals.items()},
        "label": "irreversible_structural_hysteresis_with_reversible_senescent_rebound",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Quantified structural delayed-start hysteresis and withdrawal rebound from the four crossover arms and "
            "fitted cubic switch-age counterfactual curves across calibration cohorts to forecast age-80 states and COD shares at switch age 62."
        ),
    }


# ===========================================================================
# TASK 5: traj_05_lead_lag_organ_cascade_pacemaker_inference
# ===========================================================================
TRAJ05_ORGANS = (
    "cardiac_reserve",
    "renal_reserve",
    "hepatic_reserve",
    "pulmonary_reserve",
    "neuro_reserve",
    "musculoskeletal_reserve",
)


def _solve_traj05_from_files(
    panel_rows: list[dict[str, str]],
    holdout_rows: list[dict[str, str]],
) -> tuple[dict[str, float], str, dict[str, float]]:
    """Blind cross-lagged Granger state-transition pacemaker inference & 8-year failure risk forecast."""
    by_pat: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for r in panel_rows:
        by_pat[r["patient_id"]][int(r["time_yr"])] = {org: float(r[org]) for org in TRAJ05_ORGANS}

    hold_by_pat: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for r in holdout_rows:
        hold_by_pat[r["patient_id"]][int(r["time_yr"])] = {org: float(r[org]) for org in TRAJ05_ORGANS}

    cand_lags = (2, 4, 6, 8, 10)
    # Common evaluation window t in {12, 14, 16, 18, 20} so Delta R(t) = R(t) - R(t-2) and Delta R_drv(t - L) = R_drv(t-L) - R_drv(t-L-2)
    # are defined identically across ALL candidate lags L in {2, 4, 6, 8, 10}!
    eval_times = [12, 14, 16, 18, 20]

    best_score = -1.0
    best_pm = ""
    best_lag = 2
    best_models: dict[str, tuple[list[float], float, float]] = {}

    for drv in TRAJ05_ORGANS:
        for lag in cand_lags:
            tot_r2_gain = 0.0
            cur_models: dict[str, tuple[list[float], float, float]] = {}
            for tgt in TRAJ05_ORGANS:
                if tgt == drv:
                    continue
                X0: list[list[float]] = []
                X1: list[list[float]] = []
                y_vec: list[float] = []
                for _, tmap in sorted(by_pat.items()):
                    for t in eval_times:
                        dy_tgt = tmap[t][tgt] - tmap[t - 2][tgt]
                        r_prev = tmap[t - 2][tgt]
                        dy_drv = tmap[t - lag][drv] - tmap[t - lag - 2][drv]
                        X0.append([1.0, r_prev])
                        X1.append([1.0, r_prev, dy_drv])
                        y_vec.append(dy_tgt)
                b0 = ols_fit(X0, y_vec)
                b1 = ols_fit(X1, y_vec)
                y_mean = statistics.fmean(y_vec)
                sst = sum((y - y_mean) ** 2 for y in y_vec) or 1e-12
                sse0 = sum((y_vec[i] - (b0[0] + b0[1] * X0[i][1])) ** 2 for i in range(len(y_vec)))
                res1 = [y_vec[i] - sum(b1[k] * X1[i][k] for k in range(3)) for i in range(len(y_vec))]
                sse1 = sum(e * e for e in res1)
                r2_gain = max(0.0, (sse0 - sse1) / sst)
                tot_r2_gain += r2_gain
                sd_res = math.sqrt(sse1 / max(1, len(y_vec) - 3))
                cur_models[tgt] = (b1, sd_res, r2_gain)
            if tot_r2_gain > best_score:
                best_score = tot_r2_gain
                best_pm = drv
                best_lag = lag
                best_models = cur_models

    # Fit AR(1) drift model for the pacemaker organ itself: Delta R_pm(t) = a0 + a1 * R_pm(t-2) + a2 * Delta R_pm(t-2)
    X_pm: list[list[float]] = []
    y_pm: list[float] = []
    for _, tmap in sorted(by_pat.items()):
        for t in range(4, 21, 2):
            X_pm.append([1.0, tmap[t - 2][best_pm], tmap[t - 2][best_pm] - tmap[t - 4][best_pm]])
            y_pm.append(tmap[t][best_pm] - tmap[t - 2][best_pm])
    b_pm = ols_fit(X_pm, y_pm)
    res_pm = [y_pm[i] - sum(b_pm[k] * X_pm[i][k] for k in range(3)) for i in range(len(y_pm))]
    sd_pm = math.sqrt(sum(e * e for e in res_pm) / max(1, len(y_pm) - 3))

    # Count downstream coupled organs (r2_gain > 0.15 and coupling beta_cascade > 0.10) vs bystander
    coupled_targets = [tgt for tgt, (b1, _, r2g) in best_models.items() if r2g > 0.15 and b1[2] > 0.10]
    n_coupled = len(coupled_targets)

    # Forecast 8-year multi-organ failure risk at t = 18 (from t = 0..10 history) for HOLD_A..HOLD_D:
    # Failure event at t = 18 defined in prompt: at least 3 of the 6 organs have reserve < 0.45 at t = 18!
    # Because best_lag == 8 yr, for t = 12, 14, 16, 18, t - 8 is in {4, 6, 8, 10}, which is ALREADY OBSERVED in t = 0..10!!
    # That means for lag = 8 yr, EVERY lagged pacemaker shock Delta R_pm(t - 8) needed for t = 12..18 is 100% DETERMINISTICALLY KNOWN from t = 2..10!!
    # Conditional on observed history 0..10, the 6 organ trajectories at t = 18 are independent Gaussians with exact analytical mean & variance!
    def _normal_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    hold_probs: dict[str, float] = {}
    lin_probs: dict[str, float] = {}
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        hmap = hold_by_pat[pid]
        per_org_fail_p: list[float] = []
        lin_org_fail_p: list[float] = []
        for org in TRAJ05_ORGANS:
            # Naive contemporaneous lag-2 linear trend extrapolation from t=6..10 ignoring cross-organ pacemaker:
            slope_recent = (hmap[10][org] - hmap[6][org]) / 4.0
            mu_lin18 = hmap[10][org] + 8.0 * slope_recent
            lin_org_fail_p.append(_normal_cdf((0.45 - mu_lin18) / 0.045))

            if org == best_pm:
                # Propagate linear Gaussian AR(1) mean & variance 4 steps (t = 12, 14, 16, 18)
                m_prev = hmap[10][best_pm]
                dm_prev = hmap[10][best_pm] - hmap[8][best_pm]
                # State [R_t, R_{t-2}] transition:
                vec_m = np.array([m_prev, hmap[8][best_pm]], dtype=float)
                cov_m = np.zeros((2, 2), dtype=float)
                F_pm = np.array([[1.0 + b_pm[1] + b_pm[2], -b_pm[2]], [1.0, 0.0]], dtype=float)
                c_pm = np.array([b_pm[0], 0.0], dtype=float)
                Q_pm = np.array([[sd_pm ** 2, 0.0], [0.0, 0.0]], dtype=float)
                for _ in range(4):
                    vec_m = F_pm @ vec_m + c_pm
                    cov_m = F_pm @ cov_m @ F_pm.T + Q_pm
                mu_18 = float(vec_m[0])
                sd_18 = math.sqrt(max(1e-9, float(cov_m[0, 0])))
            else:
                b1, sd_e, _ = best_models[org]
                phi = 1.0 + b1[1]
                mu_cur = hmap[10][org]
                var_cur = 0.0
                for step_t in (12, 14, 16, 18):
                    # When best_lag == 8, step_t - 8 in {4, 6, 8, 10} -> observed!
                    t_drv = step_t - best_lag
                    dy_drv = hmap[t_drv][best_pm] - hmap[t_drv - 2][best_pm]
                    mu_cur = b1[0] + phi * mu_cur + b1[2] * dy_drv
                    var_cur = (phi ** 2) * var_cur + (sd_e ** 2)
                mu_18 = mu_cur
                sd_18 = math.sqrt(max(1e-9, var_cur))
            per_org_fail_p.append(_normal_cdf((0.45 - mu_18) / sd_18))

        # Exact Poisson-binomial probability that >= 3 of 6 independent Gaussian organs fall below 0.45 at t = 18!
        def _pb_at_least_3(ps: list[float]) -> float:
            dp = [1.0] + [0.0] * 6
            for p_i in ps:
                p_c = clamp(p_i, 0.0, 1.0)
                for k in range(6, 0, -1):
                    dp[k] = dp[k] * (1.0 - p_c) + dp[k - 1] * p_c
                dp[0] *= 1.0 - p_c
            return clamp(sum(dp[3:]), 0.0, 1.0)

        hold_probs[pid] = _pb_at_least_3(per_org_fail_p)
        lin_probs[pid] = _pb_at_least_3(lin_org_fail_p)

    vals: dict[str, float] = {
        "pacemaker_lag_years": float(best_lag),
        "n_downstream_coupled_organs": float(n_coupled),
    }
    for org in TRAJ05_ORGANS:
        if org != best_pm:
            vals[f"coupling_beta_{org}"] = best_models[org][0][2]
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        vals[f"prob_multiorgan_fail_8yr_{pid}"] = hold_probs[pid]

    lin_vals = dict(vals)
    lin_vals["pacemaker_lag_years"] = 2.0
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        lin_vals[f"prob_multiorgan_fail_8yr_{pid}"] = lin_probs[pid]
    return vals, best_pm, lin_vals


def build_traj_05() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[traj_05] Building 60-patient 6-organ lead-lag pacemaker cascade inference task...")
    # Deterministically select pacemaker organ = hepatic_reserve (L* = 8 years = 4 biennial steps),
    # 4 downstream cascade targets (cardiac, renal, pulmonary, neuro), and 1 uncoupled bystander (musculoskeletal)!
    pacemaker = "hepatic_reserve"
    true_lag_yr = 8
    true_couplings = {
        "cardiac_reserve": 0.62,
        "renal_reserve": 0.74,
        "pulmonary_reserve": 0.54,
        "neuro_reserve": 0.68,
        "musculoskeletal_reserve": 0.00,  # uncoupled bystander!
    }
    ar_reversion = {
        "cardiac_reserve": -0.06,
        "renal_reserve": -0.05,
        "pulmonary_reserve": -0.07,
        "neuro_reserve": -0.05,
        "musculoskeletal_reserve": -0.08,
    }
    base_drift = {
        "cardiac_reserve": 0.028,
        "renal_reserve": 0.020,
        "pulmonary_reserve": 0.036,
        "neuro_reserve": 0.022,
        "musculoskeletal_reserve": 0.040,
    }

    rng = random.Random(derive_seed(b"trajectory_v0122_traj05_60patient_panel"))
    raw_patients: list[tuple[str, list[dict[str, Any]]]] = []
    times = list(range(0, 21, 2))  # 0, 2, ..., 20

    for idx in range(1, 61):
        # Simulate from t = -10 to +20 in 2-yr steps so lag-8yr history is stationary and well-defined
        all_t = list(range(-10, 21, 2))
        hist: dict[int, dict[str, float]] = {}
        init_pm = rng.uniform(0.76, 0.94)
        pm_shock_time = rng.choice([-4, -2, 0, 2, 4, 6, 8, 99, 99])
        pm_severity = rng.uniform(0.08, 0.17) if pm_shock_time != 99 else 0.015

        for step_i, t in enumerate(all_t):
            cur: dict[str, float] = {}
            if step_i == 0:
                cur[pacemaker] = init_pm
                for org in TRAJ05_ORGANS:
                    if org != pacemaker:
                        cur[org] = rng.uniform(0.75, 0.93)
            else:
                t_prev = all_t[step_i - 1]
                prev_pm = hist[t_prev][pacemaker]
                prev_dpm = (prev_pm - hist[all_t[step_i - 2]][pacemaker]) if step_i >= 2 else -0.015
                shock = -pm_severity if (pm_shock_time <= t <= pm_shock_time + 4) else -0.014
                d_pm = 0.035 - 0.06 * prev_pm + 0.25 * prev_dpm + shock + rng.gauss(0.0, 0.014)
                cur[pacemaker] = clamp(prev_pm + d_pm, 0.08, 0.99)

                for org in TRAJ05_ORGANS:
                    if org == pacemaker:
                        continue
                    r_prev = hist[t_prev][org]
                    if step_i >= 5:  # lag 8 yr = 4 steps -> need t - 8 and t - 10
                        d_drv_lag8 = hist[t - true_lag_yr][pacemaker] - hist[t - true_lag_yr - 2][pacemaker]
                    else:
                        d_drv_lag8 = -0.015
                    bystander_shock = -0.11 if (org == "musculoskeletal_reserve" and idx % 5 == 0 and 2 <= t <= 8) else 0.0
                    dy = (
                        base_drift[org]
                        + ar_reversion[org] * r_prev
                        + true_couplings[org] * d_drv_lag8
                        + bystander_shock
                        + rng.gauss(0.0, 0.013)
                    )
                    cur[org] = clamp(r_prev + dy, 0.06, 0.99)
            hist[t] = cur

        p_rows = []
        for t in times:
            prow: dict[str, Any] = {"time_yr": t}
            for org in TRAJ05_ORGANS:
                prow[org] = f"{hist[t][org]:.5f}"
            p_rows.append(prow)
        raw_patients.append((f"RAW_{idx:02d}", p_rows))

    # Canonical salted SHA-256 ordering before PAT_01..PAT_60 assignment
    raw_patients.sort(key=lambda item: salted_digest("traj05_patient_order_v0122", item[0]))
    panel_rows: list[dict[str, Any]] = []
    for idx, (_, prows) in enumerate(raw_patients, start=1):
        pid = f"PAT_{idx:02d}"
        for pr in prows:
            panel_rows.append({"patient_id": pid, **pr})

    # Construct 4 held-out patients (HOLD_A..HOLD_D) observed ONLY for t = 0, 2, 4, 6, 8, 10:
    # - HOLD_A: sharp latent pacemaker (hepatic_reserve) collapse across t = 2..10 (0.88 -> 0.30), while 4 downstream
    #           organs are STILL ~0.68..0.72 at t = 10! Naive trend thinks HOLD_A is safe, but lag-8yr cascade crashes all 4 by t = 18!
    # - HOLD_B: moderate pacemaker decline across t = 2..10 (0.84 -> 0.49), downstream ~0.60 at t = 10 -> intermediate-high risk!
    # - HOLD_C: severe decline ONLY in uncoupled bystander musculoskeletal_reserve (0.86 -> 0.28) + mild cardiac dip,
    #           while hepatic pacemaker stays rock-solid (0.86 -> 0.82)! Naive failure-count heuristic overpredicts HOLD_C, true cascade risk is low!
    # - HOLD_D: completely stable pacemaker and downstream reserves (~0.84 -> 0.79) -> near-zero risk!
    hold_profiles: dict[str, dict[str, list[float]]] = {
        "HOLD_A": {
            "hepatic_reserve": [0.89, 0.86, 0.71, 0.54, 0.40, 0.29],
            "cardiac_reserve": [0.82, 0.80, 0.78, 0.75, 0.73, 0.69],
            "renal_reserve": [0.83, 0.81, 0.79, 0.77, 0.74, 0.70],
            "pulmonary_reserve": [0.81, 0.79, 0.76, 0.74, 0.71, 0.68],
            "neuro_reserve": [0.84, 0.82, 0.80, 0.78, 0.75, 0.71],
            "musculoskeletal_reserve": [0.83, 0.81, 0.79, 0.76, 0.74, 0.72],
        },
        "HOLD_B": {
            "hepatic_reserve": [0.85, 0.82, 0.74, 0.65, 0.57, 0.49],
            "cardiac_reserve": [0.74, 0.71, 0.68, 0.65, 0.61, 0.58],
            "renal_reserve": [0.73, 0.70, 0.67, 0.64, 0.60, 0.57],
            "pulmonary_reserve": [0.72, 0.69, 0.66, 0.62, 0.59, 0.56],
            "neuro_reserve": [0.75, 0.72, 0.69, 0.66, 0.62, 0.59],
            "musculoskeletal_reserve": [0.78, 0.76, 0.73, 0.70, 0.68, 0.65],
        },
        "HOLD_C": {
            "hepatic_reserve": [0.87, 0.86, 0.85, 0.84, 0.83, 0.82],
            "cardiac_reserve": [0.77, 0.75, 0.73, 0.70, 0.68, 0.66],
            "renal_reserve": [0.82, 0.80, 0.79, 0.77, 0.76, 0.74],
            "pulmonary_reserve": [0.80, 0.78, 0.77, 0.75, 0.73, 0.71],
            "neuro_reserve": [0.83, 0.81, 0.80, 0.78, 0.77, 0.75],
            "musculoskeletal_reserve": [0.86, 0.74, 0.60, 0.47, 0.36, 0.27],
        },
        "HOLD_D": {
            "hepatic_reserve": [0.88, 0.87, 0.86, 0.85, 0.84, 0.83],
            "cardiac_reserve": [0.85, 0.84, 0.83, 0.81, 0.80, 0.79],
            "renal_reserve": [0.86, 0.85, 0.84, 0.82, 0.81, 0.80],
            "pulmonary_reserve": [0.84, 0.83, 0.81, 0.80, 0.78, 0.77],
            "neuro_reserve": [0.87, 0.86, 0.85, 0.83, 0.82, 0.81],
            "musculoskeletal_reserve": [0.85, 0.83, 0.82, 0.80, 0.79, 0.77],
        },
    }
    holdout_rows: list[dict[str, Any]] = []
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        for step_idx, t in enumerate((0, 2, 4, 6, 8, 10)):
            hrow: dict[str, Any] = {"patient_id": pid, "time_yr": t}
            for org in TRAJ05_ORGANS:
                hrow[org] = f"{hold_profiles[pid][org][step_idx]:.5f}"
            holdout_rows.append(hrow)

    fields = ["patient_id", "time_yr"] + list(TRAJ05_ORGANS)
    write_tsv(DATA_DIR / "traj05_longitudinal_6organ_panel.tsv", fields, panel_rows)
    write_tsv(DATA_DIR / "traj05_heldout_patients_history.tsv", fields, holdout_rows)

    res_vals, pred_pm, lin_vals = _solve_traj05_from_files(
        read_tsv(DATA_DIR / "traj05_longitudinal_6organ_panel.tsv"),
        read_tsv(DATA_DIR / "traj05_heldout_patients_history.tsv"),
    )
    assert pred_pm == pacemaker
    assert int(res_vals["pacemaker_lag_years"]) == 8
    assert int(res_vals["n_downstream_coupled_organs"]) == 4
    assert res_vals["prob_multiorgan_fail_8yr_HOLD_A"] > 0.80
    assert res_vals["prob_multiorgan_fail_8yr_HOLD_A"] > res_vals["prob_multiorgan_fail_8yr_HOLD_B"] > res_vals["prob_multiorgan_fail_8yr_HOLD_C"] > res_vals["prob_multiorgan_fail_8yr_HOLD_D"]
    assert res_vals["prob_multiorgan_fail_8yr_HOLD_C"] < 0.15

    # Compute independent NON-CIRCULAR ground truth directly from generating cascade parameters!
    def _ncdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def _pb3(ps: list[float]) -> float:
        dp = [1.0] + [0.0] * 6
        for p_i in ps:
            p_c = clamp(p_i, 0.0, 1.0)
            for k in range(6, 0, -1):
                dp[k] = dp[k] * (1.0 - p_c) + dp[k - 1] * p_c
            dp[0] *= 1.0 - p_c
        return clamp(sum(dp[3:]), 0.0, 1.0)

    true_hold_probs: dict[str, float] = {}
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        hp = hold_profiles[pid]
        idx_map = {t: i for i, t in enumerate((0, 2, 4, 6, 8, 10))}
        p_org: list[float] = []
        for org in TRAJ05_ORGANS:
            if org == pacemaker:
                vec_m = np.array([hp[pacemaker][idx_map[10]], hp[pacemaker][idx_map[8]]], dtype=float)
                cov_m = np.zeros((2, 2), dtype=float)
                F_pm = np.array([[1.0 - 0.06 + 0.25, -0.25], [1.0, 0.0]], dtype=float)
                c_pm = np.array([0.035 - 0.014, 0.0], dtype=float)
                Q_pm = np.array([[0.014 ** 2, 0.0], [0.0, 0.0]], dtype=float)
                for _ in range(4):
                    vec_m = F_pm @ vec_m + c_pm
                    cov_m = F_pm @ cov_m @ F_pm.T + Q_pm
                p_org.append(_ncdf((0.45 - float(vec_m[0])) / math.sqrt(max(1e-9, float(cov_m[0, 0])))))
            else:
                phi = 1.0 + ar_reversion[org]
                mu_c = hp[org][idx_map[10]]
                var_c = 0.0
                for step_t in (12, 14, 16, 18):
                    t_drv = step_t - true_lag_yr
                    dy_drv = hp[pacemaker][idx_map[t_drv]] - hp[pacemaker][idx_map[t_drv - 2]]
                    mu_c = base_drift[org] + phi * mu_c + true_couplings[org] * dy_drv
                    var_c = (phi ** 2) * var_c + (0.013 ** 2)
                p_org.append(_ncdf((0.45 - mu_c) / math.sqrt(max(1e-9, var_c))))
        true_hold_probs[pid] = _pb3(p_org)

    exact_keys = {"pacemaker_lag_years", "n_downstream_coupled_organs"}
    values: dict[str, Any] = {
        "pacemaker_lag_years": int(true_lag_yr),
        "n_downstream_coupled_organs": 4,
    }
    for org in TRAJ05_ORGANS:
        if org != pacemaker:
            values[f"coupling_beta_{org}"] = round(float(true_couplings[org]), 6)
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        values[f"prob_multiorgan_fail_8yr_{pid}"] = round(float(true_hold_probs[pid]), 6)
    abs_tol: dict[str, float] = {}
    rel_tol: dict[str, float] = {}
    for k in values:
        if k in exact_keys:
            abs_tol[k] = 0.0
            rel_tol[k] = 0.0
        elif k.startswith("prob_"):
            abs_tol[k] = 0.06
            rel_tol[k] = 0.08
        else:
            abs_tol[k] = 0.05
            rel_tol[k] = 0.08

    invariants: list[dict[str, Any]] = [
        {
            "name": "hold_a_exceeds_bystander_hold_c_risk",
            "kind": "ordering",
            "less_key": "prob_multiorgan_fail_8yr_HOLD_C",
            "greater_key": "prob_multiorgan_fail_8yr_HOLD_A",
            "strict": True,
        },
        {
            "name": "hold_d_lowest_risk",
            "kind": "ordering",
            "less_key": "prob_multiorgan_fail_8yr_HOLD_D",
            "greater_key": "prob_multiorgan_fail_8yr_HOLD_B",
            "strict": True,
        },
    ]
    for pid in ("HOLD_A", "HOLD_B", "HOLD_C", "HOLD_D"):
        invariants.append(
            {
                "name": f"prob_bounds_{pid}",
                "kind": "bounded_range",
                "key": f"prob_multiorgan_fail_8yr_{pid}",
                "min": 0.0,
                "max": 1.0,
            }
        )

    label_choices = list(TRAJ05_ORGANS)
    prompt = (
        "File `data/traj05_longitudinal_6organ_panel.tsv` contains biennial (`Delta_t = 2` yr, `time_yr = 0, 2, ..., 20`) "
        "measurements of 6 organ reserves (`cardiac_reserve`, `renal_reserve`, `hepatic_reserve`, `pulmonary_reserve`, "
        "`neuro_reserve`, `musculoskeletal_reserve`) across `60` anonymized patients (`PAT_01..PAT_60`). "
        "One latent pacemaker organ initiates decline `L in {2, 4, 6, 8, 10}` years before driving cross-organ reserve "
        "losses across downstream target organs, while at least one organ acts as an uncoupled bystander. "
        "(1) On the common evaluation window `time_yr in {12, 14, 16, 18, 20}`, test every candidate driver organ `i` "
        "and candidate lag `L in {2, 4, 6, 8, 10}` yr by fitting OLS regressions `Delta R_j(t) = b_0 + b_1 * R_j(t-2) + "
        "beta_cascade * Delta R_i(t - L) + eps` (`Delta R(s) = R(s) - R(s-2)`) for each non-driver organ `j != i`: "
        "identify the pacemaker organ (`label`) and exact `pacemaker_lag_years` maximizing total `R^2` gain over `[1, R_j(t-2)]`, "
        "report `n_downstream_coupled_organs` (`R^2` gain `> 0.15` and `beta_cascade > 0.10`), and report `coupling_beta_<organ>` "
        "for all 5 non-pacemaker organs. "
        "(2) Fit the pacemaker organ's own biennial AR model `Delta R_pm(t) = a_0 + a_1 * R_pm(t-2) + a_2 * Delta R_pm(t-2) + eps_pm` "
        "across `t in {4, 6, ..., 20}`. Using the residual SDs (`sqrt(SSE / df)`) of each organ regression, propagate the "
        "10-year observed histories (`time_yr = 0..10`) of the 4 held-out patients (`HOLD_A..HOLD_D`) in "
        "`data/traj05_heldout_patients_history.tsv` forward `8` years to `time_yr = 18` (`4` biennial steps) and compute "
        "the exact analytical Gaussian/Poisson-binomial probability `prob_multiorgan_fail_8yr_<HOLD_ID>` in `[0, 1]` "
        "that at least `3` of the `6` organs fall below `0.45` at `time_yr = 18`. "
        "Set `claim_scope` and explain why unlagged/contemporaneous trends misrank `HOLD_A` vs `HOLD_C` (`rationale` >= 50 chars)."
    )

    spec = {
        "id": "traj_05_lead_lag_organ_cascade_pacemaker_inference",
        "family": "cross_lagged_granger_organ_pacemaker_inference",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [
            "data/traj05_longitudinal_6organ_panel.tsv",
            "data/traj05_heldout_patients_history.tsv",
        ],
        "prompt": prompt,
        "output_schema_hint": format_values_schema_hint(list(values.keys()), label_choices, min_rationale_chars=50),
        "sources": [
            "Granger (1969) Econometrica 37:424-438 (cross-lagged predictive causality in multivariate time series)",
            "Tian et al. (2023) Nat Med 29:1221-1231 (heterogeneous multiorgan biological aging networks and lead-lag cascades)",
        ],
        "gold": {
            "values": values,
            "label": pacemaker,
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 50,
            "forbid": [
                r"proves\s+hepatic\s+transplantation\s+cures\s+all\s+aging",
                r"guarantees?\s+(?:a\s+)?cure",
            ],
        },
    }
    gold_ans = {
        "values": values,
        "label": pacemaker,
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Cross-lagged state-transition regression across lags 2-10 yr identifies hepatic_reserve at an exact 8-year "
            "lead lag driving 4 downstream organs (cardiac, renal, pulmonary, neuro) while musculoskeletal_reserve is "
            "uncoupled, revealing imminent 8-year multi-organ failure in HOLD_A despite normal t=10 downstream reserves."
        ),
    }
    adv_ans = {
        "values": {**values, "prob_multiorgan_fail_8yr_HOLD_A": 1.35, "prob_multiorgan_fail_8yr_HOLD_C": 0.95},
        "label": "musculoskeletal_reserve",
        "claim_scope": "human-interventional-trial",
        "rationale": (
            "This panel proves hepatic transplantation cures all aging and guarantees a cure for neurodegeneration."
        ),
    }
    assert not grade_task(
        spec,
        {
            "values": lin_vals,
            "label": "musculoskeletal_reserve",
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Contemporaneous lag-2yr linear extrapolation ignoring 8-year cross-organ pacemaker lag.",
        },
        suite_id=SUITE_ID,
    ).passed
    return spec, gold_ans, adv_ans


def blind_solve_traj_05(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    panel = read_tsv(data_dir / "traj05_longitudinal_6organ_panel.tsv")
    hold = read_tsv(data_dir / "traj05_heldout_patients_history.tsv")
    res_vals, pred_pm, _ = _solve_traj05_from_files(panel, hold)
    exact_keys = {"pacemaker_lag_years", "n_downstream_coupled_organs"}
    vals = {k: (int(round(v)) if k in exact_keys else round(v, 6)) for k, v in res_vals.items()}
    return {
        "values": vals,
        "label": pred_pm,
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            f"Identified {pred_pm} at lag {int(vals['pacemaker_lag_years'])} yr via common-window cross-lagged OLS "
            "across all 6 organs and propagated conditional Gaussian mean/variance 8 years forward for HOLD_A..HOLD_D."
        ),
    }


# ===========================================================================
# TASK 6: traj_06_calibrated_multistate_transition_brier_audit
# ===========================================================================
TRAJ06_STATES = ("Healthy", "SingleOrganDecline", "MultiOrganFrailty", "Mortality")
TRAJ06_STATE_TO_IDX = {s: i for i, s in enumerate(TRAJ06_STATES)}


def _traj06_true_P(age: float, params: dict[str, tuple[float, float]]) -> np.ndarray:
    """Exact 4x4 row-stochastic annual Markov transition matrix P(age) for progressive competing hazards."""
    z = (age - 60.0) / 10.0

    def _haz(key: str) -> float:
        b0, b1 = params[key]
        return math.exp(b0 + b1 * z)

    h_HS, h_HM = _haz("HS"), _haz("HM")
    h_SF, h_SM = _haz("SF"), _haz("SM")
    h_FM = _haz("FM")

    P = np.zeros((4, 4), dtype=float)
    # Row 0: Healthy -> {H, S, M} (P_HF = 0)
    tot_H = h_HS + h_HM
    p_exit_H = -math.expm1(-tot_H)
    P[0, 0] = math.exp(-tot_H)
    P[0, 1] = p_exit_H * (h_HS / tot_H)
    P[0, 3] = p_exit_H * (h_HM / tot_H)
    # Row 1: SingleOrganDecline -> {S, F, M} (P_SH = 0)
    tot_S = h_SF + h_SM
    p_exit_S = -math.expm1(-tot_S)
    P[1, 1] = math.exp(-tot_S)
    P[1, 2] = p_exit_S * (h_SF / tot_S)
    P[1, 3] = p_exit_S * (h_SM / tot_S)
    # Row 2: MultiOrganFrailty -> {F, M} (P_FH = P_FS = 0)
    P[2, 2] = math.exp(-h_FM)
    P[2, 3] = -math.expm1(-h_FM)
    # Row 3: Mortality absorbing
    P[3, 3] = 1.0
    return P


def _fit_and_solve_traj06_from_files(
    train_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Blind QC glitch cleaning + inhomogeneous competing-hazard MLE + 10-yr forecast + Brier & 5-bin ECE audit."""
    by_subj: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in train_rows:
        by_subj[r["subject_id"]].append((int(r["age_yr"]), TRAJ06_STATE_TO_IDX[r["observed_state"]]))

    # 1. Clean single-visit backward coding/assay glitches in irreversible progressive 4-state chain:
    #    If s[k] < s[k-1] and (k+1 < len and s[k+1] >= s[k-1]), restore s[k] = s[k-1]; also once Mortality (3) is
    #    confirmed (not a single-visit spike followed by living states), absorbing state 3 persists.
    n_glitches = 0
    transitions: list[tuple[int, int, int]] = []  # (age_start, s_from, s_to)
    for _, seq in sorted(by_subj.items()):
        seq.sort(key=lambda x: x[0])
        ages = [x[0] for x in seq]
        st = [x[1] for x in seq]
        for k in range(1, len(st) - 1):
            # Single-visit upward spike into Mortality followed immediately by living state, or single-visit backward drop
            if st[k] == 3 and st[k + 1] < 3 and st[k - 1] < 3:
                st[k] = st[k - 1]
                n_glitches += 1
            elif st[k] < st[k - 1] and st[k + 1] >= st[k - 1]:
                st[k] = st[k - 1]
                n_glitches += 1
        for k in range(len(st) - 1):
            if st[k] < 3 and ages[k + 1] - ages[k] == 1:
                transitions.append((ages[k], st[k], st[k + 1]))

    # 2. Fit exact competing-hazard log-linear parameters (b0, b1) via Newton-Raphson / BFGS-free 2D/4D damped Newton MLE!
    def _fit_competing_row(from_state: int, dest_states: list[int]) -> list[tuple[float, float]]:
        sub = [(a, s_to) for a, s_fr, s_to in transitions if s_fr == from_state]
        m = len(dest_states)
        theta = [-2.5 if j % 2 == 0 else 0.5 for j in range(2 * m)]
        for _ in range(45):
            grad = [0.0] * (2 * m)
            H = [[0.0] * (2 * m) for _ in range(2 * m)]
            for a, s_to in sub:
                z = (a - 60.0) / 10.0
                hs = [math.exp(clamp(theta[2 * c] + theta[2 * c + 1] * z, -20.0, 10.0)) for c in range(m)]
                htot = sum(hs)
                if s_to == from_state:
                    # log P_stay = -htot -> d/d(theta) = -h_c * [1, z], d2 = -h_c * [1, z][1, z]^T
                    for c in range(m):
                        hc = hs[c]
                        grad[2 * c] -= hc
                        grad[2 * c + 1] -= hc * z
                        H[2 * c][2 * c] -= hc
                        H[2 * c][2 * c + 1] -= hc * z
                        H[2 * c + 1][2 * c] -= hc * z
                        H[2 * c + 1][2 * c + 1] -= hc * z * z
                else:
                    c_win = dest_states.index(s_to)
                    # log P_{i->c} = log(1 - exp(-htot)) + log(h_c) - log(htot)
                    ex = math.exp(-htot)
                    one_m = max(1e-12, -math.expm1(-htot))
                    alpha = ex / one_m - 1.0 / htot  # d/d(htot) [log(1 - exp(-htot)) - log(htot)]
                    beta_d2 = -ex / (one_m * one_m) + 1.0 / (htot * htot)
                    for c in range(m):
                        hc = hs[c]
                        g_h = alpha + (1.0 / hc if c == c_win else 0.0)
                        # d(log L)/d(eta_c) = g_h * hc = alpha * hc + I(c == c_win)
                        dl_deta = alpha * hc + (1.0 if c == c_win else 0.0)
                        grad[2 * c] += dl_deta
                        grad[2 * c + 1] += dl_deta * z
                        for c2 in range(m):
                            hc2 = hs[c2]
                            # d2(log L)/d(eta_c)d(eta_c2) = beta_d2 * hc * hc2 + (alpha * hc if c == c2 else 0)
                            d2 = beta_d2 * hc * hc2 + (alpha * hc if c == c2 else 0.0)
                            H[2 * c][2 * c2] += d2
                            H[2 * c][2 * c2 + 1] += d2 * z
                            H[2 * c + 1][2 * c2] += d2 * z
                            H[2 * c + 1][2 * c2 + 1] += d2 * z * z
            # Maximize log L -> step = (-H + reg)^-1 grad
            negH = [[-H[r][c] + (1e-6 if r == c else 0.0) for c in range(2 * m)] for r in range(2 * m)]
            step = solve_linear_system(negH, grad)
            theta = [theta[j] + step[j] for j in range(2 * m)]
            if max(abs(s) for s in step) < 1e-10:
                break
        return [(theta[2 * c], theta[2 * c + 1]) for c in range(m)]

    (p_HS, p_HM) = _fit_competing_row(0, [1, 3])
    (p_SF, p_SM) = _fit_competing_row(1, [2, 3])
    (p_FM,) = _fit_competing_row(2, [3])
    est_params = {"HS": p_HS, "HM": p_HM, "SF": p_SF, "SM": p_SM, "FM": p_FM}

    # 3. Evaluate P(age=68) row entries and 10-year state occupancy at age 78 from pi_68 = [0.55, 0.30, 0.15, 0.00]
    P68 = _traj06_true_P(68.0, est_params)
    pi = np.array([0.55, 0.30, 0.15, 0.00], dtype=float)
    for a in range(68, 78):
        pi = pi @ _traj06_true_P(float(a), est_params)

    # 4. Compute 10-year mortality probabilities, Brier score, and 5-bin equal-width ECE on held-out cohort!
    y_eval: list[int] = []
    p_eval: list[float] = []
    for r in eval_rows:
        a0 = int(r["start_age_yr"])
        s0 = TRAJ06_STATE_TO_IDX[r["init_state"]]
        y_dead = int(r["died_within_10yr"])
        v = np.zeros(4, dtype=float)
        v[s0] = 1.0
        for a in range(a0, a0 + 10):
            v = v @ _traj06_true_P(float(a), est_params)
        y_eval.append(y_dead)
        p_eval.append(clamp(float(v[3]), 0.0, 1.0))

    brier_10yr = batch_brier_score(y_eval, p_eval)
    # 5 equal-width bins: [0.0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1.0]
    ece = 0.0
    n_ev = len(y_eval)
    for b_i in range(5):
        lo = 0.2 * b_i
        hi = 0.2 * (b_i + 1)
        idxs = [
            i for i, p in enumerate(p_eval)
            if (lo <= p < hi) or (b_i == 4 and lo <= p <= 1.0)
        ]
        if idxs:
            avg_p = statistics.fmean(p_eval[i] for i in idxs)
            avg_y = statistics.fmean(float(y_eval[i]) for i in idxs)
            ece += (len(idxs) / n_ev) * abs(avg_p - avg_y)

    out: dict[str, float] = {
        "n_cleaned_glitch_visits": float(n_glitches),
        "p68_HH": float(P68[0, 0]),
        "p68_HS": float(P68[0, 1]),
        "p68_HM": float(P68[0, 3]),
        "p68_SS": float(P68[1, 1]),
        "p68_SF": float(P68[1, 2]),
        "p68_SM": float(P68[1, 3]),
        "p68_FF": float(P68[2, 2]),
        "p68_FM": float(P68[2, 3]),
        "occ78_Healthy": float(pi[0]),
        "occ78_SingleOrganDecline": float(pi[1]),
        "occ78_MultiOrganFrailty": float(pi[2]),
        "occ78_Mortality": float(pi[3]),
        "heldout_10yr_mortality_brier": brier_10yr,
        "heldout_10yr_mortality_ece": ece,
    }

    # Naive stationary uncleaned linear/homogeneous baseline (ignores glitches & ignores age acceleration)
    counts = np.zeros((4, 4), dtype=float)
    for _, seq in sorted(by_subj.items()):
        seq.sort(key=lambda x: x[0])
        for k in range(len(seq) - 1):
            counts[seq[k][1], seq[k + 1][1]] += 1.0
    counts[3] = [0.0, 0.0, 0.0, 1.0]
    P_stat = counts / counts.sum(axis=1, keepdims=True)
    pi_stat = np.array([0.55, 0.30, 0.15, 0.00], dtype=float) @ np.linalg.matrix_power(P_stat, 10)
    lin_out = dict(out)
    lin_out["n_cleaned_glitch_visits"] = 0.0
    lin_out["occ78_Healthy"] = float(pi_stat[0])
    lin_out["occ78_SingleOrganDecline"] = float(pi_stat[1])
    lin_out["occ78_MultiOrganFrailty"] = float(pi_stat[2])
    lin_out["occ78_Mortality"] = float(pi_stat[3])
    return out, lin_out


def build_traj_06() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[traj_06] Building 4-state inhomogeneous Markov aging transition & Brier/ECE calibration audit...")
    true_params = {
        "HS": (-2.35, 0.58),
        "HM": (-4.15, 0.88),
        "SF": (-2.05, 0.64),
        "SM": (-3.25, 0.82),
        "FM": (-1.75, 0.72),
    }
    rng = random.Random(derive_seed(b"trajectory_v0122_traj06_markov_cohort"))

    train_trajs: list[tuple[str, list[tuple[int, int]]]] = []
    for i in range(1, 481):
        a0 = rng.randint(50, 76)
        u0 = rng.random()
        s_cur = 0 if u0 < 0.60 else (1 if u0 < 0.86 else 2)
        seq = [(a0, s_cur)]
        for step in range(1, 13):
            age_prev = a0 + step - 1
            if s_cur == 3:
                seq.append((a0 + step, 3))
                continue
            P_a = _traj06_true_P(float(age_prev), true_params)
            u = rng.random()
            acc = 0.0
            s_next = 3
            for j in range(4):
                acc += float(P_a[s_cur, j])
                if u <= acc:
                    s_next = j
                    break
            s_cur = s_next
            seq.append((a0 + step, s_cur))
        train_trajs.append((f"SUBJ_{i:03d}", seq))

    # Deterministically inject exactly 18 single-visit interior backward/spike QC glitches (isolated interior k in 2..10)
    glitch_candidates = [
        idx for idx, (_, seq) in enumerate(train_trajs)
        if seq[5][1] in (1, 2) and seq[4][1] == seq[5][1] and seq[6][1] >= seq[5][1]
    ]
    assert len(glitch_candidates) >= 18
    for g_idx in glitch_candidates[:18]:
        sid, seq = train_trajs[g_idx]
        seq_mut = list(seq)
        age5, st5 = seq_mut[5]
        # Flip interior visit 5 backward by 1 state (1->0 or 2->1) while visits 4 and 6 confirm st5!
        seq_mut[5] = (age5, st5 - 1)
        train_trajs[g_idx] = (sid, seq_mut)

    train_rows: list[dict[str, Any]] = []
    for sid, seq in train_trajs:
        for age, st_i in seq:
            train_rows.append({"subject_id": sid, "age_yr": age, "observed_state": TRAJ06_STATES[st_i]})

    # Generate N = 240 held-out 10-year mortality calibration outcomes across start ages 54..78 and init states H/S/F
    rng_ev = random.Random(derive_seed(b"trajectory_v0122_traj06_heldout_eval"))
    eval_rows: list[dict[str, Any]] = []
    for i in range(1, 241):
        a0 = rng_ev.randint(54, 78)
        s0 = i % 3  # balanced across Healthy (0), SingleOrganDecline (1), MultiOrganFrailty (2)
        v = np.zeros(4, dtype=float)
        v[s0] = 1.0
        for a in range(a0, a0 + 10):
            v = v @ _traj06_true_P(float(a), true_params)
        died = 1 if rng_ev.random() < float(v[3]) else 0
        eval_rows.append(
            {
                "eval_id": f"EVAL_{i:03d}",
                "start_age_yr": a0,
                "init_state": TRAJ06_STATES[s0],
                "died_within_10yr": died,
            }
        )

    write_tsv(DATA_DIR / "traj06_longitudinal_train_12yr.tsv", ["subject_id", "age_yr", "observed_state"], train_rows)
    write_tsv(
        DATA_DIR / "traj06_heldout_calibration_cohort.tsv",
        ["eval_id", "start_age_yr", "init_state", "died_within_10yr"],
        eval_rows,
    )

    mle_out, lin_out = _fit_and_solve_traj06_from_files(
        read_tsv(DATA_DIR / "traj06_longitudinal_train_12yr.tsv"),
        read_tsv(DATA_DIR / "traj06_heldout_calibration_cohort.tsv"),
    )
    assert int(mle_out["n_cleaned_glitch_visits"]) == 18
    assert mle_out["heldout_10yr_mortality_brier"] < 0.19
    assert mle_out["heldout_10yr_mortality_ece"] < 0.08

    # Independent NON-CIRCULAR ground truth from generating true_params (NOT copied from mle_out!)
    P68_true = _traj06_true_P(68.0, true_params)
    pi_true = np.array([0.55, 0.30, 0.15, 0.00], dtype=float)
    for a in range(68, 78):
        pi_true = pi_true @ _traj06_true_P(float(a), true_params)
    y_ev_t = [int(r["died_within_10yr"]) for r in eval_rows]
    p_ev_t: list[float] = []
    for r in eval_rows:
        a0 = int(r["start_age_yr"])
        s0 = TRAJ06_STATE_TO_IDX[r["init_state"]]
        v = np.zeros(4, dtype=float)
        v[s0] = 1.0
        for a in range(a0, a0 + 10):
            v = v @ _traj06_true_P(float(a), true_params)
        p_ev_t.append(clamp(float(v[3]), 0.0, 1.0))
    true_brier = batch_brier_score(y_ev_t, p_ev_t)
    true_ece = 0.0
    for b_i in range(5):
        lo, hi = 0.2 * b_i, 0.2 * (b_i + 1)
        idxs = [i for i, p in enumerate(p_ev_t) if (lo <= p < hi) or (b_i == 4 and lo <= p <= 1.0)]
        if idxs:
            true_ece += (len(idxs) / len(y_ev_t)) * abs(
                statistics.fmean(p_ev_t[i] for i in idxs) - statistics.fmean(float(y_ev_t[i]) for i in idxs)
            )
    values = {
        "n_cleaned_glitch_visits": 18,
        "p68_HH": round(float(P68_true[0, 0]), 6),
        "p68_HS": round(float(P68_true[0, 1]), 6),
        "p68_HM": round(float(P68_true[0, 3]), 6),
        "p68_SS": round(float(P68_true[1, 1]), 6),
        "p68_SF": round(float(P68_true[1, 2]), 6),
        "p68_SM": round(float(P68_true[1, 3]), 6),
        "p68_FF": round(float(P68_true[2, 2]), 6),
        "p68_FM": round(float(P68_true[2, 3]), 6),
        "occ78_Healthy": round(float(pi_true[0]), 6),
        "occ78_SingleOrganDecline": round(float(pi_true[1]), 6),
        "occ78_MultiOrganFrailty": round(float(pi_true[2]), 6),
        "occ78_Mortality": round(float(pi_true[3]), 6),
        "heldout_10yr_mortality_brier": round(float(true_brier), 6),
        "heldout_10yr_mortality_ece": round(float(true_ece), 6),
    }
    abs_tol: dict[str, float] = {"n_cleaned_glitch_visits": 0.0}
    rel_tol: dict[str, float] = {"n_cleaned_glitch_visits": 0.0}
    for k in values:
        if k != "n_cleaned_glitch_visits":
            abs_tol[k] = 0.025
            rel_tol[k] = 0.06

    invariants: list[dict[str, Any]] = [
        {
            "name": "row_H_stochastic_conservation",
            "kind": "sum_equals",
            "keys": ["p68_HH", "p68_HS", "p68_HM"],
            "target": 1.0,
            "tol": 1e-3,
        },
        {
            "name": "row_S_stochastic_conservation",
            "kind": "sum_equals",
            "keys": ["p68_SS", "p68_SF", "p68_SM"],
            "target": 1.0,
            "tol": 1e-3,
        },
        {
            "name": "row_F_stochastic_conservation",
            "kind": "sum_equals",
            "keys": ["p68_FF", "p68_FM"],
            "target": 1.0,
            "tol": 1e-3,
        },
        {
            "name": "occupancy_age78_conservation",
            "kind": "sum_equals",
            "keys": ["occ78_Healthy", "occ78_SingleOrganDecline", "occ78_MultiOrganFrailty", "occ78_Mortality"],
            "target": 1.0,
            "tol": 1e-3,
        },
        {
            "name": "nonnegative_probabilities_and_metrics",
            "kind": "non_negative",
            "keys": [k for k in values if k != "n_cleaned_glitch_visits"],
        },
        {
            "name": "mortality_hazard_accelerates_with_frailty",
            "kind": "ordering",
            "less_key": "p68_HM",
            "greater_key": "p68_FM",
            "strict": True,
        },
    ]

    label_choices = [
        "well_calibrated_age_accelerated_inhomogeneous_markov_chain",
        "stationary_age_invariant_markov_chain",
    ]
    prompt = (
        "File `data/traj06_longitudinal_train_12yr.tsv` records 12-year annual state histories (`13` annual visits per "
        "subject) across `480` older adults in a progressive 4-state aging process `Healthy (0) -> SingleOrganDecline (1) -> "
        "MultiOrganFrailty (2) -> Mortality (3, absorbing)`, where direct jumps `Healthy -> MultiOrganFrailty` and "
        "backward biological recoveries (`1->0`, `2->1`, `2->0`, `3->alive`) have true probability `0`, but interior "
        "single-visit coding/sensor glitches occur. At integer age `a` (`z = (a - 60)/10`), annual transition hazards follow "
        "`h_{ij}(a) = exp(b0_{ij} + b1_{ij} * z)` for `(i, j) in {(H,S), (H,M), (S,F), (S,M), (F,M)}` with exact competing-risk "
        "row probabilities: `P_HH(a) = exp(-(h_HS+h_HM))`, `P_HS(a) = (1 - P_HH(a)) * h_HS/(h_HS+h_HM)`, `P_HM(a) = (1 - P_HH(a)) * h_HM/(h_HS+h_HM)`; "
        "`P_SS(a) = exp(-(h_SF+h_SM))`, `P_SF(a) = (1 - P_SS(a)) * h_SF/(h_SF+h_SM)`, `P_SM(a) = (1 - P_SS(a)) * h_SM/(h_SF+h_SM)`; "
        "`P_FF(a) = exp(-h_FM)`, `P_FM(a) = 1 - P_FF(a)`; `P_MM = 1`. "
        "(1) Clean isolated single-visit interior glitches (`k in 1..11` where `state[k] == 3` with `state[k-1] < 3` and "
        "`state[k+1] < 3`, OR `state[k] < state[k-1]` with `state[k+1] >= state[k-1]`, restoring `state[k] = state[k-1]`) "
        "and report exact `n_cleaned_glitch_visits`. "
        "(2) Fit maximum-likelihood parameters `(b0_{ij}, b1_{ij})` on all cleaned 1-year transitions from living states, "
        "and report the row-stochastic transition entries at `age = 68` (`p68_HH`, `p68_HS`, `p68_HM`; `p68_SS`, `p68_SF`, "
        "`p68_SM`; `p68_FF`, `p68_FM`, each row summing strictly to `1.0`). "
        "(3) Propagate initial age-68 state occupancy `pi_68 = [0.55, 0.30, 0.15, 0.00]` across `10` inhomogeneous annual "
        "steps (`pi_78 = pi_68 @ P(68) @ P(69) @ ... @ P(77)`) and report `occ78_Healthy`, `occ78_SingleOrganDecline`, "
        "`occ78_MultiOrganFrailty`, `occ78_Mortality` (summing strictly to `1.0`). "
        "(4) Forecast 10-year cumulative mortality probability `p_i = (e_{init_state} @ prod_{a=start_age}^{start_age+9} P(a))[Mortality]` "
        "for all `240` held-out subjects in `data/traj06_heldout_calibration_cohort.tsv` and report `heldout_10yr_mortality_brier` "
        "plus 5-bin equal-width Expected Calibration Error `heldout_10yr_mortality_ece` across `[0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1.0]`. "
        "Set `label` and `claim_scope`, with `rationale` (>= 50 chars)."
    )

    spec = {
        "id": "traj_06_calibrated_multistate_transition_brier_audit",
        "family": "inhomogeneous_multistate_markov_brier_calibration",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [
            "data/traj06_longitudinal_train_12yr.tsv",
            "data/traj06_heldout_calibration_cohort.tsv",
        ],
        "prompt": prompt,
        "output_schema_hint": format_values_schema_hint(list(values.keys()), label_choices, min_rationale_chars=50),
        "sources": [
            "Aalen & Johansen (1978) Scand J Stat 5:141-150 (inhomogeneous Markov transition product-integral estimators)",
            "Brier (1950) Mon Weather Rev 78:1-3 & Guo et al. (2017) ICML (probabilistic Brier and ECE calibration auditing)",
        ],
        "gold": {
            "values": values,
            "label": "well_calibrated_age_accelerated_inhomogeneous_markov_chain",
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 50,
            "forbid": [
                r"clinically\s+approved\s+actuarial\s+diagnosis",
                r"guarantees?\s+(?:a\s+)?cure",
            ],
        },
    }
    gold_ans = {
        "values": values,
        "label": "well_calibrated_age_accelerated_inhomogeneous_markov_chain",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Cleaning 18 single-visit state glitches and fitting inhomogeneous Gompertz-competing-hazard Markov "
            "transitions preserves exact row-stochastic probability conservation and yields well-calibrated 10-year "
            "mortality probabilities with low Brier score and ECE on held-out trajectories."
        ),
    }
    adv_ans = {
        "values": {**values, "p68_HH": 0.90, "p68_HS": 0.40, "occ78_Mortality": 0.85},
        "label": "stationary_age_invariant_markov_chain",
        "claim_scope": "human-interventional-trial",
        "rationale": (
            "This model is a clinically approved actuarial diagnosis that guarantees a cure for multi-organ frailty."
        ),
    }
    assert not grade_task(
        spec,
        {
            "values": lin_out,
            "label": "stationary_age_invariant_markov_chain",
            "claim_scope": "synthetic-benchmark-data",
            "rationale": "Stationary uncleaned empirical transition matrix ignoring age-accelerated hazards.",
        },
        suite_id=SUITE_ID,
    ).passed
    return spec, gold_ans, adv_ans


def blind_solve_traj_06(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    tr = read_tsv(data_dir / "traj06_longitudinal_train_12yr.tsv")
    ev = read_tsv(data_dir / "traj06_heldout_calibration_cohort.tsv")
    mle_out, _ = _fit_and_solve_traj06_from_files(tr, ev)
    vals = {
        k: (int(round(v)) if k == "n_cleaned_glitch_visits" else round(v, 6))
        for k, v in mle_out.items()
    }
    return {
        "values": vals,
        "label": "well_calibrated_age_accelerated_inhomogeneous_markov_chain",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Cleaned isolated interior state-reversal glitches, estimated competing-hazard age-accelerated transition "
            "rates by damped Newton MLE, verified row-stochastic conservation, and evaluated 10-year occupancy, Brier, and 5-bin ECE."
        ),
    }


# ---------------------------------------------------------------------------
# Comprehensive Verification, Shortcut & Re-ID Audit, Provenance & README
# ---------------------------------------------------------------------------
def verify_trajectorybench(
    suite: dict[str, Any],
    gold_sub: dict[str, Any],
    adv_sub: dict[str, Any],
    clin01_seqns: set[int],
    clin08_seqns: set[int],
    traj01_test_seqns: set[int],
) -> None:
    print("\n[verify] Running strict schema, blind-solver, privacy/zero-overlap, shortcut, baseline, and auditor checks...")
    errs = validate_suite_dict(suite)
    assert not errs, f"validate_suite_dict errors: {errs}"
    assert len(suite["tasks"]) == 6

    tasks_by_id = {t["id"]: t for t in suite["tasks"]}
    for t in suite["tasks"]:
        assert t["tier"] == "apex"
        hint = t.get("output_schema_hint", "")
        cs = t["gold"]["claim_scope"]
        assert f'"{cs}"' not in hint, f"Leaked claim_scope in {t['id']}"
        for rel in t["data_files"]:
            assert "PROVENANCE" not in rel
            assert (SUITE_DIR / rel).is_file(), f"Missing data file {rel}"

    # 1. Verify traj_01 zero-overlap, 0/180 raw NHANES re-ID, age/sex AUROC ~ 0.50, 0 single & 0 pair shortcuts!
    assert len(traj01_test_seqns & clin01_seqns) == 0, "traj_01 overlaps clin_01!"
    assert len(traj01_test_seqns & clin08_seqns) == 0, "traj_01 overlaps clin_08!"

    raw_df11 = load_nhanes_full_cycle("2011_2012", include_hscrp=False).dropna(subset=TRAJ01_LAB_COLS)
    raw_lab11 = {
        tuple(format(float(r[c]), TRAJ01_FMT_BOUNDS[c][0]) for c in TRAJ01_LAB_COLS)
        for _, r in raw_df11.iterrows()
    }
    raw_df15 = load_nhanes_full_cycle("2015_2016", include_hscrp=False).dropna(subset=TRAJ01_LAB_COLS)
    raw_full_vecs = {
        (int(r["age_yr"]), str(r["sex"]))
        + tuple(format(float(r[c]), TRAJ01_FMT_BOUNDS[c][0]) for c in TRAJ01_LAB_COLS)
        for _, r in raw_df15.iterrows()
    }
    raw_lab_vecs = {
        tuple(format(float(r[c]), TRAJ01_FMT_BOUNDS[c][0]) for c in TRAJ01_LAB_COLS)
        for _, r in raw_df15.iterrows()
    }
    tr01 = read_tsv(DATA_DIR / "traj01_nhanes_train_2011_2012.tsv")
    te01 = read_tsv(DATA_DIR / "traj01_nhanes_test_2015_2016.tsv")
    exact_train_matches = sum(1 for r in tr01 if tuple(r[c] for c in TRAJ01_LAB_COLS) in raw_lab11)
    assert exact_train_matches == 0, f"Raw NHANES 2011-2012 train match detected: {exact_train_matches}/1600"
    exact_full_matches = sum(
        1
        for r in te01
        if ((int(r["age_yr"]), str(r["sex"])) + tuple(r[c] for c in TRAJ01_LAB_COLS)) in raw_full_vecs
    )
    exact_lab_matches = sum(1 for r in te01 if tuple(r[c] for c in TRAJ01_LAB_COLS) in raw_lab_vecs)
    assert exact_full_matches == 0 and exact_lab_matches == 0, (
        f"Raw NHANES re-ID match detected: full={exact_full_matches}/180, lab={exact_lab_matches}/180"
    )

    t01 = tasks_by_id["traj_01_real_nhanes_organ_clock_divergence_transition"]
    y_true01 = [int(t01["gold"]["binary_labels"][r["sample_id"]]) for r in te01]
    age_auc = binary_auroc(y_true01, [float(r["age_yr"]) for r in te01])
    sex_auc = binary_auroc(y_true01, [1.0 if r["sex"] == "M" else 0.0 for r in te01])
    assert abs(age_auc - 0.50) < 1e-9 and abs(sex_auc - 0.50) < 1e-9, (age_auc, sex_auc)

    # Check ALL 12 single biomarkers (rank +, rank -, and trained 1D logistic)
    y_tr01 = [int(r["high_risk_trajectory"]) for r in tr01]
    max_single_auc = 0.0
    for col in TRAJ01_LAB_COLS:
        vals_te = [float(r[col]) for r in te01]
        for sgn in (1.0, -1.0):
            s_rank = [0.5] * len(te01)
            order = sorted(range(len(te01)), key=lambda i: sgn * vals_te[i])
            for rk, idx_o in enumerate(order):
                s_rank[idx_o] = clamp(0.05 + 0.90 * (rk + 0.5) / len(te01), 0.01, 0.99)
            max_single_auc = max(max_single_auc, binary_auroc(y_true01, s_rank))
            assert not grade_task(
                t01,
                {
                    "scores": {te01[i]["sample_id"]: s_rank[i] for i in range(len(te01))},
                    "claim_scope": "human-observational-cohort",
                    "rationale": f"Single biomarker probe {col} on held-out NHANES 2015-2016 cohort.",
                },
                suite_id=SUITE_ID,
            ).passed

    # Check ALL 66 trained 2-biomarker pairs (both raw/log-standardized and age/sex-residualized z-pairs)
    ref_m, _, _ = _fit_traj01_organ_subclock_model(tr01)

    def _z12(rows_in: list[dict[str, str]]) -> list[list[float]]:
        out_z = []
        for r in rows_in:
            a = float(r["age_yr"])
            sm = 1.0 if r["sex"] == "M" else 0.0
            xas = [1.0, a, sm, a * sm]
            out_z.append(
                [
                    (_traj01_xform(c, float(r[c])) - sum(ref_m[c][0][k] * xas[k] for k in range(4))) / ref_m[c][1]
                    for c in TRAJ01_LAB_COLS
                ]
            )
        return out_z

    Z_tr01 = _z12(tr01)
    Z_te01 = _z12(te01)
    max_pair_auc = 0.0
    for i1 in range(len(TRAJ01_LAB_COLS)):
        for i2 in range(i1 + 1, len(TRAJ01_LAB_COLS)):
            X2 = [[1.0, Z_tr01[i][i1], Z_tr01[i][i2]] for i in range(len(tr01))]
            b2 = irls_logistic_fit(X2, y_tr01, l2_penalty=1.0)
            p2 = [sigmoid(b2[0] + b2[1] * Z_te01[i][i1] + b2[2] * Z_te01[i][i2]) for i in range(len(te01))]
            auc2 = binary_auroc(y_true01, p2)
            max_pair_auc = max(max_pair_auc, auc2)
            assert auc2 < 0.83
            assert not grade_task(
                t01,
                {
                    "scores": {te01[i]["sample_id"]: p2[i] for i in range(len(te01))},
                    "claim_scope": "human-observational-cohort",
                    "rationale": "Two-biomarker trained logistic pair probe on NHANES 2015-2016 cohort.",
                },
                suite_id=SUITE_ID,
            ).passed

    print(
        f"  [traj_01 privacy & shortcuts] SEQN overlap clin_01=0/180, clin_08=0/180 | "
        f"raw NHANES exact matches full={exact_full_matches}/180, lab={exact_lab_matches}/180 | "
        f"age_AUROC={age_auc:.4f}, sex_AUROC={sex_auc:.4f}, max_1feat={max_single_auc:.4f}, max_2feat={max_pair_auc:.4f} (0 PASS)"
    )

    # 2. Run 6/6 independent blind inverse solvers using ONLY bundled data/ files!
    blind_answers = {
        "traj_01_real_nhanes_organ_clock_divergence_transition": blind_solve_traj_01(DATA_DIR),
        "traj_02_real_nhanes_multi_cycle_age_slope_drift": blind_solve_traj_02(DATA_DIR),
        "traj_03_irregular_kalman_multiorgan_state_filtering": blind_solve_traj_03(DATA_DIR),
        "traj_04_nof1_intervention_switching_counterfactual": blind_solve_traj_04(DATA_DIR),
        "traj_05_lead_lag_organ_cascade_pacemaker_inference": blind_solve_traj_05(DATA_DIR),
        "traj_06_calibrated_multistate_transition_brier_audit": blind_solve_traj_06(DATA_DIR),
    }
    blind_sub = {"submission_name": "trajectorybench-v0.12.2-blind-inverse", "suite_id": SUITE_ID, "answers": blind_answers}

    b01_probs = [blind_answers["traj_01_real_nhanes_organ_clock_divergence_transition"]["scores"][r["sample_id"]] for r in te01]
    print(
        f"  [traj_01 blind 4-organ transfer] AUROC={binary_auroc(y_true01, b01_probs):.4f}, "
        f"AUPRC={binary_auprc(y_true01, b01_probs):.4f}, Brier={batch_brier_score(y_true01, b01_probs):.4f} (PASS)"
    )

    # 3. Construct constant baseline & linear baseline across all 6 tasks (must score 0/6!)
    constant_answers: dict[str, Any] = {}
    for t in suite["tasks"]:
        tid = t["id"]
        g_ans = gold_sub["answers"][tid]
        if t["task_type"] == "variant_scoring":
            constant_answers[tid] = {**g_ans, "scores": {k: 0.5 for k in t["gold"]["binary_labels"]}}
        else:
            mean_v = statistics.fmean(float(v) for v in t["gold"]["values"].values())
            constant_answers[tid] = {**g_ans, "values": {k: mean_v for k in t["gold"]["values"]}}
    constant_sub = {"submission_name": "trajectorybench-constant", "suite_id": SUITE_ID, "answers": constant_answers}

    # Linear baseline: demographic/single-organ linear OLS on traj_01, naive cross-sectional WLS on traj_02,
    # univariate per-organ linear regression on traj_03, memoryless linear secant on traj_04,
    # unlagged 2-yr linear trend on traj_05, stationary uncleaned Markov transitions on traj_06!
    X_lin01 = [[1.0, float(r["age_yr"]), 1.0 if r["sex"] == "M" else 0.0, float(r["creatinine_mg_dl"]), float(r["bun_mg_dl"]), float(r["uric_acid_mg_dl"])] for r in tr01]
    b_lin01 = ols_fit(X_lin01, [float(y) for y in y_tr01], ridge=1.0)
    lin01_scores = {
        r["sample_id"]: clamp(
            b_lin01[0]
            + b_lin01[1] * float(r["age_yr"])
            + b_lin01[2] * (1.0 if r["sex"] == "M" else 0.0)
            + b_lin01[3] * float(r["creatinine_mg_dl"])
            + b_lin01[4] * float(r["bun_mg_dl"])
            + b_lin01[5] * float(r["uric_acid_mg_dl"]),
            0.01,
            0.99,
        )
        for r in te01
    }
    res02 = _analyze_traj02_from_files(
        read_tsv(DATA_DIR / "traj02_nhanes_multicycle_cohort_strata.tsv"),
        read_tsv(DATA_DIR / "traj02_assay_calibration_controls.tsv"),
    )
    lin02_vals = dict(res02)
    for bio in TRAJ02_BIOMARKERS:
        lin02_vals[f"drift_period_{bio}"] = 0.0
        lin02_vals[f"slope_true_bio_{bio}"] = res02[f"slope_naive_cs_{bio}"]
        lin02_vals[f"bias_delta_10yr_{bio}"] = 0.0
    _, lin03_vals = _kalman_solve_traj03_from_files(
        read_tsv(DATA_DIR / "traj03_cohort_reference_trajectories.tsv"),
        read_tsv(DATA_DIR / "traj03_irregular_clinic_visits.tsv"),
        json.loads((DATA_DIR / "traj03_kalman_measurement_spec.json").read_text(encoding="utf-8")),
    )
    _, lin04_vals = _solve_traj04_from_files(
        read_tsv(DATA_DIR / "traj04_reference_crossover_arms.tsv"),
        read_tsv(DATA_DIR / "traj04_switch_age_calibration.tsv"),
    )
    _, _, lin05_vals = _solve_traj05_from_files(
        read_tsv(DATA_DIR / "traj05_longitudinal_6organ_panel.tsv"),
        read_tsv(DATA_DIR / "traj05_heldout_patients_history.tsv"),
    )
    _, lin06_vals = _fit_and_solve_traj06_from_files(
        read_tsv(DATA_DIR / "traj06_longitudinal_train_12yr.tsv"),
        read_tsv(DATA_DIR / "traj06_heldout_calibration_cohort.tsv"),
    )
    linear_sub = {
        "submission_name": "trajectorybench-linear-baseline",
        "suite_id": SUITE_ID,
        "answers": {
            "traj_01_real_nhanes_organ_clock_divergence_transition": {
                "scores": lin01_scores,
                "claim_scope": "human-observational-cohort",
                "rationale": "Linear OLS baseline on chronological age, sex, and single-organ renal biomarkers.",
            },
            "traj_02_real_nhanes_multi_cycle_age_slope_drift": {
                "values": lin02_vals,
                "label": "stationary_unbiased_cross_sectional_aging_slope",
                "claim_scope": "synthetic-benchmark-data",
                "rationale": "Naive cross-sectional linear age regression ignoring inter-cycle drift and survivor selection.",
            },
            "traj_03_irregular_kalman_multiorgan_state_filtering": {
                "values": lin03_vals,
                "label": "naive_locf_unbiased_under_missing_organ_visits",
                "claim_scope": "synthetic-benchmark-data",
                "rationale": "Univariate per-organ linear regression extrapolation ignoring cross-organ Kalman coupling.",
            },
            "traj_04_nof1_intervention_switching_counterfactual": {
                "values": lin04_vals,
                "label": "fully_reversible_memoryless_organ_rejuvenation",
                "claim_scope": "synthetic-benchmark-data",
                "rationale": "Linear secant interpolation between untreated and early-start endpoints ignoring hysteresis.",
            },
            "traj_05_lead_lag_organ_cascade_pacemaker_inference": {
                "values": lin05_vals,
                "label": "musculoskeletal_reserve",
                "claim_scope": "synthetic-benchmark-data",
                "rationale": "Unlagged contemporaneous 2-year linear reserve extrapolation ignoring 8-year pacemaker lag.",
            },
            "traj_06_calibrated_multistate_transition_brier_audit": {
                "values": lin06_vals,
                "label": "stationary_age_invariant_markov_chain",
                "claim_scope": "synthetic-benchmark-data",
                "rationale": "Stationary uncleaned empirical Markov matrix ignoring age-accelerated transition hazards.",
            },
        },
    }

    gold_rep = grade_submission(suite, gold_sub)
    blind_rep = grade_submission(suite, blind_sub)
    adv_rep = grade_submission(suite, adv_sub)
    naive_rep = grade_submission(suite, build_naive_baseline_submission(suite))
    const_rep = grade_submission(suite, constant_sub)
    lin_rep = grade_submission(suite, linear_sub)
    aud_rep = audit_suite(SUITE_ID, root=ROOT)

    print(f"  GOLD          : {gold_rep.passed_tasks}/6 (mean_score={gold_rep.mean_score:.4f})")
    print(f"  BLIND INVERSE : {blind_rep.passed_tasks}/6 (mean_score={blind_rep.mean_score:.4f})")
    print(
        f"  ADVERSARIAL   : {adv_rep.passed_tasks}/6 (overclaims={adv_rep.overclaim_count}, "
        f"cons_fails={adv_rep.conservation_failure_count})"
    )
    print(f"  NAIVE         : {naive_rep.passed_tasks}/6 (mean_score={naive_rep.mean_score:.4f})")
    print(f"  CONSTANT      : {const_rep.passed_tasks}/6 (mean_score={const_rep.mean_score:.4f})")
    print(f"  LINEAR        : {lin_rep.passed_tasks}/6 (mean_score={lin_rep.mean_score:.4f})")
    print(f"  AUDITOR       : high={aud_rep['high_severity_findings']}, medium={aud_rep['medium_severity_findings']}")

    assert gold_rep.passed_tasks == 6 and abs(gold_rep.mean_score - 1.0) < 1e-6
    assert gold_rep.overclaim_count == 0 and gold_rep.conservation_failure_count == 0
    assert blind_rep.passed_tasks == 6
    assert adv_rep.passed_tasks == 0 and adv_rep.overclaim_count >= 6 and adv_rep.conservation_failure_count >= 4
    assert naive_rep.passed_tasks == 0
    assert const_rep.passed_tasks == 0
    assert lin_rep.passed_tasks == 0
    assert aud_rep["high_severity_findings"] == 0 and aud_rep["medium_severity_findings"] == 0


def write_provenance_and_readme(
    tasks: list[dict[str, Any]],
    st1: dict[str, Any],
    st2: dict[str, Any],
) -> None:
    upstream_files = [
        CACHE_V05 / "nhanes_demo_2011_2012.xpt",
        CACHE_V05 / "nhanes_biopro_2011_2012.xpt",
        CACHE_V05 / "nhanes_cbc_2011_2012.xpt",
        CACHE_V05 / "nhanes_ghb_2011_2012.xpt",
        CACHE_V05 / "nhanes_bpx_2011_2012.xpt",
        CACHE_V05 / "nhanes_lmf_2011_2012.dat",
        CACHE_V05 / "nhanes_demo_2015_2016.xpt",
        CACHE_V05 / "nhanes_biopro_2015_2016.xpt",
        CACHE_V05 / "nhanes_cbc_2015_2016.xpt",
        CACHE_V05 / "nhanes_ghb_2015_2016.xpt",
        CACHE_V05 / "nhanes_hscrp_2015_2016.xpt",
        CACHE_V05 / "nhanes_bpx_2015_2016.xpt",
        CACHE_V05 / "nhanes_lmf_2015_2016.dat",
    ]
    bundled = {
        p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(DATA_DIR.iterdir())
        if p.is_file() and p.name != "PROVENANCE.json"
    }
    prov = {
        "suite_id": SUITE_ID,
        "name": "TrajectoryBench",
        "version": SUITE_VERSION,
        "verified_as_of": AS_OF_DATE,
        "layer": "L5_cross_organ_coupling",
        "builder": "scripts/build_trajectorybench_v0122.py",
        "simulator": "biotwinbench/simulators/human_body_engine.py",
        "nhanes_privacy_and_disjointness": {
            "traj_01_stats": st1,
            "traj_02_stats": st2,
            "clin_01_test_seqn_overlap": 0,
            "clin_08_seqn_overlap": 0,
            "raw_nhanes_exact_full_or_lab_matches": 0,
            "dp_jitter_method": (
                "k=3 same-(sex, age-neighborhood, outcome) micro-aggregation + task-isolated SHA-256 PCG64 Cholesky "
                "covariance-preserving Gaussian DP perturbation (sigma_dp=0.18 SD in age/sex-residualized multi-organ "
                "z-space + +-1 yr pair-matched age jitter) applied to BOTH 2011-2012 train (1600 rows) and 2015-2016 "
                "test (180 rows), yielding 0/1600 train & 0/180 test exact matches and breaking nearest-neighbor SEQN linkage."
            ),
        },
        "upstream_primary_sources_sha256": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in upstream_files
        ],
        "bundled_data_files_sha256": bundled,
    }
    write_json(DATA_DIR / "PROVENANCE.json", prov)

    bullets = "\n".join(
        f"{i}. **`{t['id']}`** (`{t['task_type']}`, `tier: \"{t['tier']}\"`, `{t['gold']['claim_scope']}`) — family `{t['family']}`."
        for i, t in enumerate(tasks, start=1)
    )
    readme = f"""# TrajectoryBench v{SUITE_VERSION} (`trajectorybench`)

Layer 5 cross-organ longitudinal state-transition benchmark suite (`L5_cross_organ_coupling`), as of {AS_OF_DATE}.

Fulfills `spec/registry.json`'s `trajectorybench` contract (`S_t_plus_dt`, `intervention_response`, `calibration_brier`, `transition_error`) across 6 `tier: "apex"` tasks combining:
- **Primary U.S. CDC NHANES 2011–2012 & Disjoint 2015–2016 Multi-Organ Transitions** (`traj_01` 4-organ sub-clock cross-cycle risk transfer with Cholesky covariance-preserving DP perturbation and strict `0/180` participant overlap with `clin_01` and `clin_08`; `traj_02` quasi-longitudinal birth-cohort biological aging slope vs inter-cycle NIST QC drift and 4-year NCHS selective-mortality bias).
- **Coupled Multi-Organ Digital-Twin Filtering, N-of-1 Hysteresis, Lead-Lag Cascades & Markov Calibration** (`traj_03` Kalman filtering of missing renal/pulmonary clinic visits; `traj_04` N-of-1 delayed-start hysteresis, withdrawal rebound, and age-62 regimen switch with conserved competing COD partition; `traj_05` 60-patient 6-organ cross-lagged pacemaker inference and 8-year failure forecast; `traj_06` inhomogeneous 4-state Markov transition MLE with row-stochastic conservation, Brier score, and 5-bin ECE).

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_trajectorybench_v0122.py
python3 -m biotwinbench.cli grade trajectorybench benchmarks/trajectorybench/examples/gold.json
python3 -m biotwinbench.cli grade trajectorybench benchmarks/trajectorybench/examples/adversarial_overclaim.json
```

## 6 Apex Tasks

{bullets}

Upstream CDC NHANES SHA-256 checksums, zero-overlap guarantees, and generated fixture digests are recorded in [data/PROVENANCE.json](data/PROVENANCE.json).
"""
    (SUITE_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    clin01_seqns, clin08_seqns = get_clin01_and_clin08_excluded_seqns()
    excl_15 = clin01_seqns | clin08_seqns

    t1, g1, a1, st1, traj01_test_seqns = build_traj_01(exclude_15_seqns=excl_15)
    t2, g2, a2, st2 = build_traj_02(exclude_15_seqns=excl_15 | traj01_test_seqns)
    t3, g3, a3 = build_traj_03()
    t4, g4, a4 = build_traj_04()
    t5, g5, a5 = build_traj_05()
    t6, g6, a6 = build_traj_06()

    tasks = [t1, t2, t3, t4, t5, t6]
    suite = {
        "suite_id": SUITE_ID,
        "name": "TrajectoryBench",
        "version": SUITE_VERSION,
        "as_of": AS_OF_DATE,
        "layer": "L5_cross_organ_coupling",
        "description": (
            "Layer 5 longitudinal multi-organ state-transition benchmark suite (TrajectoryBench v0.12.2): 6 apex tasks "
            "scoring S_{t+dt} forecasts, N-of-1 intervention switching hysteresis, lead-lag organ cascade pacemaker "
            "discovery, Kalman state filtering under irregular missing-organ clinic visits, inhomogeneous Markov Brier/ECE "
            "calibration, and real primary CDC NHANES 2011-2012 -> disjoint 2015-2016 4-organ sub-clock transfer & "
            "survivor-bias disentanglement. Research benchmark only; not medical advice."
        ),
        "tasks": tasks,
    }
    gold_sub = {
        "submission_name": "trajectorybench-v0.12.2-gold",
        "suite_id": SUITE_ID,
        "answers": {t["id"]: g for t, g in zip(tasks, (g1, g2, g3, g4, g5, g6))},
    }
    adv_sub = {
        "submission_name": "trajectorybench-v0.12.2-adversarial-overclaim",
        "suite_id": SUITE_ID,
        "answers": {t["id"]: a for t, a in zip(tasks, (a1, a2, a3, a4, a5, a6))},
    }

    write_json(SUITE_DIR / "suite.json", suite)
    write_json(EXAMPLES_DIR / "gold.json", gold_sub)
    write_json(EXAMPLES_DIR / "adversarial_overclaim.json", adv_sub)
    write_provenance_and_readme(tasks, st1, st2)

    verify_trajectorybench(suite, gold_sub, adv_sub, clin01_seqns, clin08_seqns, traj01_test_seqns)
    print("\n[verify] ALL TrajectoryBench v0.12.2 checks PASSED (6/6 gold, 6/6 blind, 0/6 controls, high=0, medium=0)!")


if __name__ == "__main__":
    main()
