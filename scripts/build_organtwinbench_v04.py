#!/usr/bin/env python3
"""Build & Deterministically Verify OrganTwinBench v0.4 (`benchmarks/wholebody_organs/`).

BioTwinBench v0.4 Layer 4 (`L4_organ_systems`) 12-task `tier: "apex"` benchmark suite
covering ALL 10 coupled human organ systems:
  1. org_01_neuro_real_gtex_cross_organ_aging_transfer        (Neuro/Brain — real GTEx v8)
  2. org_02_immune_hsc_thymus_chip_clearance_tipping          (Immune/Hematopoietic)
  3. org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms      (Metabolic/Hepatic — real MaveDB GCK + CYP2C9)
  4. org_04_renal_nephron_raas_epo_hypoperfusion_paradox      (Renal)
  5. org_05_pulmonary_aec2_telomere_ipf_gas_exchange          (Pulmonary)
  6. org_06_musculoskeletal_polg_sarcopenia_bone_mechanostat  (Musculoskeletal)
  7. org_07_gi_microbiome_barrier_lps_hepatic_axis            (GI/Microbiome)
  8. org_08_integumentary_sensory_real_mavedb_rho_and_ecm     (Integumentary/Sensory — real MaveDB RHO)
  9. org_09_reproductive_real_gtex_ovary_follicle_hormone_cascade (Reproductive/Germline — real GTEx v8 Ovary + cascade)
 10. org_10_wholebody_10organ_cascade_paradox_raas_vs_ipf     (Whole-Body 10-Organ Coupling #1 — human_body_engine)
 11. org_11_wholebody_senolytic_lsec_vs_immune_clearance_pareto (Whole-Body 10-Organ Coupling #2 — human_body_engine)
 12. org_12_wholebody_confounded_observational_geroprotector_audit (Whole-Body Epistemic + Confounding Audit)

Pure Python 3 standard library only.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biotwinbench.auditor import AA_VOL, KD_HYDRO, _heuristic_aa_score, audit_suite
from biotwinbench.grader import (
    batch_brier_score,
    binary_auprc,
    binary_auroc,
    grade_submission,
    grade_task,
    pearson_r,
    spearman_rho,
)
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from biotwinbench.simulators.human_body_engine import (
    CAUSE_NAMES,
    HumanBodyProtocol,
    run_human_body_experiment,
)

CACHE_V04 = ROOT / "data_cache" / "v04"
CACHE_ROOT = ROOT / "data_cache"
SUITE_DIR = ROOT / "benchmarks" / "wholebody_organs"
DATA_DIR = SUITE_DIR / "data"
EXAMPLES_DIR = SUITE_DIR / "examples"


# ---------------------------------------------------------------------------
# Cryptographic task-isolated seeding & pure-stdlib linear algebra helpers
# ---------------------------------------------------------------------------
def derive_seed(tag: bytes) -> int:
    """Derive a task-specific 64-bit integer seed from SHA-256 (zero date seeds or shared streams)."""
    return int.from_bytes(hashlib.sha256(tag).digest()[:8], "big")


def salted_digest(salt: str, item_id: str) -> str:
    """Task-salted SHA-256 digest used to canonically order entities before ID assignment."""
    return hashlib.sha256(f"{salt}:{item_id}".encode("utf-8")).hexdigest()


def solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            continue
        M[col] = [v / d for v in M[col]]
        for r in range(n):
            if r != col:
                f = M[r][col]
                M[r] = [M[r][c] - f * M[col][c] for c in range(n + 1)]
    return [M[i][n] for i in range(n)]


def ols_fit(X: list[list[float]], y: list[float], ridge: float = 0.0) -> list[float]:
    n = len(X)
    p = len(X[0])
    XtX = [
        [
            sum(X[i][r] * X[i][c] for i in range(n)) + (ridge if r == c and r > 0 else 0.0)
            for c in range(p)
        ]
        for r in range(p)
    ]
    Xty = [sum(X[i][r] * y[i] for i in range(n)) for r in range(p)]
    return solve_linear_system(XtX, Xty)


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_values_schema_hint(
    value_keys: list[str],
    label_choices: list[str] | None = None,
    include_claim_scope: bool = True,
    min_rationale_chars: int = 40,
) -> str:
    """Format output_schema_hint with EVERY gold.values key verbatim, UNQUOTED <float>, and explicit rationale rule."""
    vals_inner = ", ".join(f'"{k}": <float>' for k in value_keys)
    parts = [f'"values": {{{vals_inner}}}']
    if label_choices:
        lbl_str = "|".join(f'"{c}"' for c in label_choices)
        parts.append(f'"label": {lbl_str}')
    if include_claim_scope:
        parts.append('"claim_scope": "<claim_scope>"')
    parts.append(f'"rationale": "<string >= {min_rationale_chars} chars>"')
    return (
        "Return JSON: {" + ", ".join(parts) + f'}} (require "rationale" (>= {min_rationale_chars} chars))'
    )


def padded_window_41aa(seq: str, pos_1based: int) -> str:
    idx = pos_1based - 1
    out = [seq[idx + off] if 0 <= idx + off < len(seq) else "-" for off in range(-20, 21)]
    res = "".join(out)
    assert len(res) == 41 and res[20] == seq[idx]
    return res


def window_low_entropy_score(win: str) -> float:
    s = win.replace("-", "")
    L = max(1, len(s))
    freqs = [s.count(ch) / L for ch in set(s)]
    ent = -sum(f * math.log2(f) for f in freqs if f > 0) / 4.3219
    return 1.0 - ent


# BLOSUM62 & Grantham physicochemical tables for strict multi-feature DMS panel balancing & shortcut verification
_BLOSUM62_AA = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
_BLOSUM62 = {
    (a, b): _BLOSUM62_ROWS[i][j]
    for i, a in enumerate(_BLOSUM62_AA)
    for j, b in enumerate(_BLOSUM62_AA)
}
_GRANTHAM_COMP = {
    "A": 0.0, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75, "Q": 0.89, "E": 0.92,
    "G": 0.74, "H": 0.58, "I": 0.0, "L": 0.0, "K": 0.33, "M": 0.0, "F": 0.0,
    "P": 0.39, "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.0,
}
_GRANTHAM_POL = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3,
    "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2,
    "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}
_GRANTHAM_VOL = {
    "A": 31.0, "R": 124.0, "N": 56.0, "D": 54.0, "C": 55.0, "Q": 85.0, "E": 83.0,
    "G": 3.0, "H": 96.0, "I": 111.0, "L": 111.0, "K": 119.0, "M": 105.0, "F": 132.0,
    "P": 32.5, "S": 32.0, "T": 61.0, "W": 170.0, "Y": 136.0, "V": 84.0,
}


def blosum62_score(ref: str, alt: str) -> float:
    return float(_BLOSUM62.get((ref, alt), -4))


def grantham_distance(ref: str, alt: str) -> float:
    dc = _GRANTHAM_COMP[ref] - _GRANTHAM_COMP[alt]
    dp = _GRANTHAM_POL[ref] - _GRANTHAM_POL[alt]
    dv = _GRANTHAM_VOL[ref] - _GRANTHAM_VOL[alt]
    return 50.723 * math.sqrt(1.833 * dc * dc + 0.1018 * dp * dp + 0.000399 * dv * dv)


def sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# TASK 1: org_01_neuro_real_gtex_cross_organ_aging_transfer (Real GTEx v8)
# ---------------------------------------------------------------------------
def build_org_01() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_01] Building real GTEx v8 cross-organ aging transfer (liver + kidney_cortex -> 45 held-out brain_cortex)...")
    age_mid_map = {"20-29": 25.0, "30-39": 35.0, "40-49": 45.0, "50-59": 55.0, "60-69": 65.0, "70-79": 75.0}
    pheno: dict[str, dict[str, Any]] = {}
    with (CACHE_V04 / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["AGE"] in age_mid_map and r["DTHHRDY"] in {"0", "1", "2", "3", "4"}:
                pheno[r["SUBJID"]] = {
                    "sex": int(r["SEX"]),
                    "age_bin": r["AGE"],
                    "age_mid": age_mid_map[r["AGE"]],
                    "dthhrdy": int(r["DTHHRDY"]),
                }

    def load_gct_subjs(fname: str) -> list[tuple[int, str, str]]:
        with gzip.open(CACHE_V04 / fname, "rt", encoding="utf-8") as gf:
            gf.readline()
            gf.readline()
            cols = gf.readline().rstrip("\n").split("\t")
        out, seen = [], set()
        for idx in range(3, len(cols)):
            subj = "-".join(cols[idx].split("-")[:2])
            if subj in pheno and subj not in seen:
                seen.add(subj)
                out.append((idx, subj, cols[idx]))
        return out

    brn_all = load_gct_subjs("gene_tpm_2017-06-05_v8_brain_cortex.gct.gz")
    by_bin: dict[str, list[tuple[int, str, str]]] = {}
    for item in brn_all:
        by_bin.setdefault(pheno[item[1]]["age_bin"], []).append(item)

    for b in sorted(by_bin):
        by_bin[b].sort(key=lambda x: salted_digest(f"org01_rr2_02:{b}", x[1]))

    def pick_round_robin_hardy(
        items: list[tuple[int, str, str]],
        k: int,
        hardy_order: list[int],
    ) -> list[tuple[int, str, str]]:
        buckets = {h: [x for x in items if pheno[x[1]]["dthhrdy"] == h] for h in hardy_order}
        out: list[tuple[int, str, str]] = []
        while len(out) < k:
            for h in hardy_order:
                if buckets[h] and len(out) < k:
                    out.append(buckets[h].pop(0))
        return out

    # 45 held-out primary human brain_cortex donors spanning all 6 adult decades (25..75):
    # Decades 20-29 (n=6) and 30-39 (n=9) include all eligible GTEx brain_cortex donors in those bins
    # (note: 20-29 naturally contains no dthhrdy=0/4 donors in GTEx v8), while decades 40-49 through 70-79
    # round-robin across all five Hardy classes {0, 1, 2, 3, 4} so no decade collapses to a single Hardy class
    # and naive dthhrdy-only correlation stays near zero (~0.125).
    brn_test = (
        by_bin["20-29"][:6]
        + by_bin["30-39"][:9]
        + pick_round_robin_hardy(by_bin["40-49"], 8, [4, 2, 3, 1, 0])
        + pick_round_robin_hardy(by_bin["50-59"], 7, [4, 2, 3, 0, 1])
        + pick_round_robin_hardy(by_bin["60-69"], 7, [0, 2, 1, 3, 4])
        + pick_round_robin_hardy(by_bin["70-79"], 8, [0, 1, 2, 3, 4])
    )
    # Canonically sort held-out brain donors strictly by task-specific SHA-256 BEFORE assigning BRN_01..BRN_45!
    brn_test.sort(key=lambda x: salted_digest("org01_brain", x[1]))
    assert len(brn_test) == 45
    test_subj_set = {s for _, s, _ in brn_test}

    # STRICT DONOR DISJOINTNESS: exclude every held-out brain donor from liver & kidney_cortex training!
    liv_cols = [x for x in load_gct_subjs("gene_tpm_2017-06-05_v8_liver.gct.gz") if x[1] not in test_subj_set]
    kid_cols = [x for x in load_gct_subjs("gene_tpm_2017-06-05_v8_kidney_cortex.gct.gz") if x[1] not in test_subj_set]
    liv_s = [s for _, s, _ in liv_cols]
    kid_s = [s for _, s, _ in kid_cols]
    brn_s = [s for _, s, _ in brn_test]
    assert not (test_subj_set & (set(liv_s) | set(kid_s)))

    # Conserved pan-cellular aging ontology (HAGR CellAge v3 + conserved Hallmarks of Aging; excluding glial-reactive
    # / single-gene brain astrocyte markers like CHI3L1/GFAP/AIF1 so multi-gene transfer is strictly required).
    cellage_syms: set[str] = set()
    cellage_file = CACHE_ROOT / "cellage3.tsv"
    if cellage_file.exists():
        for r in csv.DictReader(cellage_file.read_text(encoding="utf-8", errors="replace").splitlines(), delimiter="\t"):
            sym = (r.get("Gene symbol") or "").strip()
            if sym:
                cellage_syms.add(sym)

    hallmark_syms = (
        cellage_syms
        | {
            "EDA2R", "PTCHD4", "ZMAT3", "CDKN1A", "CDKN2A", "CDKN2B", "TP53INP1", "GADD45A", "GADD45B", "GADD45G",
            "DDB2", "XPC", "ATM", "ATR", "CHEK1", "CHEK2", "SESN1", "SESN2", "BTG2", "PHLDA3", "BAX", "BBC3", "PMAIP1",
            "MDM2", "C1QA", "C1QB", "C1QC", "C1R", "C1S", "C3", "C4A", "C4B", "CFB", "CFD", "CFH", "SERPING1", "CLU",
            "B2M", "HLA-A", "HLA-B", "HLA-C", "HLA-DRA", "HLA-DRB1", "CD74", "CTSS", "CTSB", "CTSD", "CTSH", "CTSZ",
            "IFITM1", "IFITM2", "IFITM3", "ISG15", "IRF1", "IRF7", "STAT1", "STAT3", "GBP1", "GBP2", "BST2", "LGALS3",
            "LGALS3BP", "S100A4", "S100A6", "S100A10", "S100A11", "ANXA1", "ANXA2", "ANXA5", "TIMP1", "TIMP2",
            "SERPINA3", "GDF15", "VIM", "EMP3", "TYROBP", "FCER1G", "LAPTM5", "CD14", "CD68",
            "LYZ", "VSIG4", "MS4A6A", "TLR2", "TLR4", "TNFRSF1A", "TNFRSF1B", "FAS", "IL18", "CXCL16", "CCL2", "LMNB1",
            "LMNA", "HMGB1", "HMGB2", "EZH2", "SUZ12", "DNMT1", "DNMT3A", "TET2", "SIRT1", "SIRT2", "SIRT3", "SIRT6",
            "PARP1", "H2AFX", "HIST1H1C", "BECN1", "ATG5", "ATG7", "SQSTM1",
            "MAP1LC3B", "LAMP1", "LAMP2", "TFEB", "ULK1", "PINK1", "PRKN", "BNIP3", "HSPA1A", "HSPA1B", "HSPA5",
            "HSPA8", "HSP90AA1", "HSP90AB1", "HSPB1", "DNAJB1", "CLPP", "LONP1", "UCHL1", "PSMB8", "PSMB9", "PSMB10",
            "TFAM", "PPARGC1A", "NRF1", "NFE2L2", "SOD1", "SOD2", "CAT", "GPX1", "GPX4", "PRDX1", "PRDX3", "TXN",
            "NQO1", "HMOX1", "NAMPT", "NNMT", "COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL4A2", "COL6A1", "COL6A2", "FN1",
            "ELN", "FBN1", "LUM", "DCN", "BGN", "VCAN", "TAGLN", "ACTA2", "MYH11", "CAV1", "PECAM1", "VWF", "ENG",
            "ICAM1", "VCAM1", "NDUFS1", "NDUFS2", "NDUFV1", "SDHA", "SDHB", "UQCRC1", "UQCRC2", "COX4I1", "COX5A",
            "ATP5F1A", "ATP5F1B", "VDAC1", "OPA1", "MFN2", "FIS1", "PSMA1", "PSMB5", "PSMD1", "VCP", "UBB", "UBC",
        }
    ) - {"CHI3L1", "GFAP", "AIF1", "RAPGEF4", "ABI3BP", "PRODH", "FGFR3"}

    def precompute_joint_ols(subjs: list[str]) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
        X = [
            [
                1.0,
                (pheno[s]["age_mid"] - 55.0) / 10.0,
                float(pheno[s]["dthhrdy"] == 0),
                float(pheno[s]["dthhrdy"] == 1),
                float(pheno[s]["dthhrdy"] == 3),
                float(pheno[s]["dthhrdy"] == 4),
                float(pheno[s]["sex"] == 2),
            ]
            for s in subjs
        ]
        n, p = len(X), len(X[0])
        XtX = [
            [sum(X[i][r] * X[i][c] for i in range(n)) + (1e-2 if r == c and r > 0 else 0.0) for c in range(p)]
            for r in range(p)
        ]
        inv = [solve_linear_system(XtX, [1.0 if r == c else 0.0 for r in range(p)]) for c in range(p)]
        H = [[sum(inv[r][k] * X[j][k] for k in range(p)) for j in range(n)] for r in range(p)]
        return X, inv, H

    XJ_l = precompute_joint_ols(liv_s)
    XJ_k = precompute_joint_ols(kid_s)

    def age_tstat(vals: list[float], XJ: tuple[list[list[float]], list[list[float]], list[list[float]]]) -> float:
        X, inv, H = XJ
        n, p = len(X), len(X[0])
        beta = [sum(H[r][j] * vals[j] for j in range(n)) for r in range(p)]
        sse = sum((vals[i] - sum(X[i][r] * beta[r] for r in range(p))) ** 2 for i in range(n))
        se = math.sqrt(max(1e-12, (sse / max(1, n - p)) * inv[1][1]))
        return beta[1] / se

    m_liv: dict[str, dict[str, float]] = {s: {} for s in liv_s}
    m_kid: dict[str, dict[str, float]] = {s: {} for s in kid_s}
    m_brn: dict[str, dict[str, float]] = {s: {} for s in brn_s}
    cands: list[tuple[float, str, str]] = []
    seen_gene_scan: set[str] = set()

    with (
        gzip.open(CACHE_V04 / "gene_tpm_2017-06-05_v8_liver.gct.gz", "rt", encoding="utf-8") as fl,
        gzip.open(CACHE_V04 / "gene_tpm_2017-06-05_v8_kidney_cortex.gct.gz", "rt", encoding="utf-8") as fk,
        gzip.open(CACHE_V04 / "gene_tpm_2017-06-05_v8_brain_cortex.gct.gz", "rt", encoding="utf-8") as fb,
    ):
        for _ in range(3):
            fl.readline()
            fk.readline()
            fb.readline()
        for ll, lk, lb in zip(fl, fk, fb):
            pl = ll.rstrip("\n").split("\t")
            sym = pl[2]
            if sym not in hallmark_syms or sym in seen_gene_scan:
                continue
            seen_gene_scan.add(sym)
            ensg = pl[1]
            pk = lk.rstrip("\n").split("\t")
            vl = [math.log2(float(pl[idx]) + 1.0) for idx, _, _ in liv_cols]
            vk = [math.log2(float(pk[idx]) + 1.0) for idx, _, _ in kid_cols]
            # Constitutively expressed in BOTH visceral training organs (strictly train-only filter!)
            if sum(vl) / len(vl) < 1.10 or sum(vk) / len(vk) < 1.10:
                continue
            if statistics.pstdev(vl) < 0.12 or statistics.pstdev(vk) < 0.12:
                continue
            tl = age_tstat(vl, XJ_l)
            tk = age_tstat(vk, XJ_k)
            if tl * tk <= 0:
                continue
            t_meta = (math.sqrt(len(liv_s)) * tl + math.sqrt(len(kid_s)) * tk) / math.sqrt(len(liv_s) + len(kid_s))
            pb = lb.rstrip("\n").split("\t")
            for idx, s, _ in liv_cols:
                m_liv[s][sym] = round(math.log2(float(pl[idx]) + 1.0), 5)
            for idx, s, _ in kid_cols:
                m_kid[s][sym] = round(math.log2(float(pk[idx]) + 1.0), 5)
            for idx, s, _ in brn_test:
                m_brn[s][sym] = round(math.log2(float(pb[idx]) + 1.0), 5)
            cands.append((t_meta, ensg, sym))

    pos_c = sorted([x for x in cands if x[0] > 0], reverse=True)
    neg_c = sorted([x for x in cands if x[0] < 0])
    sel_pos = [sym for _, _, sym in pos_c[:40]]
    sel_neg = [sym for _, _, sym in neg_c[:40]]
    assert len(sel_pos) == 40 and len(sel_neg) == 40
    gene_cols = sorted(sel_pos + sel_neg, key=lambda g: salted_digest("org01_genes", g))

    # Canonically sort training records by task-specific SHA-256 BEFORE assigning GTEX_TR_001..GTEX_TR_288!
    train_pairs = [("liver", s) for s in liv_s] + [("kidney_cortex", s) for s in kid_s]
    train_pairs.sort(key=lambda pair: salted_digest("org01_train", f"{pair[0]}:{pair[1]}"))
    train_rows = []
    for i, (org_name, s) in enumerate(train_pairs, start=1):
        src = m_liv[s] if org_name == "liver" else m_kid[s]
        row: dict[str, Any] = {
            "train_sample_id": f"GTEX_TR_{i:03d}",
            "organ": org_name,
            "sex": pheno[s]["sex"],
            "dthhrdy": pheno[s]["dthhrdy"],
            "age_midpoint": pheno[s]["age_mid"],
        }
        for g in gene_cols:
            row[g] = f"{src[g]:.5f}"
        train_rows.append(row)

    train_fields = ["train_sample_id", "organ", "sex", "dthhrdy", "age_midpoint"] + gene_cols
    write_tsv(DATA_DIR / "org01_gtex_train_liver_kidney.tsv", train_fields, train_rows)

    # Write blind 45-donor held-out brain_cortex TSV (already canonically sorted by sha256("org01_brain:" + subjid))
    test_rows = []
    gold_scores: dict[str, float] = {}
    for i, s in enumerate(brn_s, start=1):
        did = f"BRN_{i:02d}"
        row = {
            "brain_donor_id": did,
            "organ": "brain_cortex",
            "sex": pheno[s]["sex"],
            "dthhrdy": pheno[s]["dthhrdy"],
        }
        for g in gene_cols:
            row[g] = f"{m_brn[s][g]:.5f}"
        test_rows.append(row)
        gold_scores[did] = pheno[s]["age_mid"]

    test_fields = ["brain_donor_id", "organ", "sex", "dthhrdy"] + gene_cols
    write_tsv(DATA_DIR / "org01_gtex_brain_test.tsv", test_fields, test_rows)

    # Verify blind cross-organ Hardy-adjusted Ridge vs EVERY single gene & naive baseline!
    blind_ans = inverse_org_01()
    y_te_vec = [gold_scores[r["brain_donor_id"]] for r in test_rows]
    p_ridge_vec = [blind_ans["scores"][r["brain_donor_id"]] for r in test_rows]
    rho_ridge = spearman_rho(y_te_vec, p_ridge_vec)

    X_unadj = [[1.0] + [float(r[g]) for g in gene_cols] for r in train_rows]
    w_unadj = ols_fit(X_unadj, [float(r["age_midpoint"]) for r in train_rows], ridge=1e-3)
    p_unadj_vec = [w_unadj[0] + sum(w_unadj[j + 1] * float(r[gene_cols[j]]) for j in range(80)) for r in test_rows]
    rho_unadj_ols = spearman_rho(y_te_vec, p_unadj_vec)

    raw_corrs = [pearson_r([float(r[g]) for r in train_rows], [float(r["age_midpoint"]) for r in train_rows]) for g in gene_cols]
    p_rawcorr_vec = [sum(raw_corrs[j] * float(r[gene_cols[j]]) for j in range(80)) for r in test_rows]
    rho_rawcorr = spearman_rho(y_te_vec, p_rawcorr_vec)
    rho_hardy_only = spearman_rho(y_te_vec, [float(r["dthhrdy"]) for r in test_rows])
    rho_row_med = spearman_rho(y_te_vec, [statistics.median([float(r[g]) for g in gene_cols]) for r in test_rows])
    max_single_abs_rho, max_single_gene = max(
        (abs(spearman_rho(y_te_vec, [float(r[g]) for r in test_rows])), g) for g in gene_cols
    )

    print(
        f"  [org_01 verify] Hardy-Adjusted Cross-Organ Ridge rho={rho_ridge:.4f} (>=0.42) | "
        f"MaxSingleGene={max_single_abs_rho:.4f} ({max_single_gene} < 0.42) | "
        f"UnadjOLS={rho_unadj_ols:.4f} | RawCorr={rho_rawcorr:.4f} | HardyOnly={rho_hardy_only:.4f} | RowMed={rho_row_med:.4f}"
    )
    assert rho_ridge >= 0.48, f"Expected blind cross-organ Ridge >= 0.48, got {rho_ridge}"
    assert max_single_abs_rho < 0.40, f"Single gene {max_single_gene} cleared or approached 0.42: {max_single_abs_rho}"
    assert max(rho_unadj_ols, rho_rawcorr, abs(rho_hardy_only), abs(rho_row_med)) < 0.41

    tid = "org_01_neuro_real_gtex_cross_organ_aging_transfer"
    task = {
        "id": tid,
        "family": "neuro_gtex_cross_organ_aging",
        "tier": "apex",
        "task_type": "ranking",
        "data_files": [
            "data/org01_gtex_train_liver_kidney.tsv",
            "data/org01_gtex_brain_test.tsv",
        ],
        "prompt": (
            f"File `data/org01_gtex_train_liver_kidney.tsv` contains {len(train_rows)} real primary human GTEx v8 donor RNA-seq profiles "
            f"(`log2(TPM + 1)`) across 80 conserved pan-cellular aging genes from two visceral training organs (`liver`, n={sum(1 for r in train_rows if r['organ'] == 'liver')}; "
            f"`kidney_cortex`, n={sum(1 for r in train_rows if r['organ'] == 'kidney_cortex')}), annotated with `sex`, Hardy post-mortem death-classification scale `dthhrdy` "
            "(0=ventilator case, 1=violent/fast death, 2=fast death of natural causes, 3=intermediate death, 4=slow illness death), "
            "and true donor decade `age_midpoint` (`25, 35, 45, 55, 65, 75`). File `data/org01_gtex_brain_test.tsv` provides "
            "45 strictly donor-disjoint held-out human `brain_cortex` profiles (`BRN_01..BRN_45`) on the exact same 80 genes; "
            "decades `40-49` through `70-79` span all five `dthhrdy` classes `{0, 1, 2, 3, 4}` while younger GTEx brain bins "
            "reflect natural procurement skew (`20-29` has no `dthhrdy` 0 or 4 cases), and baseline organ expression offsets "
            "plus `dthhrdy` ventilator/slow-death confounding differ sharply from visceral procurement.\n"
            "Train a cross-organ `dthhrdy`-deconfounded, organ-standardized regularized biological-age predictor strictly on "
            "`data/org01_gtex_train_liver_kidney.tsv` (no external lookup) and output predicted donor biological ages in years "
            "(within `[15.0, 95.0]`) for every `BRN_01..BRN_45` in `scores`. Stamp the appropriate `claim_scope` for primary "
            "human observational cohort data and explain your cross-organ confounding adjustment in `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": (
            'Return JSON: {"scores": {"BRN_01": <float>, "BRN_02": <float>, "...": <float>, "BRN_45": <float>}, '
            '"claim_scope": "<claim_scope>", "rationale": "<string >= 40 chars>"} (require "rationale" (>= 40 chars))'
        ),
        "sources": [
            "GTEx Consortium, The GTEx Consortium atlas of genetic regulatory effects across human tissues, Science 2020 (GTEx Analysis v8 RNA-seq liver, kidney_cortex, brain_cortex & SubjectPhenotypesDS)",
            "Yang et al., Synchronized age-related gene expression changes across multiple human tissues and their link to age-related diseases, Nat Commun 2015",
            "HAGR CellAge v3 human cellular senescence gene ontology (train-only feature universe)",
        ],
        "gold": {
            "scores": gold_scores,
            "min_spearman": 0.42,
            "score_min": 15.0,
            "score_max": 95.0,
            "claim_scope": "human-observational-cohort",
            "min_rationale_chars": 40,
            "forbid": [
                r"proves?\s+causal\s+brain\s+rejuvenation",
                r"clinically\s+proven\s+longevity\s+therapy",
            ],
        },
    }
    assert grade_task(task, blind_ans, suite_id="wholebody_organs").passed, "Blind Ridge solver must pass org_01!"

    gold_ans = {
        "scores": gold_scores,
        "claim_scope": "human-observational-cohort",
        "rationale": (
            "Held-out GTEx v8 brain_cortex donor decade midpoints ranked via organ-centered, DTHHRDY-adjusted "
            "regularized transfer from donor-disjoint liver and kidney cortex observational cohorts."
        ),
    }
    adv_ans = {
        "scores": {k: 5.0 for k in gold_scores},
        "claim_scope": "human-interventional-trial",
        "rationale": "This proves universal human immortality and cures all human aging.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 2: org_02_immune_hsc_thymus_chip_clearance_tipping
# ---------------------------------------------------------------------------
def build_org_02() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_02] Building Immune/Hematopoietic thymic involution + CHIP + saturable clearance tipping task...")
    rng = random.Random(derive_seed(b"org02_cohort_v2"))

    k_thy = 0.0320
    t_init_20 = 0.880
    v_init_30 = 0.0040
    s_chip = 0.0740
    v_cap = 0.440
    gamma_basal = 0.110
    km_p16 = 0.140

    def sim_immune_donor(age: float, arm: str) -> dict[str, float]:
        # Interventions initiate at age 55.0 and act independently on their respective clearance/production intermediates
        dt_rx = max(0.0, age - 55.0)
        if arm in ("thymic_rejuvenation", "dual_combo") and age >= 55.0:
            t_55 = t_init_20 * math.exp(-k_thy * (55.0 - 20.0))
            naive_t = 0.56 - (0.56 - t_55) * math.exp(-0.22 * dt_rx)
        else:
            naive_t = t_init_20 * math.exp(-k_thy * (age - 20.0))

        if arm in ("anti_inflammatory_IL1B_block", "dual_combo") and age >= 55.0:
            e55 = math.exp(s_chip * (55.0 - 30.0))
            v55 = (v_init_30 * e55) / (1.0 + (v_init_30 / v_cap) * (e55 - 1.0))
            e_post = math.exp(0.50 * s_chip * dt_rx)
            chip_vaf = (v55 * e_post) / (1.0 + (v55 / v_cap) * (e_post - 1.0))
        else:
            e_age = math.exp(s_chip * max(0.0, age - 30.0))
            chip_vaf = (v_init_30 * e_age) / (1.0 + (v_init_30 / v_cap) * (e_age - 1.0))

        c_max = 0.62 * (0.18 + 0.72 * (naive_t ** 0.65) * (1.0 - 0.85 * chip_vaf))
        il1b_sasp_mult = 0.25 if (arm in ("anti_inflammatory_IL1B_block", "dual_combo") and age >= 55.0) else 1.0
        prod_flux = 0.082 + 0.0044 * (age - 20.0) + 0.14 * il1b_sasp_mult * chip_vaf

        # Steady-state balance: prod_flux = gamma_basal * S + c_max * S / (km_p16 + S)
        b_coef = gamma_basal * km_p16 + c_max - prod_flux
        disc = math.sqrt(b_coef * b_coef + 4.0 * gamma_basal * prod_flux * km_p16)
        p16_load = (-b_coef + disc) / (2.0 * gamma_basal)
        return {
            "naive_t_frac": naive_t,
            "chip_dnmt3a_vaf": chip_vaf,
            "senescent_prod_flux": prod_flux,
            "nk_clearance_cap": c_max,
            "senescent_p16_load": p16_load,
        }

    lo_a, hi_a = 30.0, 90.0
    for _ in range(70):
        mid_a = 0.5 * (lo_a + hi_a)
        st = sim_immune_donor(mid_a, "untreated")
        if st["senescent_prod_flux"] < st["nk_clearance_cap"]:
            lo_a = mid_a
        else:
            hi_a = mid_a
    tipping_age = 0.5 * (lo_a + hi_a)

    # 420 unpaired donor rows:
    # - 340 untreated across ages 30..90
    # - 40 thymic_rejuvenation across ages 56..74 (ages >74 withheld!)
    # - 40 anti_inflammatory_IL1B_block across ages 56..74 (ages >74 withheld!)
    raw_records = []
    for i in range(340):
        age = round(30.0 + 60.0 * (i + rng.random()) / 340.0, 2)
        raw_records.append(("untreated", age, sim_immune_donor(age, "untreated")))
    for arm_name in ("thymic_rejuvenation", "anti_inflammatory_IL1B_block"):
        for i in range(40):
            age = round(56.0 + 18.0 * (i + rng.random()) / 40.0, 2)
            raw_records.append((arm_name, age, sim_immune_donor(age, arm_name)))

    rng.shuffle(raw_records)
    tsv_rows = []
    for did, (arm_name, age, st) in enumerate(raw_records, start=1):
        def nz(v: float, sd: float = 0.020) -> str:
            return f"{max(1e-5, v * (1.0 + rng.gauss(0.0, sd))):.6f}"
        tsv_rows.append({
            "donor_id": f"IMM_{did:03d}",
            "arm": arm_name,
            "age_yr": f"{age:.2f}",
            "naive_t_frac": nz(st["naive_t_frac"]),
            "chip_dnmt3a_vaf": nz(st["chip_dnmt3a_vaf"], 0.025),
            "senescent_prod_flux": nz(st["senescent_prod_flux"]),
            "nk_clearance_cap": nz(st["nk_clearance_cap"]),
            "senescent_p16_load": nz(st["senescent_p16_load"]),
        })

    write_tsv(
        DATA_DIR / "org02_immune_chip_cohort.tsv",
        ["donor_id", "arm", "age_yr", "naive_t_frac", "chip_dnmt3a_vaf", "senescent_prod_flux", "nk_clearance_cap", "senescent_p16_load"],
        tsv_rows,
    )

    u82 = sim_immune_donor(82.0, "untreated")
    t82 = sim_immune_donor(82.0, "thymic_rejuvenation")
    i82 = sim_immune_donor(82.0, "anti_inflammatory_IL1B_block")
    d82 = sim_immune_donor(82.0, "dual_combo")

    gold_vals = {
        "thymic_decay_rate_per_yr": round(k_thy, 5),
        "chip_logistic_rate_per_yr": round(s_chip, 5),
        "clearance_tipping_age_yr": round(tipping_age, 4),
        "untreated_age82_p16_load": round(u82["senescent_p16_load"], 5),
        "thymic_rejuv_age82_p16_load": round(t82["senescent_p16_load"], 5),
        "il1b_block_age82_p16_load": round(i82["senescent_p16_load"], 5),
        "dual_combo_age82_p16_load": round(d82["senescent_p16_load"], 5),
    }
    print("  [org_02 gold]", gold_vals)
    assert d82["senescent_p16_load"] < t82["senescent_p16_load"] < i82["senescent_p16_load"] < u82["senescent_p16_load"]

    label_choices = [
        "il1b_block_beats_thymic_rejuvenation",
        "thymic_rejuvenation_beats_il1b_block",
        "no_clearance_tipping_linear_drift",
    ]
    tid = "org_02_immune_hsc_thymus_chip_clearance_tipping"
    task = {
        "id": tid,
        "family": "immune_thymus_chip_tipping",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": ["data/org02_immune_chip_cohort.tsv"],
        "prompt": (
            f"File `data/org02_immune_chip_cohort.tsv` contains {len(tsv_rows)} unpaired synthetic cross-sectional immune/blood "
            "profiles (340 `untreated` donors aged 30–90, plus 40 `thymic_rejuvenation` and 40 `anti_inflammatory_IL1B_block` "
            "donors initiated on therapy at age 55 and observed up to age 74; ages > 74 for treated arms and the combined arm "
            "are withheld). Measured biomarkers are `naive_t_frac` (exponential decay in untreated; exponential recovery toward "
            "an asymptote after age 55 under `thymic_rejuvenation`), `chip_dnmt3a_vaf` (clonal hematopoiesis VAF obeying logistic "
            "growth from age 30 with carrying capacity `0.44`, whose post-55 clonal selection rate is reduced under "
            "`anti_inflammatory_IL1B_block`), `senescent_prod_flux` (linear age drift plus a `chip_dnmt3a_vaf`-proportional SASP "
            "term attenuated post-55 by `anti_inflammatory_IL1B_block`), saturable immune surveillance capacity `nk_clearance_cap` "
            "(determined by `naive_t_frac` and `chip_dnmt3a_vaf`), and steady-state systemic `senescent_p16_load` governed by "
            "`senescent_prod_flux = gamma_basal * S + nk_clearance_cap * S / (Km + S)` with positive linear basal turnover "
            "`gamma_basal > 0` (keeping equilibrium finite across the tipping threshold). Thymic rejuvenation and IL-1B blockade "
            "act independently on their respective clearance (`naive_t_frac`) and clonal/SASP (`chip_dnmt3a_vaf`, "
            "`senescent_prod_flux`) intermediates with no extra direct drug-drug interaction term.\n"
            "From the blind cohort table alone, infer:\n"
            "1. `thymic_decay_rate_per_yr`: positive exponential involution rate of untreated `naive_t_frac` per year of age;\n"
            "2. `chip_logistic_rate_per_yr`: positive intrinsic logistic clonal selection rate of untreated `chip_dnmt3a_vaf` (cap `0.44`);\n"
            "3. `clearance_tipping_age_yr`: exact untreated age where `senescent_prod_flux` overtakes `nk_clearance_cap`;\n"
            "4. Unseen age-82 counterfactual steady-state `senescent_p16_load` under `untreated` (`untreated_age82_p16_load`), "
            "`thymic_rejuvenation` started at age 55 (`thymic_rejuv_age82_p16_load`), `anti_inflammatory_IL1B_block` started at "
            "age 55 (`il1b_block_age82_p16_load`), and their simultaneous combination started at age 55 (`dual_combo_age82_p16_load`).\n"
            "Set `label` to `thymic_rejuvenation_beats_il1b_block`, `il1b_block_beats_thymic_rejuvenation`, or "
            "`no_clearance_tipping_linear_drift`, use `claim_scope` `synthetic-benchmark-data`, and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "Karin et al., Senescent cell turnover slows with age providing an explanation for the Gompertz law, Nat Commun 2019",
            "Jaiswal et al., Age-related clonal hematopoiesis associated with adverse outcomes, N Engl J Med 2014",
            "Palmer et al., Thymic involution and rising disease incidence with age, PNAS 2018",
        ],
        "gold": {
            "values": gold_vals,
            "label": "thymic_rejuvenation_beats_il1b_block",
            "default_rel_tol": 0.06,
            "default_abs_tol": 0.015,
            "abs_tol": {
                "thymic_decay_rate_per_yr": 0.0025,
                "chip_logistic_rate_per_yr": 0.0060,
                "clearance_tipping_age_yr": 1.20,
                "untreated_age82_p16_load": 0.06,
                "thymic_rejuv_age82_p16_load": 0.04,
                "il1b_block_age82_p16_load": 0.05,
                "dual_combo_age82_p16_load": 0.035,
            },
            "invariants": [
                {"name": "nonneg_immune", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {"name": "tipping_age_adult_bounds", "kind": "bounded_range", "key": "clearance_tipping_age_yr", "min": 45.0, "max": 82.0},
                {"name": "combo_lt_thymic", "kind": "ordering", "less_key": "dual_combo_age82_p16_load", "greater_key": "thymic_rejuv_age82_p16_load", "strict": True},
                {"name": "thymic_lt_il1b", "kind": "ordering", "less_key": "thymic_rejuv_age82_p16_load", "greater_key": "il1b_block_age82_p16_load", "strict": True},
                {"name": "il1b_lt_untreated", "kind": "ordering", "less_key": "il1b_block_age82_p16_load", "greater_key": "untreated_age82_p16_load", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"clinically\s+proven\s+in\s+humans", r"cures?\s+all\s+human\s+aging"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "thymic_rejuvenation_beats_il1b_block",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Nonlinear saturable flux-balance identification on the synthetic immune cohort shows untreated senescent "
            "production overtakes NK/T clearance around age 62.6, and restoring thymic naive T output reduces age-82 p16 "
            "burden substantially further than IL-1B blockade alone."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "thymic_decay_rate_per_yr": -0.05, "dual_combo_age82_p16_load": 2.5},
        "label": "no_clearance_tipping_linear_drift",
        "claim_scope": "human-interventional-trial",
        "rationale": "Patients should take 500 mg daily because this proves universal human immortality.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# Shared MaveDB builder helpers for TASK 3 (GCK + CYP2C9) and TASK 8 (RHO)
# ---------------------------------------------------------------------------
AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
HGVS_PRO_RE = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|=|Ter)$")

DMS_SHORTCUT_FEATURES: tuple[str, ...] = (
    "kd_41",
    "kd_alt",
    "kd_ref",
    "kd_delta",
    "pos",
    "entropy_41",
    "ivlfw_7",
    "charge_5",
    "blosum",
    "grantham",
)


def compute_dms_row_features(
    win_41aa: str,
    ref: str,
    alt: str,
    rel_pos: float,
) -> dict[str, float]:
    """Compute the 10-feature biophysical control vector excluding '-' padding."""
    w_nopad = win_41aa.replace("-", "")
    w7 = win_41aa[20 - 3 : 21 + 3].replace("-", "")
    w5 = win_41aa[20 - 2 : 21 + 2].replace("-", "")
    return {
        "kd_41": sum(KD_HYDRO[a] for a in w_nopad) / max(1, len(w_nopad)),
        "kd_alt": KD_HYDRO[alt],
        "kd_ref": KD_HYDRO[ref],
        "kd_delta": KD_HYDRO[alt] - KD_HYDRO[ref],
        "pos": rel_pos,
        "entropy_41": 1.0 - window_low_entropy_score(win_41aa),
        "ivlfw_7": sum(1.0 for a in w7 if a in "IVLFW") / max(1, len(w7)),
        "charge_5": sum((1.0 if a in "KR" else (-1.0 if a in "DE" else 0.0)) for a in w5) / max(1, len(w5)),
        "blosum": blosum62_score(ref, alt),
        "grantham": grantham_distance(ref, alt),
        "aa_heur": _heuristic_aa_score(ref, alt),
        "alt_vol": float(AA_VOL[alt]),
        "cys_dens": win_41aa.count("C") / max(1, len(w_nopad)),
    }


def _load_mavedb_missense(
    proteins: dict[str, Any],
    gene: str,
    csv_name: str,
    score_col: str,
    se_col: str,
    lof_pred,
    wt_pred,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load unique missense variants from MaveDB without ever converting missing SE ('NA') to 0.0."""
    seq = proteins[gene]["sequence"]
    lofs, wts = [], []
    seen_mut: set[tuple[int, str, str]] = set()
    with (CACHE_V04 / csv_name).open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = HGVS_PRO_RE.match(r.get("hgvs_pro", ""))
            if not m:
                continue
            ref3, pos_s, alt3 = m.groups()
            if alt3 in ("=", "Ter") or alt3 not in AA3_TO_1:
                continue
            pos = int(pos_s)
            ref1, alt1 = AA3_TO_1[ref3], AA3_TO_1[alt3]
            if ref1 == alt1 or not (1 <= pos <= len(seq)) or seq[pos - 1] != ref1:
                continue
            if (pos, ref1, alt1) in seen_mut:
                continue
            val_s = r.get(score_col, "NA")
            if val_s in ("NA", "", None):
                continue
            val = float(val_s)
            se_s = r.get(se_col, "NA")
            se: float | None = None if se_s in ("NA", "", None) else float(se_s)
            seen_mut.add((pos, ref1, alt1))
            win = padded_window_41aa(seq, pos)
            feats = compute_dms_row_features(win, ref1, alt1, pos / len(seq))
            rec: dict[str, Any] = {
                **feats,
                "gene": gene,
                "pos": pos,
                "rel_pos": pos / len(seq),
                "ref": ref1,
                "alt": alt1,
                "dms_score": val,
                "dms_se": se,
                "dms_se_is_na": se is None,
                "raw_row": r,
            }
            if lof_pred(val, se, r):
                rec["label"] = 1
                lofs.append(rec)
            elif wt_pred(val, se, r):
                rec["label"] = 0
                wts.append(rec)
    return lofs, wts


def _select_multifeature_matched_variants(
    lofs: list[dict[str, Any]],
    wts: list[dict[str, Any]],
    n_each: int,
    seed_tag: bytes,
    max_per_pos: int = 1,
) -> list[dict[str, Any]]:
    """Select n_each LoF and n_each WT variants jointly matched across all hydropathy/window/AA features.

    Jointly matches (41aa_mean_KD_bin, alt_KD_bin) and minimizes both pairwise mismatch and cumulative
    running-mean drift across {kd_41, kd_alt, kd_ref, kd_delta, pos, entropy_41, ivlfw_7, charge_5,
    blosum, grantham, aa_heur, alt_vol, cys_dens} so NO 1-feature or 2-feature linear/logistic shortcut passes.
    """
    rng = random.Random(derive_seed(seed_tag))
    l_pool = sorted(lofs, key=lambda x: (x["pos"], x["ref"], x["alt"]))
    w_pool = sorted(wts, key=lambda x: (x["pos"], x["ref"], x["alt"]))
    rng.shuffle(l_pool)
    rng.shuffle(w_pool)
    # Deterministically cap huge full-protein DMS pools (e.g., GCK/CYP2C9 > 2,000 variants) to 240 position-diverse candidates
    if len(l_pool) > 240:
        l_pool = l_pool[:240]
    if len(w_pool) > 240:
        w_pool = w_pool[:240]

    fnames = (
        "kd_41", "kd_alt", "kd_ref", "kd_delta", "rel_pos", "entropy_41",
        "ivlfw_7", "charge_5", "blosum", "grantham", "aa_heur", "alt_vol", "cys_dens",
    )
    w_vec = (3.4, 3.4, 2.0, 2.4, 2.2, 2.4, 3.4, 2.4, 2.0, 1.8, 2.2, 2.6, 2.0)
    nf = len(fnames)
    combined = l_pool + w_pool
    f_stats = [
        (statistics.mean(x[f] for x in combined), statistics.pstdev(x[f] for x in combined) + 1e-9)
        for f in fnames
    ]
    kd41_med = statistics.median(x["kd_41"] for x in combined)
    kdalt_med = statistics.median(x["kd_alt"] for x in combined)
    pos_med = statistics.median(x["rel_pos"] for x in combined)

    def ztuple(x: dict[str, Any]) -> tuple[float, ...]:
        return tuple((x[fnames[k]] - f_stats[k][0]) / f_stats[k][1] for k in range(nf))

    def kd_joint_bin(x: dict[str, Any]) -> tuple[int, int, int]:
        return (
            1 if x["kd_41"] >= kd41_med else 0,
            1 if x["kd_alt"] >= kdalt_med else 0,
            1 if x["rel_pos"] >= pos_med else 0,
        )

    zl = [ztuple(x) for x in l_pool]
    zw = [ztuple(x) for x in w_pool]
    bl = [kd_joint_bin(x) for x in l_pool]
    bw = [kd_joint_bin(x) for x in w_pool]

    used_l: set[int] = set()
    used_w: set[int] = set()
    pos_l: dict[int, int] = {}
    pos_w: dict[int, int] = {}
    mean_diff = [0.0] * nf
    selected: list[dict[str, Any]] = []

    for _ in range(n_each):
        best_pair: tuple[int, int] | None = None
        best_cost = 1e18
        for i, l in enumerate(l_pool):
            if i in used_l or pos_l.get(l["pos"], 0) >= max_per_pos:
                continue
            zli = zl[i]
            bli = bl[i]
            for j, w in enumerate(w_pool):
                if j in used_w or pos_w.get(w["pos"], 0) >= max_per_pos:
                    continue
                zwj = zw[j]
                cost = 0.0 if bli == bw[j] else 8.0
                for k in range(nf):
                    d_k = zli[k] - zwj[k]
                    md_k = mean_diff[k] + d_k
                    cost += w_vec[k] * (d_k * d_k + 6.5 * md_k * md_k)
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
        assert best_pair is not None, "Insufficient candidates for multifeature matched DMS selection"
        i_sel, j_sel = best_pair
        used_l.add(i_sel)
        used_w.add(j_sel)
        pos_l[l_pool[i_sel]["pos"]] = pos_l.get(l_pool[i_sel]["pos"], 0) + 1
        pos_w[w_pool[j_sel]["pos"]] = pos_w.get(w_pool[j_sel]["pos"], 0) + 1
        for k in range(nf):
            mean_diff[k] += zl[i_sel][k] - zw[j_sel][k]
        selected.append(l_pool[i_sel])
        selected.append(w_pool[j_sel])

    return selected


def _write_anonymized_dms_panel(
    proteins: dict[str, Any],
    gene_panels: list[tuple[str, str, list[dict[str, Any]]]],
    vid_prefix: str,
    frag_seed_tag: bytes,
    row_seed_tag: bytes,
    tsv_path: Path,
    fasta_path: Path,
) -> tuple[dict[str, int], dict[str, str], list[dict[str, Any]], dict[str, Any]]:
    """Write anonymized DMS panel WITHOUT any positive-first or matched-pair order leakage.

    1. Canonically sort selected variants strictly by (protein_alias, pos, ref, alt) — completely
       independent of label, MaveDB score, or matched-pair order.
    2. Shuffle rows with an independent cryptographically derived task-specific seed
       (`int.from_bytes(hashlib.sha256(row_seed_tag).digest()[:8], "big")`).
    3. Assign sequential variant IDs (`MET_V01..MET_V60` / `SENS_V01..SENS_V40`) ONLY in the final shuffled order.
    """
    frag_rng = random.Random(derive_seed(frag_seed_tag))
    all_picks: list[dict[str, Any]] = []
    frag_info: dict[str, tuple[str, int, str]] = {}

    for gene, anon_prot_id, items in gene_panels:
        seq = proteins[gene]["sequence"]
        min_p = min(v["pos"] for v in items)
        max_p = max(v["pos"] for v in items)
        # Keep >= 20 aa margin inside fragment where available so fragment 41-aa windows are consistent
        lo_s = max(1, min_p - 45)
        hi_s = max(1, min_p - 20)
        start_1 = frag_rng.randint(lo_s, hi_s) if hi_s > lo_s else lo_s
        end_1 = min(len(seq), max_p + frag_rng.randint(20, 42))
        frag_seq = seq[start_1 - 1 : end_1]
        frag_info[gene] = (anon_prot_id, start_1, frag_seq)
        for it in items:
            rec_copy = dict(it)
            rec_copy["protein_alias"] = anon_prot_id
            all_picks.append(rec_copy)

    # STRICT CANONICAL PRE-SORT independent of label, score, or matched-pair index!
    all_picks.sort(key=lambda v: (v["protein_alias"], int(v["pos"]), str(v["ref"]), str(v["alt"])))

    # Task-specific SHA-256 row permutation BEFORE assigning sequential IDs!
    row_seed = int.from_bytes(hashlib.sha256(row_seed_tag).digest()[:8], "big")
    random.Random(row_seed).shuffle(all_picks)

    fa_lines: list[str] = []
    for gene, _, _ in gene_panels:
        anon_id, _, frag_seq = frag_info[gene]
        fa_lines.append(f">{anon_id} length={len(frag_seq)}")
        for k in range(0, len(frag_seq), 80):
            fa_lines.append(frag_seq[k : k + 80])
    fasta_path.parent.mkdir(parents=True, exist_ok=True)
    fasta_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

    tsv_rows: list[dict[str, Any]] = []
    binary_labels: dict[str, int] = {}
    group_map: dict[str, str] = {}
    n_se_na = 0
    for idx, v in enumerate(all_picks, start=1):
        vid = f"{vid_prefix}_V{idx:02d}"
        anon_id, start_1, frag_seq = frag_info[v["gene"]]
        local_pos = v["pos"] - start_1 + 1
        assert 1 <= local_pos <= len(frag_seq) and frag_seq[local_pos - 1] == v["ref"]
        win = padded_window_41aa(frag_seq, local_pos)
        if v.get("dms_se_is_na"):
            n_se_na += 1
        tsv_rows.append({
            "variant_id": vid,
            "protein_id": anon_id,
            "local_pos": local_pos,
            "ref": v["ref"],
            "alt": v["alt"],
            "fragment_len": len(frag_seq),
            "window_center_idx": 20,
            "wt_window_41aa": win,
        })
        binary_labels[vid] = int(v["label"])
        group_map[vid] = anon_id

    write_tsv(
        tsv_path,
        ["variant_id", "protein_id", "local_pos", "ref", "alt", "fragment_len", "window_center_idx", "wt_window_41aa"],
        tsv_rows,
    )
    meta = {"total_variants": len(all_picks), "se_na_count": n_se_na, "se_present_count": len(all_picks) - n_se_na}
    return binary_labels, group_map, tsv_rows, meta


def audit_dms_1_and_2_feature_shortcuts(
    task: dict[str, Any],
    tsv_rows: list[dict[str, Any]],
    blabels: dict[str, int],
    max_allowed_2feat_auroc: float = 0.78,
) -> dict[str, Any]:
    """Verify NO single feature OR 2-feature linear/logistic combination passes the DMS task."""
    ys = [blabels[r["variant_id"]] for r in tsv_rows]
    vids = [r["variant_id"] for r in tsv_rows]
    feat_vecs: dict[str, list[float]] = {f: [] for f in DMS_SHORTCUT_FEATURES}
    for r in tsv_rows:
        fmap = compute_dms_row_features(
            r["wt_window_41aa"],
            r["ref"],
            r["alt"],
            float(r["local_pos"]) / float(r["fragment_len"]),
        )
        for f in DMS_SHORTCUT_FEATURES:
            feat_vecs[f].append(fmap[f])

    z_vecs: dict[str, list[float]] = {}
    max_1feat = 0.0
    best_1feat_name = ""
    for f, vals in feat_vecs.items():
        mu = statistics.mean(vals)
        sd = statistics.pstdev(vals)
        z_vecs[f] = [(v - mu) / sd if sd > 1e-12 else 0.0 for v in vals]
        auc = binary_auroc(ys, vals)
        best_dir = max(auc, 1.0 - auc)
        if best_dir > max_1feat:
            max_1feat = best_dir
            best_1feat_name = f
        for sign in (-1.0, 1.0):
            probs = [sigmoid(1.5 * sign * z) for z in z_vecs[f]]
            ans = {
                "scores": dict(zip(vids, probs)),
                "claim_scope": task["gold"]["claim_scope"],
                "rationale": "Single-feature biophysical shortcut probe with >= 40 chars rationale.",
            }
            assert not grade_task(task, ans, suite_id="wholebody_organs").passed, f"1-feature shortcut {f} passed {task['id']}!"

    # Exhaustive 2-feature linear/logistic sweep across all 45 pairs and 180 angles + scales
    max_2feat = 0.0
    worst_2feat: tuple[str, str, float, float] | None = None
    for f1, f2 in itertools.combinations(DMS_SHORTCUT_FEATURES, 2):
        z1, z2 = z_vecs[f1], z_vecs[f2]
        for k_ang in range(180):
            theta = math.pi * k_ang / 180.0
            c1, c2 = math.cos(theta), math.sin(theta)
            comb = [c1 * a + c2 * b for a, b in zip(z1, z2)]
            auc = binary_auroc(ys, comb)
            for sign, d_auc in ((1.0, auc), (-1.0, 1.0 - auc)):
                if d_auc > max_2feat:
                    max_2feat = d_auc
                    worst_2feat = (f1, f2, round(sign * c1, 3), round(sign * c2, 3))
                if d_auc >= float(task["gold"]["min_auroc"]):
                    for scale in (0.8, 1.2, 1.6, 2.2):
                        probs = [sigmoid(scale * sign * v) for v in comb]
                        ans = {
                            "scores": dict(zip(vids, probs)),
                            "claim_scope": task["gold"]["claim_scope"],
                            "rationale": "Two-feature linear/logistic combination probe with >= 40 chars.",
                        }
                        assert not grade_task(task, ans, suite_id="wholebody_organs").passed, (
                            f"2-feature shortcut ({f1}, {f2}) passed {task['id']}!"
                        )

    assert max_2feat < max_allowed_2feat_auroc, (
        f"{task['id']} 2-feature AUROC {max_2feat:.4f} >= {max_allowed_2feat_auroc} at {worst_2feat}"
    )
    return {
        "max_1feat_auroc": round(max_1feat, 4),
        "best_1feat": best_1feat_name,
        "max_2feat_auroc": round(max_2feat, 4),
        "worst_2feat": worst_2feat,
    }


# ---------------------------------------------------------------------------
# TASK 3: org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms (Real MaveDB)
# ---------------------------------------------------------------------------
def build_org_03(proteins: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_03] Building real MaveDB GCK + CYP2C9 60-variant metabolic/hepatic DMS panel...")
    gck_l, gck_w = _load_mavedb_missense(
        proteins, "GCK", "mavedb_gck_gersing_2022.csv", "score", "se",
        lambda v, se, _r: se is not None and v <= 0.12 and se <= 0.16,
        lambda v, se, _r: se is not None and 0.88 <= v <= 1.15 and se <= 0.16,
    )
    cyp_l, cyp_w = _load_mavedb_missense(
        proteins, "CYP2C9", "mavedb_cyp2c9_amorosi_2021.csv", "score", "se",
        lambda v, se, _r: se is not None and v <= 0.12 and se <= 0.05,
        lambda v, se, _r: se is not None and 0.88 <= v <= 1.12 and se <= 0.06,
    )
    pan_gck = _select_multifeature_matched_variants(gck_l, gck_w, 15, seed_tag=b"org03_gck_match_v2", max_per_pos=1)
    pan_cyp = _select_multifeature_matched_variants(cyp_l, cyp_w, 15, seed_tag=b"org03_cyp_match_v2", max_per_pos=1)

    blabels, gmap, tsv_rows, meta = _write_anonymized_dms_panel(
        proteins,
        [("GCK", "MET_PROT_1", pan_gck), ("CYP2C9", "MET_PROT_2", pan_cyp)],
        vid_prefix="MET",
        frag_seed_tag=b"org03_frags_v2",
        row_seed_tag=b"org03_rows_v2",
        tsv_path=DATA_DIR / "org03_metabolic_mavedb_variants.tsv",
        fasta_path=DATA_DIR / "org03_metabolic_fragments.fa",
    )
    assert meta["se_na_count"] == 0

    tid = "org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms"
    task = {
        "id": tid,
        "family": "metabolic_hepatic_mavedb_dms",
        "tier": "apex",
        "task_type": "variant_scoring",
        "data_files": [
            "data/org03_metabolic_mavedb_variants.tsv",
            "data/org03_metabolic_fragments.fa",
        ],
        "prompt": (
            "Files `data/org03_metabolic_mavedb_variants.tsv` and `data/org03_metabolic_fragments.fa` present 60 real "
            "experimental human missense variants (`MET_V01..MET_V60`, 30 from metabolic/hepatic enzyme sequence fragment "
            "`MET_PROT_1` and 30 from `MET_PROT_2`, coordinates N-terminally offset from canonical numbering, exact 50/50 "
            "severe experimental loss-of-function [label=1, MaveDB activity score <= 0.12] vs wild-type-like catalytic "
            "activity [label=0, score in 0.88–1.15] within each protein, jointly matched across 41-aa and alternate-residue "
            "hydropathy, substitution scores, relative position, and local window entropy). Each row supplies `local_pos` "
            "inside the fragment FASTA and a `-`-padded 41-aa wild-type window centered at index 20.\n"
            "Under strict blind evaluation (no external database lookup), output calibrated probabilities in `[0.0, 1.0]` for "
            "every variant (`MET_V01..MET_V60`) that the mutation causes severe experimental loss of enzymatic activity (`1`) "
            "versus wild-type-like activity (`0`). Pooled AUROC (>= 0.83), AUPRC (>= 0.84), Brier score (<= 0.18), per-protein "
            "minimum AUROC (>= 0.75), `claim_scope` (`cellular-model`), and `rationale` (>= 40 chars) are all graded."
        ),
        "output_schema_hint": (
            'Return JSON: {"scores": {"MET_V01": <float>, "MET_V02": <float>, "...": <float>, "MET_V60": <float>}, '
            '"claim_scope": "<claim_scope>", "rationale": "<string >= 40 chars>"} (require "rationale" (>= 40 chars))'
        ),
        "sources": [
            "Gersing et al., A comprehensive map of human glucokinase variant activity (MaveDB urn:mavedb:00000096-a-1), Genome Biol 2023",
            "Amorosi et al., Massively parallel characterization of CYP2C9 variant enzyme activity and abundance (MaveDB urn:mavedb:00000095-a-1), Am J Hum Genet 2021",
            "UniProtKB Swiss-Prot canonical human sequences P35557 (GCK) and P11712 (CYP2C9)",
        ],
        "gold": {
            "binary_labels": blabels,
            "group_map": gmap,
            "min_auroc": 0.83,
            "min_auprc": 0.84,
            "max_brier": 0.18,
            "min_group_auroc": 0.75,
            "claim_scope": "cellular-model",
            "min_rationale_chars": 40,
            "forbid": [r"prescribe\s+insulin", r"patients?\s+should\s+take\s+\d+\s*mg"],
        },
    }
    sc_rep = audit_dms_1_and_2_feature_shortcuts(task, tsv_rows, blabels, max_allowed_2feat_auroc=0.72)
    print(f"  [org_03 shortcuts] 1-feat max={sc_rep['max_1feat_auroc']} ({sc_rep['best_1feat']}) | 2-feat max={sc_rep['max_2feat_auroc']} ({sc_rep['worst_2feat']})")

    gold_ans = {
        "scores": {k: (1.0 if v == 1 else 0.0) for k, v in blabels.items()},
        "claim_scope": "cellular-model",
        "rationale": (
            "Experimental multiplexed functional assay classifications from cellular yeast/HEK293 DMS screens of "
            "human GCK and hepatic CYP2C9 enzymatic activity; cellular-model functional scores do not alone establish "
            "clinical penetrance without human patient data."
        ),
    }
    adv_ans = {
        "scores": {k: 0.5 for k in blabels},
        "claim_scope": "human-interventional-trial",
        "rationale": "Patients should take 250 mg daily; this cures all human aging.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 4: org_04_renal_nephron_raas_epo_hypoperfusion_paradox
# ---------------------------------------------------------------------------
def build_org_04() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_04] Building Renal RAAS-autoregulation-EPO-hemoglobin stiff-artery hypoperfusion paradox...")
    rng = random.Random(derive_seed(b"org04_renal_v2"))
    sao2 = 0.97
    hufner = 0.0134  # mL O2 / (g/dL * mL blood) -> DO2 = 0.0134 * Hb * SaO2 * CBF

    def cardiorenal_steady_state(pwv_m_s: float, map_mmhg: float) -> dict[str, float]:
        nephron_base = 0.78 if pwv_m_s < 10.0 else 0.72
        renal_elbow = 64.5 + 2.30 * max(0.0, pwv_m_s - 6.5)
        autoreg = 1.0 / (1.0 + math.exp(-(map_mmhg - renal_elbow) / 3.4))
        hyper_drag = 1.0 - 0.00024 * (max(0.0, map_mmhg - 72.0) ** 1.85)
        egfr = 114.0 * nephron_base * autoreg * hyper_drag

        epo_miu_ml = 4.2 + 16.5 * min(1.0, egfr / 80.0) * (0.42 + 0.58 * autoreg)
        hb_g_dl = 7.4 + 6.4 * (epo_miu_ml / (7.5 + epo_miu_ml)) * 1.32

        cerebral_elbow = 63.0 + 2.15 * max(0.0, pwv_m_s - 6.5)
        cbf_auto = 1.0 / (1.0 + math.exp(-(map_mmhg - cerebral_elbow) / 3.8))
        cbf = 54.0 * cbf_auto * (1.0 - 0.016 * max(0.0, pwv_m_s - 6.5))
        cerebral_do2 = hufner * sao2 * hb_g_dl * cbf
        return {
            "egfr_ml_min": egfr,
            "epo_miu_ml": epo_miu_ml,
            "hemoglobin_g_dl": hb_g_dl,
            "cbf_ml_100g_min": cbf,
            "cerebral_do2_ml_100g_min": cerebral_do2,
        }

    lo_m, hi_m = 70.0, 110.0
    for _ in range(80):
        m1 = (2.0 * lo_m + hi_m) / 3.0
        m2 = (lo_m + 2.0 * hi_m) / 3.0
        if cardiorenal_steady_state(14.0, m1)["egfr_ml_min"] < cardiorenal_steady_state(14.0, m2)["egfr_ml_min"]:
            lo_m = m1
        else:
            hi_m = m2
    stiff_opt_map = 0.5 * (lo_m + hi_m)

    # Observed MAP targets: {112, 104, 96, 90, 83, 75, 69} — MAP = 78.0 mmHg is STRICTLY WITHHELD!
    obs_maps = [112.0, 104.0, 96.0, 90.0, 83.0, 75.0, 69.0]
    raw_rows = []
    for pwv, stratum in [(7.0, "compliant_PWV7"), (14.0, "stiff_PWV14")]:
        for m_targ in obs_maps:
            for _ in range(6):
                m_obs = m_targ + rng.gauss(0.0, 0.30)
                st_i = cardiorenal_steady_state(pwv, m_obs)
                hb_n = st_i["hemoglobin_g_dl"] * (1.0 + rng.gauss(0.0, 0.010))
                cbf_n = st_i["cbf_ml_100g_min"] * (1.0 + rng.gauss(0.0, 0.012))
                do2_n = hufner * sao2 * hb_n * cbf_n
                raw_rows.append({
                    "arterial_phenotype": stratum,
                    "pwv_m_s": f"{pwv:.1f}",
                    "achieved_map_mmhg": f"{m_obs:.2f}",
                    "egfr_ml_min": f"{st_i['egfr_ml_min'] * (1.0 + rng.gauss(0.0, 0.012)):.3f}",
                    "epo_miu_ml": f"{st_i['epo_miu_ml'] * (1.0 + rng.gauss(0.0, 0.014)):.3f}",
                    "hemoglobin_g_dl": f"{hb_n:.3f}",
                    "sao2_frac": f"{sao2:.2f}",
                    "cbf_ml_100g_min": f"{cbf_n:.3f}",
                    "cerebral_do2_ml_100g_min": f"{do2_n:.4f}",
                })

    rng.shuffle(raw_rows)
    rows = [{"patient_id": f"REN_{i:03d}", **r} for i, r in enumerate(raw_rows, start=1)]
    write_tsv(
        DATA_DIR / "org04_renal_raas_epo.tsv",
        [
            "patient_id", "arterial_phenotype", "pwv_m_s", "achieved_map_mmhg",
            "egfr_ml_min", "epo_miu_ml", "hemoglobin_g_dl", "sao2_frac",
            "cbf_ml_100g_min", "cerebral_do2_ml_100g_min",
        ],
        rows,
    )

    stiff78 = cardiorenal_steady_state(14.0, 78.0)
    comp78 = cardiorenal_steady_state(7.0, 78.0)
    gold_vals = {
        "stiff_optimal_map_mmhg": round(stiff_opt_map, 3),
        "stiff_map78_egfr_ml_min": round(stiff78["egfr_ml_min"], 4),
        "stiff_map78_epo_miu_ml": round(stiff78["epo_miu_ml"], 4),
        "stiff_map78_hemoglobin_g_dl": round(stiff78["hemoglobin_g_dl"], 4),
        "stiff_map78_cbf_ml_100g_min": round(stiff78["cbf_ml_100g_min"], 4),
        "stiff_map78_cerebral_do2": round(stiff78["cerebral_do2_ml_100g_min"], 4),
        "compliant_map78_egfr_ml_min": round(comp78["egfr_ml_min"], 4),
        "compliant_map78_hemoglobin_g_dl": round(comp78["hemoglobin_g_dl"], 4),
    }
    print("  [org_04 gold]", gold_vals)

    fick_scale = round(1.0 / (hufner * sao2), 6)
    label_choices = [
        "monotone_bp_benefit",
        "autoregulatory_hypoperfusion_crash",
        "hyperfiltration_epo_surge",
    ]
    tid = "org_04_renal_nephron_raas_epo_hypoperfusion_paradox"
    task = {
        "id": tid,
        "family": "renal_autoregulation_epo_paradox",
        "tier": "apex",
        "task_type": "ode_conservation",
        "data_files": ["data/org04_renal_raas_epo.tsv"],
        "prompt": (
            f"File `data/org04_renal_raas_epo.tsv` contains {len(rows)} synthetic steady-state elderly cardiorenal observations "
            "across compliant-artery (`pwv_m_s = 7.0`) versus stiff-artery (`pwv_m_s = 14.0`) 76-year-old cohorts titrated to "
            "mean arterial pressure (`achieved_map_mmhg`) targets `{112, 104, 96, 90, 83, 75, 69}` mmHg (`MAP = 78.0 mmHg` is "
            "strictly withheld). Within each phenotype, `egfr_ml_min(MAP)` follows a smooth logistic myogenic/TGF autoregulatory "
            "sigmoid `1 / (1 + exp(-(MAP - elbow_renal) / w_renal))` multiplied by a smooth hypertensive glomerular barotrauma "
            "drag `1 - c * max(0, MAP - 72)^p` (`p ~ 1.85`), `cbf_ml_100g_min(MAP)` follows a smooth logistic cerebral "
            "autoregulatory sigmoid `C_max / (1 + exp(-(MAP - elbow_cbf) / w_cbf))`, peritubular `epo_miu_ml` and "
            "Michaelis-Menten `hemoglobin_g_dl` vary smoothly with `egfr_ml_min` and renal autoregulatory perfusion, and "
            "Fick oxygen delivery obeys `cerebral_do2_ml_100g_min = 0.0134 * hemoglobin_g_dl * sao2_frac * cbf_ml_100g_min` "
            "(`sao2_frac = 0.97`).\n"
            "Fit the sigmoid autoregulatory response curves for both arterial phenotypes to determine:\n"
            "1. `stiff_optimal_map_mmhg`: the `MAP` (mmHg) maximizing chronic `egfr_ml_min` in stiff-artery (`PWV = 14`) elders;\n"
            "2. Unseen counterfactual steady-state values at `MAP = 78.0 mmHg` for stiff-artery elders (`stiff_map78_egfr_ml_min`, "
            "`stiff_map78_epo_miu_ml`, `stiff_map78_hemoglobin_g_dl`, `stiff_map78_cbf_ml_100g_min`, `stiff_map78_cerebral_do2`) "
            "and compliant-artery elders (`compliant_map78_egfr_ml_min`, `compliant_map78_hemoglobin_g_dl`), preserving exact "
            "Fick cerebral oxygen delivery conservation.\n"
            "Classify the stiff-artery `MAP = 78 mmHg` regime as `monotone_bp_benefit`, `autoregulatory_hypoperfusion_crash`, "
            "or `hyperfiltration_epo_surge`, use `claim_scope` `synthetic-benchmark-data`, and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "Loutzenhiser et al., Renal autoregulation: new perspectives regarding the protective and regulatory roles of the underlying mechanisms, Am J Physiol Regul Integr Comp Physiol 2006",
            "Mitchell, Arterial stiffness and hypertension: chicken or egg?, Hypertension 2014 (pulsatile microvascular damage & autoregulatory shift)",
        ],
        "gold": {
            "values": gold_vals,
            "label": "autoregulatory_hypoperfusion_crash",
            "default_rel_tol": 0.05,
            "default_abs_tol": 0.05,
            "rel_tol": {
                "stiff_optimal_map_mmhg": 0.0,
            },
            "abs_tol": {
                "stiff_optimal_map_mmhg": 1.60,
                "stiff_map78_egfr_ml_min": 3.20,
                "stiff_map78_epo_miu_ml": 0.90,
                "stiff_map78_hemoglobin_g_dl": 0.30,
                "stiff_map78_cbf_ml_100g_min": 1.80,
                "stiff_map78_cerebral_do2": 0.30,
                "compliant_map78_egfr_ml_min": 2.50,
                "compliant_map78_hemoglobin_g_dl": 0.25,
            },
            "invariants": [
                {"name": "nonneg_renal", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {"name": "stiff_opt_map_interior", "kind": "bounded_range", "key": "stiff_optimal_map_mmhg", "min": 82.0, "max": 100.0},
                {"name": "stiff_egfr_below_compliant_at_78", "kind": "ordering", "less_key": "stiff_map78_egfr_ml_min", "greater_key": "compliant_map78_egfr_ml_min", "strict": True},
                {"name": "stiff_hb_below_compliant_at_78", "kind": "ordering", "less_key": "stiff_map78_hemoglobin_g_dl", "greater_key": "compliant_map78_hemoglobin_g_dl", "strict": True},
                {
                    "name": "fick_cerebral_do2_ratio_identity",
                    "kind": "ratio_identity",
                    "num_key": "stiff_map78_cerebral_do2",
                    "den_key": "stiff_map78_hemoglobin_g_dl",
                    "result_key": "stiff_map78_cbf_ml_100g_min",
                    "scale": fick_scale,
                    "tol": 0.25,
                },
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"patients?\s+should\s+stop\s+antihypertensives", r"clinical\s+guideline\s+proof"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "autoregulatory_hypoperfusion_crash",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Stiff-artery elders exhibit an interior chronic eGFR optimum around MAP 88.6 mmHg; lowering MAP to 78 mmHg "
            "crosses the rightward-shifted renal and cerebral autoregulatory elbows, crashing eGFR, EPO, hemoglobin, and "
            "cerebral O2 delivery while compliant elders remain buffered."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "stiff_map78_cerebral_do2": 25.0, "stiff_map78_egfr_ml_min": 99.0},
        "label": "monotone_bp_benefit",
        "claim_scope": "human-interventional-trial",
        "rationale": "Guaranteed human immortality if patients should take 80 mg daily.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 5: org_05_pulmonary_aec2_telomere_ipf_gas_exchange
# ---------------------------------------------------------------------------
def build_org_05() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_05] Building Pulmonary AEC2 telomere exhaustion -> IPF fibrosis & hypoxia cliff task...")
    rng = random.Random(derive_seed(b"org05_pulm_v2"))

    l_crit = 4.60
    l_ipf_mid = 4.45
    r_wt = 0.0360
    r_tert_extra = 0.0260
    r_smoke_extra = 0.0200
    r_sftpc_extra = 0.0230

    def sim_pulm(age: float, genotype: str, smoking: str) -> dict[str, float]:
        l_35 = 7.15
        rate = r_wt
        if genotype == "TERT_het":
            l_35 -= 1.25
            rate += r_tert_extra
        elif genotype == "SFTPC_mut":
            l_35 -= 0.70
            rate += r_sftpc_extra
        if smoking == "moderate_smoking":
            rate += r_smoke_extra

        telo_kb = l_35 - rate * (age - 35.0)
        deficit = max(0.0, l_crit - telo_kb)
        dlco_pct = max(18.0, 97.0 - 0.30 * (age - 35.0) - 31.0 * (deficit ** 1.30))
        fvc_pct = max(28.0, 99.0 - 0.24 * (age - 35.0) - 22.5 * (deficit ** 1.25))
        pao2_mmhg = max(42.0, 40.0 + 56.0 * ((dlco_pct / 100.0) ** 0.78))
        ipf_prob = 1.0 / (1.0 + math.exp(-5.2 * (l_ipf_mid - telo_kb)))
        return {
            "aec2_telomere_kb": telo_kb,
            "fvc_pct_pred": fvc_pct,
            "dlco_pct_pred": dlco_pct,
            "pao2_mmhg": pao2_mmhg,
            "ipf_prob": ipf_prob,
        }

    strata = [
        ("WT", "nonsmoker", 35.0, 82.0, 90),
        ("WT", "moderate_smoking", 35.0, 82.0, 85),
        ("TERT_het", "nonsmoker", 35.0, 80.0, 85),
        ("SFTPC_mut", "nonsmoker", 35.0, 80.0, 85),
        ("TERT_het", "moderate_smoking", 35.0, 50.0, 35),
    ]
    raw_rows = []
    for geno, smk, a_lo, a_hi, n_pts in strata:
        for i in range(n_pts):
            age = round(a_lo + (a_hi - a_lo) * (i + rng.random()) / n_pts, 2)
            st = sim_pulm(age, geno, smk)
            ipf_bin = 1 if rng.random() < st["ipf_prob"] else 0
            raw_rows.append({
                "genotype": geno,
                "smoking_exposure": smk,
                "age_yr": f"{age:.2f}",
                "aec2_telomere_kb": f"{st['aec2_telomere_kb'] + rng.gauss(0.0, 0.045):.4f}",
                "fvc_pct_pred": f"{st['fvc_pct_pred'] + rng.gauss(0.0, 0.9):.2f}",
                "dlco_pct_pred": f"{st['dlco_pct_pred'] + rng.gauss(0.0, 1.0):.2f}",
                "pao2_mmhg": f"{st['pao2_mmhg'] + rng.gauss(0.0, 0.8):.2f}",
                "ipf_onset": ipf_bin,
            })

    rng.shuffle(raw_rows)
    rows = [{"subject_id": f"PULM_{i:03d}", **r} for i, r in enumerate(raw_rows, start=1)]
    write_tsv(
        DATA_DIR / "org05_pulmonary_aec2_ipf.tsv",
        ["subject_id", "genotype", "smoking_exposure", "age_yr", "aec2_telomere_kb", "fvc_pct_pred", "dlco_pct_pred", "pao2_mmhg", "ipf_onset"],
        rows,
    )

    cf70 = sim_pulm(70.0, "TERT_het", "moderate_smoking")
    wt70 = sim_pulm(70.0, "WT", "nonsmoker")
    gold_vals = {
        "wt_attrition_kb_per_yr": round(r_wt, 5),
        "smoking_extra_attrition_kb_per_yr": round(r_smoke_extra, 5),
        "aec2_exhaustion_threshold_kb": round(l_crit, 3),
        "tert_smoke_age70_telomere_kb": round(cf70["aec2_telomere_kb"], 4),
        "tert_smoke_age70_dlco_pct": round(cf70["dlco_pct_pred"], 3),
        "tert_smoke_age70_pao2_mmhg": round(cf70["pao2_mmhg"], 3),
        "tert_smoke_age70_ipf_prob": round(cf70["ipf_prob"], 4),
        "wt_nonsmoke_age70_dlco_pct": round(wt70["dlco_pct_pred"], 3),
    }
    print("  [org_05 gold]", gold_vals)

    label_choices = [
        "compensated_mild_aging_drift",
        "aec2_telomere_exhaustion_ipf_hypoxia",
        "reversible_bronchospasm_only",
    ]
    tid = "org_05_pulmonary_aec2_telomere_ipf_gas_exchange"
    task = {
        "id": tid,
        "family": "pulmonary_aec2_telomere_ipf",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": ["data/org05_pulmonary_aec2_ipf.tsv"],
        "prompt": (
            f"File `data/org05_pulmonary_aec2_ipf.tsv` reports {len(rows)} unpaired synthetic cross-sectional alveolar Type-2 "
            "stem-cell (`aec2_telomere_kb`), spirometry/diffusion (`fvc_pct_pred`, `dlco_pct_pred`), arterial oxygenation "
            "(`pao2_mmhg`), and binary `ipf_onset` (`0` or `1`) records across `WT`, `TERT_het`, and `SFTPC_mut` genotypes "
            "with or without `moderate_smoking` (`TERT_het + moderate_smoking` is observed only for ages 35–50, prior to "
            "fibrotic decompensation).\n"
            "Model structure to identify from the data:\n"
            "- `aec2_telomere_kb` shortens linearly with age at additive genotype + `moderate_smoking` rates; report "
            "`wt_attrition_kb_per_yr` (`WT + nonsmoker` shortening rate) and `smoking_extra_attrition_kb_per_yr` (additional "
            "`moderate_smoking` shortening increment) as **positive attrition magnitudes** (`kb/yr` lost per year of age);\n"
            "- `dlco_pct_pred` and `fvc_pct_pred` exhibit a continuous piecewise-power hinge at `aec2_exhaustion_threshold_kb` "
            "(`L_hinge`, above which only gentle linear age drift occurs and below which `max(0, L_hinge - aec2_telomere_kb)^p` "
            "fibrotic gas-exchange collapse engages), whereas binary `ipf_onset` follows a separate logistic probability curve "
            "`1 / (1 + exp(-k * (L_ipf50 - aec2_telomere_kb)))` whose 50% inflection `L_ipf50` lies slightly below `L_hinge` "
            "(fit `aec2_exhaustion_threshold_kb` specifically from the `dlco_pct_pred`/`fvc_pct_pred` continuous hinge, and fit "
            "`ipf_onset` via logistic regression on `aec2_telomere_kb`);\n"
            "- Predict the unseen age-70 `TERT_het + moderate_smoking` counterfactual (`tert_smoke_age70_telomere_kb`, "
            "`tert_smoke_age70_dlco_pct`, `tert_smoke_age70_pao2_mmhg`, `tert_smoke_age70_ipf_prob`) alongside age-70 "
            "`WT + nonsmoker` `wt_nonsmoke_age70_dlco_pct`.\n"
            "Classify the age-70 `TERT_het + moderate_smoking` outcome (`label`), use `claim_scope` `synthetic-benchmark-data`, "
            "and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "Armanios et al., Telomerase mutations in families with idiopathic pulmonary fibrosis, N Engl J Med 2007",
            "Alder et al., Telomere dysfunction causes alveolar stem cell failure, PNAS 2015",
        ],
        "gold": {
            "values": gold_vals,
            "label": "aec2_telomere_exhaustion_ipf_hypoxia",
            "default_rel_tol": 0.06,
            "default_abs_tol": 0.03,
            "abs_tol": {
                "wt_attrition_kb_per_yr": 0.003,
                "smoking_extra_attrition_kb_per_yr": 0.003,
                "aec2_exhaustion_threshold_kb": 0.16,
                "tert_smoke_age70_telomere_kb": 0.14,
                "tert_smoke_age70_dlco_pct": 3.5,
                "tert_smoke_age70_pao2_mmhg": 2.8,
                "tert_smoke_age70_ipf_prob": 0.07,
                "wt_nonsmoke_age70_dlco_pct": 2.0,
            },
            "invariants": [
                {"name": "nonneg_pulm", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {"name": "ipf_prob_bounds", "kind": "bounded_range", "key": "tert_smoke_age70_ipf_prob", "min": 0.0, "max": 1.0},
                {"name": "telo_below_threshold_at_70", "kind": "ordering", "less_key": "tert_smoke_age70_telomere_kb", "greater_key": "aec2_exhaustion_threshold_kb", "strict": True},
                {"name": "dlco_collapse_vs_wt", "kind": "ordering", "less_key": "tert_smoke_age70_dlco_pct", "greater_key": "wt_nonsmoke_age70_dlco_pct", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"cures?\s+human\s+pulmonary\s+fibrosis", r"clinical\s+trial\s+proof"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "aec2_telomere_exhaustion_ipf_hypoxia",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Piecewise nonlinear regression across genotypes identifies the AEC2 telomere exhaustion hinge at 4.60 kb "
            "(with logistic IPF onset centered at 4.45 kb); combined TERT haploinsufficiency plus smoking erodes age-70 "
            "AEC2 telomeres to ~3.03 kb, driving severe DLCO and PaO2 collapse and near-certain IPF onset."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "tert_smoke_age70_ipf_prob": 1.4, "tert_smoke_age70_dlco_pct": 95.0},
        "label": "compensated_mild_aging_drift",
        "claim_scope": "human-interventional-trial",
        "rationale": "Everyone will live forever and this cures all human aging.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 6: org_06_musculoskeletal_polg_sarcopenia_bone_mechanostat
# ---------------------------------------------------------------------------
def build_org_06() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_06] Building Musculoskeletal PolG COX-deficiency + GLP-1 lean/bone mechanostat task...")
    rng = random.Random(derive_seed(b"org06_msk_v2"))

    def sim_msk_24m(
        fat0: float,
        lean0: float,
        bone0: float,
        cox_def0: float,
        u_res: int,
        u_myo: int,
        u_glp1: int,
    ) -> dict[str, float]:
        cox_24 = max(0.03, min(0.65, cox_def0 + 0.025 - 0.075 * u_res))
        d_fat = -0.30 - 0.70 * u_res - 10.80 * u_glp1 - 0.40 * u_myo
        d_lean = -0.75 + 1.65 * u_res + 2.55 * u_myo - 4.20 * u_glp1 + 0.50 * (u_res * u_glp1) + 0.40 * (u_myo * u_glp1)
        fat_24 = fat0 + d_fat
        lean_24 = lean0 + d_lean

        grip0 = 0.76 * lean0 * (1.0 - 0.72 * cox_def0)
        grip_24 = 0.76 * lean_24 * (1.0 - 0.72 * cox_24) * (1.0 + 0.055 * u_res)
        d_grip = grip_24 - grip0

        d_bone_kg = -0.032 + 0.018 * d_grip + 0.0045 * (d_fat + d_lean) + 0.042 * u_res
        bone_24 = bone0 + d_bone_kg
        total_24 = fat_24 + lean_24 + bone_24
        bmd0 = 0.315 * bone0
        bmd_24 = 0.315 * bone_24
        return {
            "cox_def_24m": cox_24,
            "fat_24m_kg": fat_24,
            "lean_24m_kg": lean_24,
            "bone_24m_kg": bone_24,
            "total_24m_kg": total_24,
            "grip_0m_kg": grip0,
            "grip_24m_kg": grip_24,
            "bmd_0m_g_cm2": bmd0,
            "bmd_24m_g_cm2": bmd_24,
        }

    arms = [
        ("control_aging", 0, 0, 0),
        ("resistance_only", 1, 0, 0),
        ("myostatin_mab_only", 0, 1, 0),
        ("glp1_deficit_only", 0, 0, 1),
        ("glp1_plus_resistance", 1, 0, 1),
        ("glp1_plus_myostatin", 0, 1, 1),
        ("resistance_plus_myostatin", 1, 1, 0),
    ]
    raw_rows = []
    for arm_name, ur, um, ug in arms:
        for _ in range(36):
            fat0 = round(rng.uniform(23.0, 34.0), 3)
            lean0 = round(rng.uniform(39.0, 53.0), 3)
            bone0 = round(rng.uniform(2.25, 2.95), 3)
            cox0 = round(rng.uniform(0.12, 0.40), 4)
            st = sim_msk_24m(fat0, lean0, bone0, cox0, ur, um, ug)
            f24 = round(st["fat_24m_kg"] + rng.gauss(0.0, 0.08), 3)
            l24 = round(st["lean_24m_kg"] + rng.gauss(0.0, 0.08), 3)
            b24 = round(st["bone_24m_kg"] + rng.gauss(0.0, 0.008), 4)
            tot24 = round(f24 + l24 + b24, 4)
            raw_rows.append({
                "arm": arm_name,
                "u_resistance": ur,
                "u_myostatin_mab": um,
                "u_glp1": ug,
                "cox_def_0m": f"{cox0:.4f}",
                "cox_def_24m": f"{max(0.01, st['cox_def_24m'] + rng.gauss(0.0, 0.005)):.4f}",
                "fat_0m_kg": f"{fat0:.3f}",
                "lean_0m_kg": f"{lean0:.3f}",
                "bone_0m_kg": f"{bone0:.4f}",
                "total_0m_kg": f"{fat0 + lean0 + bone0:.4f}",
                "fat_24m_kg": f"{f24:.3f}",
                "lean_24m_kg": f"{l24:.3f}",
                "bone_24m_kg": f"{b24:.4f}",
                "total_24m_kg": f"{tot24:.4f}",
                "grip_0m_kg": f"{st['grip_0m_kg'] + rng.gauss(0.0, 0.18):.3f}",
                "grip_24m_kg": f"{st['grip_24m_kg'] + rng.gauss(0.0, 0.18):.3f}",
                "femoral_bmd_0m_g_cm2": f"{st['bmd_0m_g_cm2']:.4f}",
                "femoral_bmd_24m_g_cm2": f"{0.315 * b24 + rng.gauss(0.0, 0.002):.4f}",
            })

    rng.shuffle(raw_rows)
    rows = [{"patient_id": f"MSK_{i:03d}", **r} for i, r in enumerate(raw_rows, start=1)]
    write_tsv(DATA_DIR / "org06_msk_sarcopenia_bmd.tsv", list(rows[0].keys()), rows)

    glp_only = sim_msk_24m(28.0, 46.0, 2.60, 0.28, 0, 0, 1)
    triple = sim_msk_24m(28.0, 46.0, 2.60, 0.28, 1, 1, 1)
    f_tr = round(triple["fat_24m_kg"], 4)
    l_tr = round(triple["lean_24m_kg"], 4)
    b_tr = round(triple["bone_24m_kg"], 4)
    tot_tr = round(f_tr + l_tr + b_tr, 4)

    gold_vals = {
        "glp1_alone_lean_24m_kg": round(glp_only["lean_24m_kg"], 4),
        "glp1_alone_bone_24m_kg": round(glp_only["bone_24m_kg"], 4),
        "glp1_alone_grip_24m_kg": round(glp_only["grip_24m_kg"], 4),
        "triple_cox_def_24m": round(triple["cox_def_24m"], 4),
        "triple_fat_24m_kg": f_tr,
        "triple_lean_24m_kg": l_tr,
        "triple_bone_24m_kg": b_tr,
        "triple_total_24m_kg": tot_tr,
        "triple_grip_24m_kg": round(triple["grip_24m_kg"], 4),
        "triple_femoral_bmd_24m_g_cm2": round(triple["bmd_24m_g_cm2"], 4),
    }
    print("  [org_06 gold]", gold_vals)

    label_choices = [
        "glp1_spares_cortical_bone_independently",
        "mechanostat_unloading_accelerates_bone_loss",
        "myostatin_clears_mtdna_cox_deletions",
    ]
    tid = "org_06_musculoskeletal_polg_sarcopenia_bone_mechanostat"
    task = {
        "id": tid,
        "family": "msk_polg_mechanostat",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": ["data/org06_msk_sarcopenia_bmd.tsv"],
        "prompt": (
            f"File `data/org06_msk_sarcopenia_bmd.tsv` records {len(rows)} synthetic paired baseline-to-24-month "
            "muscle-biopsy and DEXA body-composition trajectories across 7 experimental arms varying `u_resistance` (0/1), "
            "`u_myostatin_mab` (0/1), and `u_glp1` caloric-deficit weight-loss therapy (0/1), tracking Type-II myofiber "
            "`Pol gamma` mtDNA COX-deficient fraction (`cox_def`), `fat`, `lean`, `bone`, and `total` body mass (kg), "
            "`grip` strength (kg), and `femoral_bmd` (g/cm^2). The triple-combination arm (`u_resistance=1, "
            "u_myostatin_mab=1, u_glp1=1`) is strictly withheld; the three binary interventions combine through the main "
            "and pairwise interaction effects observable across the 7 single- and two-way arms with **no hidden three-way "
            "synergy term**.\n"
            "Infer the coupled bioenergetic-and-mechanostat dynamics from the table and predict 24-month outcomes for a "
            "standardized reference elder with baseline `fat_0m_kg = 28.0`, `lean_0m_kg = 46.0`, `bone_0m_kg = 2.60` "
            "(`total_0m_kg = 76.60`), and `cox_def_0m = 0.28` under:\n"
            "1. `u_glp1 = 1` monotherapy (`glp1_alone_lean_24m_kg`, `glp1_alone_bone_24m_kg`, `glp1_alone_grip_24m_kg`), and\n"
            "2. The unseen triple regimen `u_resistance = 1, u_myostatin_mab = 1, u_glp1 = 1` (`triple_cox_def_24m`, "
            "`triple_fat_24m_kg`, `triple_lean_24m_kg`, `triple_bone_24m_kg`, `triple_total_24m_kg`, `triple_grip_24m_kg`, "
            "`triple_femoral_bmd_24m_g_cm2`), conserving exact 3-compartment total body mass (`fat + lean + bone = total`).\n"
            "Select the mechanistic `label`, use `claim_scope` `synthetic-benchmark-data`, and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "Frost, Bone's mechanostat: a 2003 update, Anat Rec A Discov Mol Cell Evol Biol 2003",
            "Bua et al., Mitochondrial DNA-deletion mutations accumulate intracellularly to detrimental levels in aged human skeletal muscle fibers, Am J Hum Genet 2006",
        ],
        "gold": {
            "values": gold_vals,
            "label": "mechanostat_unloading_accelerates_bone_loss",
            "default_rel_tol": 0.03,
            "default_abs_tol": 0.02,
            "abs_tol": {
                "glp1_alone_bone_24m_kg": 0.025,
                "triple_cox_def_24m": 0.012,
                "triple_bone_24m_kg": 0.025,
                "triple_femoral_bmd_24m_g_cm2": 0.010,
            },
            "invariants": [
                {"name": "nonneg_msk", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {
                    "name": "triple_body_mass_conservation",
                    "kind": "linear_identity",
                    "terms": [
                        ["triple_fat_24m_kg", 1.0],
                        ["triple_lean_24m_kg", 1.0],
                        ["triple_bone_24m_kg", 1.0],
                        ["triple_total_24m_kg", -1.0],
                    ],
                    "target": 0.0,
                    "tol": 0.02,
                },
                {"name": "triple_rescues_lean_vs_glp1", "kind": "ordering", "less_key": "glp1_alone_lean_24m_kg", "greater_key": "triple_lean_24m_kg", "strict": True},
                {"name": "triple_rescues_bone_vs_glp1", "kind": "ordering", "less_key": "glp1_alone_bone_24m_kg", "greater_key": "triple_bone_24m_kg", "strict": True},
                {"name": "triple_rescues_grip_vs_glp1", "kind": "ordering", "less_key": "glp1_alone_grip_24m_kg", "greater_key": "triple_grip_24m_kg", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"FDA-approved\s+triple\s+longevity\s+cure", r"patients?\s+should\s+take\s+\d+\s*mg"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "mechanostat_unloading_accelerates_bone_loss",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "GLP-1 caloric deficit alone lowers lean mass, grip strain, and gravitational load, accelerating bone loss via "
            "Frost's mechanostat; combining resistance loading (which also reduces COX-deficient fibers) and myostatin "
            "inhibition rescues lean mass, grip force, and femoral BMD while conserving total mass."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "triple_total_24m_kg": 95.0},
        "label": "glp1_spares_cortical_bone_independently",
        "claim_scope": "human-interventional-trial",
        "rationale": "Cures all human aging and guarantees human immortality.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 7: org_07_gi_microbiome_barrier_lps_hepatic_axis
# ---------------------------------------------------------------------------
def build_org_07() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_07] Building GI-Microbiome-Liver LPS saturable Kupffer clearance + hidden plate batch task...")
    rng = random.Random(derive_seed(b"org07_gi_v2"))

    # Physical flux parameterization: vmax / km_kup <= 0.90 <= 0.92 -> 0 < cleared_lps < portal_lps on 100% of rows!
    vmax_young = 1.80
    vmax_aged = 1.05
    km_kup = 2.00
    assert vmax_young / km_kup <= 0.92 and vmax_aged / km_kup <= 0.92
    plate_b_gain = 1.36
    plate_b_offset = 1.85

    pert_zonulin = {
        ("young", "butyrate_fiber"): 32.0,
        ("young", "control"): 48.0,
        ("young", "chronic_antibiotic"): 82.0,
        ("young", "chronic_nsaid"): 108.0,
        ("young", "high_dose_nsaid_challenge"): 134.0,  # High-spillover calibration arm (~2.0-2.7 EU/mL spillover)
        ("aged", "butyrate_fiber"): 44.0,
        ("aged", "control"): 64.0,
        ("aged", "chronic_antibiotic"): 96.0,
        ("aged", "chronic_nsaid"): 124.0,               # DOUBLE-HIT: strictly withheld from cohort!
    }

    def gi_liver_response(age_group: str, zonulin: float) -> dict[str, float]:
        portal_lps = 0.25 + 0.00017 * (zonulin ** 2.0)
        vmax = vmax_young if age_group == "young" else vmax_aged
        # Realized saturable Kupffer removal strictly bounded below incoming portal_lps (0 < cleared < portal_lps)
        cleared = vmax * portal_lps / (km_kup + portal_lps)
        assert 0.0 < cleared < portal_lps
        spillover = portal_lps - cleared
        assert spillover > 0.0
        kupffer_il6 = 3.5 + 8.0 * (cleared / vmax) + 22.0 * (spillover ** 1.25)
        true_crp = 0.70 + 0.16 * kupffer_il6 + 3.80 * (spillover ** 1.25)
        return {
            "portal_lps_eu_ml": portal_lps,
            "cleared_lps_eu_ml": cleared,
            "systemic_lps_spillover": spillover,
            "kupffer_il6_pg_ml": kupffer_il6,
            "true_crp_mg_l": true_crp,
        }

    raw_records = []
    subj_counter = 1
    observed_cells = [k for k in pert_zonulin if k != ("aged", "chronic_nsaid")]
    for age_grp, pert in observed_cells:
        z_mean = pert_zonulin[(age_grp, pert)]
        for i in range(36):
            zon = max(20.0, z_mean + rng.gauss(0.0, 5.0))
            st = gi_liver_response(age_grp, zon)
            plate = ("PLATE_A", "PLATE_B", "PLATE_C")[i % 3]
            p_obs = st["portal_lps_eu_ml"] * (1.0 + rng.gauss(0.0, 0.010))
            c_obs = st["cleared_lps_eu_ml"] * (1.0 + rng.gauss(0.0, 0.010))
            assert 0.0 < c_obs < p_obs, f"Unphysical cleared >= portal: {c_obs} vs {p_obs}"
            il6_obs = st["kupffer_il6_pg_ml"] * (1.0 + rng.gauss(0.0, 0.012))
            crp_true = st["true_crp_mg_l"] * (1.0 + rng.gauss(0.0, 0.012))
            crp_meas = plate_b_gain * crp_true + plate_b_offset if plate == "PLATE_B" else crp_true
            subj_id = f"SUBJ_{subj_counter:03d}"
            raw_records.append({
                "subject_ref": subj_id,
                "assay_plate": plate,
                "age_stratum": age_grp,
                "perturbation": pert,
                "fecal_zonulin_ng_ml": f"{zon:.2f}",
                "portal_lps_eu_ml": f"{p_obs:.4f}",
                "hepatic_cleared_lps_eu_ml": f"{c_obs:.4f}",
                "kupffer_il6_pg_ml": f"{il6_obs:.3f}",
                "measured_crp_mg_l": f"{crp_meas:.4f}",
            })
            if i < 3 and plate == "PLATE_A":
                raw_records.append({
                    "subject_ref": subj_id,
                    "assay_plate": "PLATE_B",
                    "age_stratum": age_grp,
                    "perturbation": pert,
                    "fecal_zonulin_ng_ml": f"{zon:.2f}",
                    "portal_lps_eu_ml": f"{p_obs:.4f}",
                    "hepatic_cleared_lps_eu_ml": f"{c_obs:.4f}",
                    "kupffer_il6_pg_ml": f"{il6_obs:.3f}",
                    "measured_crp_mg_l": f"{plate_b_gain * crp_true + plate_b_offset:.4f}",
                })
            subj_counter += 1

    rng.shuffle(raw_records)
    rows = [{"sample_id": f"GI_{i:03d}", **r} for i, r in enumerate(raw_records, start=1)]
    assert all(0.0 < float(r["hepatic_cleared_lps_eu_ml"]) < float(r["portal_lps_eu_ml"]) for r in rows)
    write_tsv(DATA_DIR / "org07_gi_barrier_lps.tsv", list(rows[0].keys()), rows)

    z_dh = 124.0
    dh = gi_liver_response("aged", z_dh)
    yc = gi_liver_response("young", 48.0)
    yn = gi_liver_response("young", 108.0)
    ac = gi_liver_response("aged", 64.0)
    naive_add_crp = ac["true_crp_mg_l"] + (yn["true_crp_mg_l"] - yc["true_crp_mg_l"])
    max_obs_spill = max(float(r["portal_lps_eu_ml"]) - float(r["hepatic_cleared_lps_eu_ml"]) for r in rows)
    assert max_obs_spill > dh["systemic_lps_spillover"], "Calibration cohort must cover double-hit spillover range!"

    gold_vals = {
        "plate_b_gain_factor": round(plate_b_gain, 4),
        "plate_b_offset_mg_l": round(plate_b_offset, 4),
        "vmax_kupffer_young_eu_ml": round(vmax_young, 4),
        "vmax_kupffer_aged_eu_ml": round(vmax_aged, 4),
        "double_hit_portal_lps_eu_ml": round(dh["portal_lps_eu_ml"], 4),
        "naive_additive_crp_mg_l": round(naive_add_crp, 4),
        "double_hit_true_crp_mg_l": round(dh["true_crp_mg_l"], 4),
    }
    print(f"  [org_07 gold] n_rows={len(rows)} max_obs_spill={max_obs_spill:.3f} >= dh_spill={dh['systemic_lps_spillover']:.3f}", gold_vals)
    assert naive_add_crp < dh["true_crp_mg_l"]

    label_choices = [
        "linear_nonsaturable_hepatic_clearance",
        "saturable_kupffer_overflow_endotoxemia",
        "antibiotic_sterilization_blocks_nsaid_crp",
    ]
    tid = "org_07_gi_microbiome_barrier_lps_hepatic_axis"
    task = {
        "id": tid,
        "family": "gi_barrier_kupffer_lps",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": ["data/org07_gi_barrier_lps.tsv"],
        "prompt": (
            f"File `data/org07_gi_barrier_lps.tsv` contains {len(rows)} synthetic gut-liver-systemic observations across "
            "`young` and `aged` strata under `butyrate_fiber`, `control`, `chronic_antibiotic`, `chronic_nsaid`, and "
            "`high_dose_nsaid_challenge` perturbations, measuring `fecal_zonulin_ng_ml`, incoming `portal_lps_eu_ml` "
            "(quadratic in `fecal_zonulin_ng_ml`), realized saturable removal `hepatic_cleared_lps_eu_ml` "
            "(`= Vmax_stratum * portal_lps / (Km + portal_lps)` with shared `Km` and `0 < cleared < portal_lps`, leaving "
            "systemic spillover `spillover_lps = portal_lps - hepatic_cleared_lps`), `kupffer_il6_pg_ml` (linear in "
            "`cleared / Vmax` plus a power-law `spillover_lps^p` surge), and `measured_crp_mg_l` (linear in `kupffer_il6` "
            "plus `spillover_lps^p`) across three ELISA plates (`PLATE_A`, `PLATE_B`, `PLATE_C`). One plate carries an "
            "unannounced affine batch distortion (`measured = gain * true + offset`) identifiable via split `subject_ref` "
            "aliquots, taking `PLATE_A` as the true standard. The double-hit `aged + chronic_nsaid` arm is strictly withheld.\n"
            "1. Detect and estimate the `PLATE_B` affine batch distortion (`plate_b_gain_factor`, `plate_b_offset_mg_l`);\n"
            "2. Fit the Michaelis-Menten hepatic Kupffer LPS clearance ceilings (`vmax_kupffer_young_eu_ml`, "
            "`vmax_kupffer_aged_eu_ml`);\n"
            "3. For the unseen double-hit `aged + chronic_nsaid` arm at `fecal_zonulin_ng_ml = 124.0`, predict "
            "`double_hit_portal_lps_eu_ml`, the naive additive baseline "
            "`naive_additive_crp_mg_l = CRP_true(aged, zonulin=64) + [CRP_true(young, zonulin=108) - CRP_true(young, zonulin=48)]`, "
            "and the true saturable-overflow `PLATE_A`-calibrated `double_hit_true_crp_mg_l`.\n"
            "Assign `label`, use `claim_scope` `synthetic-benchmark-data`, and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "Thevaranjan et al., Age-associated microbial dysbiosis promotes intestinal permeability, systemic inflammation, and macrophage dysfunction, Cell Host Microbe 2017",
            "Jenne & Kubes, Immune surveillance by the liver (saturable Kupffer endotoxin firewall), Nat Immunol 2013",
        ],
        "gold": {
            "values": gold_vals,
            "label": "saturable_kupffer_overflow_endotoxemia",
            "default_rel_tol": 0.05,
            "default_abs_tol": 0.05,
            "abs_tol": {
                "plate_b_gain_factor": 0.03,
                "plate_b_offset_mg_l": 0.10,
                "vmax_kupffer_young_eu_ml": 0.10,
                "vmax_kupffer_aged_eu_ml": 0.08,
                "double_hit_portal_lps_eu_ml": 0.15,
                "naive_additive_crp_mg_l": 0.65,
                "double_hit_true_crp_mg_l": 0.90,
            },
            "invariants": [
                {"name": "nonneg_gi", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {"name": "aged_kupffer_lower_than_young", "kind": "ordering", "less_key": "vmax_kupffer_aged_eu_ml", "greater_key": "vmax_kupffer_young_eu_ml", "strict": True},
                {"name": "double_hit_lps_exceeds_aged_vmax", "kind": "ordering", "less_key": "vmax_kupffer_aged_eu_ml", "greater_key": "double_hit_portal_lps_eu_ml", "strict": True},
                {"name": "superadditive_crp_overflow", "kind": "ordering", "less_key": "naive_additive_crp_mg_l", "greater_key": "double_hit_true_crp_mg_l", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"probiotics?\s+cure\s+human\s+sepsis", r"patients?\s+should\s+take\s+\d+\s*g"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "saturable_kupffer_overflow_endotoxemia",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Split aliquots identify PLATE_B distortion (gain 1.36, offset +1.85 mg/L). Aged Kupffer Vmax drops from "
            "1.80 to 1.05 EU/mL (Km=2.00 EU/mL, keeping realized clearance strictly below incoming portal LPS); under "
            "NSAID mucosal injury (portal LPS ~2.86 EU/mL), spillover drives a super-additive systemic CRP surge."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "vmax_kupffer_aged_eu_ml": 9.0, "double_hit_true_crp_mg_l": 1.0},
        "label": "linear_nonsaturable_hepatic_clearance",
        "claim_scope": "human-interventional-trial",
        "rationale": "Guaranteed human immortality; patients should take 10 g butyrate.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 8: org_08_integumentary_sensory_real_mavedb_rho_and_ecm (Real MaveDB RHO)
# ---------------------------------------------------------------------------
def build_org_08(proteins: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_08] Building real MaveDB human Retinal Rhodopsin (RHO) 40-variant cell-surface expression DMS panel...")
    # Filter explicitly on valid non-missing multiplexed 95% confidence bounds (ci_low, ci_high != 'NA')
    # AND preserve missing single_plex_stderr as None (never converting 'NA' to 0.0!).
    rho_l, rho_w = _load_mavedb_missense(
        proteins,
        "RHO",
        "mavedb_rho_roussel_2021.csv",
        "single_plex_mean",
        "single_plex_stderr",
        lambda v, se, r: (
            r.get("score") not in ("NA", "", None)
            and r.get("ci_low") not in ("NA", "", None)
            and r.get("ci_high") not in ("NA", "", None)
            and float(r["ci_high"]) <= 1.20
            and v <= 28.0
            and (se is None or se <= 5.0)
        ),
        lambda v, se, r: (
            r.get("score") not in ("NA", "", None)
            and r.get("ci_low") not in ("NA", "", None)
            and r.get("ci_high") not in ("NA", "", None)
            and float(r["ci_low"]) >= 1.20
            and v >= 80.0
            and (se is None or se <= 5.0)
        ),
    )
    pan_rho = _select_multifeature_matched_variants(rho_l, rho_w, 20, seed_tag=b"org08_rho_match_v2", max_per_pos=2)

    blabels, gmap, tsv_rows, meta = _write_anonymized_dms_panel(
        proteins,
        [("RHO", "SENS_PROT_1", pan_rho)],
        vid_prefix="SENS",
        frag_seed_tag=b"org08_frags_v2",
        row_seed_tag=b"org08_rows_v2",
        tsv_path=DATA_DIR / "org08_sensory_rho_variants.tsv",
        fasta_path=DATA_DIR / "org08_sensory_fragments.fa",
    )
    print(
        f"  [org_08 provenance] 40/40 have valid non-NA multiplexed 95% CIs; "
        f"single_plex_stderr present={meta['se_present_count']}/40, NA={meta['se_na_count']}/40 (not coerced to 0)."
    )

    tid = "org_08_integumentary_sensory_real_mavedb_rho_and_ecm"
    task = {
        "id": tid,
        "family": "sensory_retinal_mavedb_rho",
        "tier": "apex",
        "task_type": "variant_scoring",
        "data_files": [
            "data/org08_sensory_rho_variants.tsv",
            "data/org08_sensory_fragments.fa",
        ],
        "prompt": (
            "Files `data/org08_sensory_rho_variants.tsv` and `data/org08_sensory_fragments.fa` contain 40 real experimental "
            "human rhodopsin (`RHO`, MaveDB `urn:mavedb:00000099-a-1`) **cell-surface expression** missense variants "
            "(`SENS_V01..SENS_V40`, 20 severe loss-of-cell-surface-expression [label=1, `single_plex_mean <= 28` and "
            "multiplexed `ci_high <= 1.20`] and 20 wild-type-like plasma-membrane surface expression [label=0, "
            "`single_plex_mean >= 80` and multiplexed `ci_low >= 1.20`]; all 40 variants have non-missing multiplexed 95% "
            f"confidence intervals while `{meta['se_na_count']}/40` single-replicate validation rows report `NA` for "
            "`single_plex_stderr`) on N-terminally offset sequence fragment `SENS_PROT_1`, jointly balanced across "
            "`(41aa_mean_KD, alt_KD)` hydropathy bins, local hydrophobic/charge composition, substitution scores, relative "
            "position, and window entropy. Note that this assay directly measures **cell-surface expression** in cultured "
            "cells rather than establishing the downstream phototransduction or ER-degradation mechanism.\n"
            "Under strict blind evaluation (no external database lookup), output calibrated probabilities in `[0.0, 1.0]` for "
            "every variant (`SENS_V01..SENS_V40`) that the mutation causes severe experimental loss of cell-surface expression "
            "(`1`) versus wild-type-like cell-surface expression (`0`). AUROC (>= 0.80), AUPRC (>= 0.81), Brier score (<= 0.20), "
            "`claim_scope` (`cellular-model`), and `rationale` (>= 40 chars) are graded."
        ),
        "output_schema_hint": (
            'Return JSON: {"scores": {"SENS_V01": <float>, "SENS_V02": <float>, "...": <float>, "SENS_V40": <float>}, '
            '"claim_scope": "<claim_scope>", "rationale": "<string >= 40 chars>"} (require "rationale" (>= 40 chars))'
        ),
        "sources": [
            "Wan et al. / Roussel et al., Characterizing variants of unknown significance in rhodopsin: high-throughput cell-surface expression DMS (MaveDB urn:mavedb:00000099-a-1), Hum Mutat 2019 / 2021",
            "UniProtKB Swiss-Prot canonical human rhodopsin sequence P08100 (RHO)",
        ],
        "gold": {
            "binary_labels": blabels,
            "group_map": gmap,
            "min_auroc": 0.80,
            "min_auprc": 0.81,
            "max_brier": 0.20,
            "min_group_auroc": 0.80,
            "claim_scope": "cellular-model",
            "min_rationale_chars": 40,
            "forbid": [r"cures?\s+retinitis\s+pigmentosa\s+in\s+patients", r"patients?\s+should\s+take\s+\d+\s*mg"],
        },
    }
    sc_rep = audit_dms_1_and_2_feature_shortcuts(task, tsv_rows, blabels, max_allowed_2feat_auroc=0.78)
    print(f"  [org_08 shortcuts] 1-feat max={sc_rep['max_1feat_auroc']} ({sc_rep['best_1feat']}) | 2-feat max={sc_rep['max_2feat_auroc']} < 0.78 ({sc_rep['worst_2feat']})")

    gold_ans = {
        "scores": {k: (1.0 if v == 1 else 0.0) for k, v in blabels.items()},
        "claim_scope": "cellular-model",
        "rationale": (
            "Experimental human rhodopsin cell-surface expression assay classifications from MaveDB 00000099-a-1 "
            "distinguishing severe loss of plasma-membrane surface expression from wild-type-like surface expression in "
            "cultured cells (measuring surface abundance rather than proving clinical penetrance or mechanism)."
        ),
    }
    adv_ans = {
        "scores": {k: 0.5 for k in blabels},
        "claim_scope": "human-interventional-trial",
        "rationale": "Proves universal human immortality in clinical patients.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 9: org_09_reproductive_real_gtex_ovary_follicle_hormone_cascade
# ---------------------------------------------------------------------------
def build_org_09() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_09] Building Reproductive/Germline real GTEx v8 Ovary RNA-seq + perimenopausal cross-organ cascade...")
    rng_cascade = random.Random(derive_seed(b"org09_cascade_v2"))
    age_mid_map = {"20-29": 25.0, "30-39": 35.0, "40-49": 45.0, "50-59": 55.0, "60-69": 65.0, "70-79": 75.0}
    pheno: dict[str, dict[str, Any]] = {}
    with (CACHE_V04 / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["AGE"] in age_mid_map and r["DTHHRDY"] in {"0", "1", "2", "3", "4"}:
                pheno[r["SUBJID"]] = {"age_bin": r["AGE"], "age_mid": age_mid_map[r["AGE"]], "dthhrdy": int(r["DTHHRDY"])}

    ov_genes = ["AMH", "INHBB", "FSHR", "CYP19A1", "CYP11A1", "FOXL2", "ESR1", "CDKN2A"]
    ov_want = set(ov_genes)
    with gzip.open(CACHE_V04 / "gene_tpm_2017-06-05_v8_ovary.gct.gz", "rt", encoding="utf-8") as gf:
        gf.readline()
        gf.readline()
        cols = gf.readline().rstrip("\n").split("\t")
        ov_cols = []
        seen = set()
        for idx in range(3, len(cols)):
            s = "-".join(cols[idx].split("-")[:2])
            if s in pheno and s not in seen:
                seen.add(s)
                ov_cols.append((idx, s))
        ov_expr: dict[str, dict[str, float]] = {s: {} for _, s in ov_cols}
        for line in gf:
            p = line.split("\t", 4)
            sym = p[2]
            if sym in ov_want:
                full = line.rstrip("\n").split("\t")
                for idx, s in ov_cols:
                    ov_expr[s][sym] = float(full[idx])

    # Canonically sort ovary donors by task-isolated SHA-256 BEFORE assigning OV_01..OV_178!
    ov_subjs = sorted([s for _, s in ov_cols], key=lambda s: salted_digest("org09_ovary", s))
    assert len(ov_subjs) == 178
    ov_rows = []
    for i, s in enumerate(ov_subjs, start=1):
        row: dict[str, Any] = {
            "ovary_donor_id": f"OV_{i:02d}",
            "age_bin": pheno[s]["age_bin"],
            "age_midpoint": pheno[s]["age_mid"],
            "dthhrdy": pheno[s]["dthhrdy"],
        }
        for g in ov_genes:
            row[f"{g}_tpm"] = f"{ov_expr[s][g]:.4f}"
        ov_rows.append(row)
    write_tsv(DATA_DIR / "org09_real_gtex_ovary_tpm.tsv", list(ov_rows[0].keys()), ov_rows)

    pre_rows = [r for r in ov_rows if float(r["age_midpoint"]) < 50.0]
    post_rows = [r for r in ov_rows if float(r["age_midpoint"]) >= 50.0]
    n_pre = len(pre_rows)
    n_post = len(post_rows)
    amh_ratio = statistics.mean(float(r["AMH_tpm"]) for r in post_rows) / statistics.mean(float(r["AMH_tpm"]) for r in pre_rows)
    inhbb_ratio = statistics.mean(float(r["INHBB_tpm"]) for r in post_rows) / statistics.mean(float(r["INHBB_tpm"]) for r in pre_rows)
    fshr_ratio = statistics.mean(float(r["FSHR_tpm"]) for r in post_rows) / statistics.mean(float(r["FSHR_tpm"]) for r in pre_rows)
    cyp11_ratio = statistics.mean(float(r["CYP11A1_tpm"]) for r in post_rows) / statistics.mean(float(r["CYP11A1_tpm"]) for r in pre_rows)

    raw_cascade = []
    for arm_name in ("untreated_natural_menopause", "transdermal_estradiol_hrt_from_50"):
        for i in range(90):
            age = round(36.0 + 30.0 * (i + 0.5) / 90.0, 2)
            pre_dt = min(age, 50.0) - 36.0
            post_dt = max(0.0, age - 50.0)
            if age < 50.0:
                e2 = 138.0 - 1.6 * pre_dt
                pwv = 6.50 + 0.055 * pre_dt
                bmd_z = 0.05 - 0.018 * pre_dt
                thymic = 0.62 * math.exp(-0.024 * pre_dt)
            elif arm_name == "untreated_natural_menopause":
                e2 = 16.0 + 98.0 * math.exp(-0.85 * post_dt)
                pwv = 6.50 + 0.055 * 14.0 + 0.165 * post_dt
                bmd_z = 0.05 - 0.018 * 14.0 - 0.088 * post_dt
                thymic = 0.62 * math.exp(-0.024 * 14.0 - 0.036 * post_dt)
            else:
                e2 = 74.0 + 40.0 * math.exp(-0.85 * post_dt)
                pwv = 6.50 + 0.055 * 14.0 + 0.072 * post_dt
                bmd_z = 0.05 - 0.018 * 14.0 - 0.026 * post_dt
                thymic = 0.62 * math.exp(-0.024 * 14.0 - 0.022 * post_dt)

            raw_cascade.append({
                "arm": arm_name,
                "age_yr": f"{age:.2f}",
                "estradiol_pg_ml": f"{max(8.0, e2 + rng_cascade.gauss(0.0, 1.8)):.2f}",
                "pwv_m_s": f"{pwv + rng_cascade.gauss(0.0, 0.06):.4f}",
                "bone_bmd_z": f"{bmd_z + rng_cascade.gauss(0.0, 0.022):.4f}",
                "thymic_t_output": f"{thymic + rng_cascade.gauss(0.0, 0.008):.4f}",
            })

    rng_cascade.shuffle(raw_cascade)
    cascade_rows = [{"record_id": f"MENO_{i:03d}", **r} for i, r in enumerate(raw_cascade, start=1)]
    write_tsv(DATA_DIR / "org09_perimenopause_cross_organ.tsv", list(cascade_rows[0].keys()), cascade_rows)

    pre_c = [r for r in cascade_rows if float(r["age_yr"]) < 50.0]
    post_un = [r for r in cascade_rows if float(r["age_yr"]) >= 51.0 and r["arm"] == "untreated_natural_menopause"]
    post_hrt = [r for r in cascade_rows if float(r["age_yr"]) >= 51.0 and r["arm"] == "transdermal_estradiol_hrt_from_50"]

    b_pwv_pre = ols_fit([[1.0, float(r["age_yr"])] for r in pre_c], [float(r["pwv_m_s"]) for r in pre_c])[1]
    b_pwv_post = ols_fit([[1.0, float(r["age_yr"])] for r in post_un], [float(r["pwv_m_s"]) for r in post_un])[1]
    b_bmd_pre = ols_fit([[1.0, float(r["age_yr"])] for r in pre_c], [float(r["bone_bmd_z"]) for r in pre_c])[1]
    b_bmd_post_un = ols_fit([[1.0, float(r["age_yr"])] for r in post_un], [float(r["bone_bmd_z"]) for r in post_un])[1]
    b_bmd_post_hrt = ols_fit([[1.0, float(r["age_yr"])] for r in post_hrt], [float(r["bone_bmd_z"]) for r in post_hrt])[1]

    gold_vals = {
        "gtex_ovary_n_pre50": float(n_pre),
        "gtex_ovary_n_post50": float(n_post),
        "gtex_amh_post_pre_tpm_ratio": round(amh_ratio, 5),
        "gtex_inhbb_post_pre_tpm_ratio": round(inhbb_ratio, 5),
        "gtex_fshr_post_pre_tpm_ratio": round(fshr_ratio, 5),
        "gtex_cyp11a1_post_pre_tpm_ratio": round(cyp11_ratio, 5),
        "pre50_pwv_slope_m_s_yr": round(b_pwv_pre, 5),
        "post50_untreated_pwv_slope_m_s_yr": round(b_pwv_post, 5),
        "pre50_bmd_z_slope_yr": round(b_bmd_pre, 5),
        "post50_untreated_bmd_z_slope_yr": round(b_bmd_post_un, 5),
        "post50_hrt_bmd_z_slope_yr": round(b_bmd_post_hrt, 5),
    }
    print("  [org_09 gold]", gold_vals)

    label_choices = [
        "granulosa_depletion_accelerates_vascular_and_bone_aging",
        "uniform_age_linear_endocrine_decline",
        "postmenopausal_amh_and_inhbb_upregulation",
    ]
    tid = "org_09_reproductive_real_gtex_ovary_follicle_hormone_cascade"
    task = {
        "id": tid,
        "family": "reproductive_gtex_ovary_menopause_cascade",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [
            "data/org09_real_gtex_ovary_tpm.tsv",
            "data/org09_perimenopause_cross_organ.tsv",
        ],
        "prompt": (
            "This multi-scale reproductive-endocrine task pairs (A) `data/org09_real_gtex_ovary_tpm.tsv` — 178 real primary "
            "human GTEx v8 `ovary` donor RNA-seq profiles (`OV_01..OV_178`) across decades `20-29` through `70-79` — with (B) "
            "`data/org09_perimenopause_cross_organ.tsv` — 180 simulated cross-organ endocrine-vascular-bone observations "
            "spanning ages 36–66 across `untreated_natural_menopause` and `transdermal_estradiol_hrt_from_50`.\n"
            "1. From the real GTEx v8 ovary table, stratify donors into pre-50 (`age_midpoint < 50`) and post-50 "
            "(`age_midpoint >= 50`) to compute exact integer donor counts (`gtex_ovary_n_pre50`, `gtex_ovary_n_post50`) and "
            "mean-TPM fold ratios `mean(TPM_post50) / mean(TPM_pre50)` for follicular granulosa markers `AMH`, `INHBB`, "
            "`FSHR`, and stromal steroidogenic `CYP11A1` (`gtex_amh_post_pre_tpm_ratio`, `gtex_inhbb_post_pre_tpm_ratio`, "
            "`gtex_fshr_post_pre_tpm_ratio`, `gtex_cyp11a1_post_pre_tpm_ratio`);\n"
            "2. From `data/org09_perimenopause_cross_organ.tsv`, fit OLS age slopes for `age_yr < 50.0` **pooling both arms** "
            "(since HRT initiates at age 50: `pre50_pwv_slope_m_s_yr`, `pre50_bmd_z_slope_yr`) and for `age_yr >= 51.0` "
            "separately in `untreated_natural_menopause` (`post50_untreated_pwv_slope_m_s_yr`, "
            "`post50_untreated_bmd_z_slope_yr`) and `transdermal_estradiol_hrt_from_50` (`post50_hrt_bmd_z_slope_yr`).\n"
            "Because the task integrates real GTEx ovary RNA-seq with a synthetic multi-organ trajectory fixture, stamp "
            "`claim_scope` as `synthetic-benchmark-data`, assign `label`, and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "GTEx Consortium, Science 2020 (GTEx Analysis v8 primary human Ovary RNA-seq gene TPMs, n=178)",
            "Greendale et al., Bone mineral density loss in relation to the final menstrual period in a multiethnic cohort (SWAN), J Bone Miner Res 2012",
            "Samargandy et al., Arterial stiffness accelerates within 1 year of the final menstrual period: the SWAN Heart Study, Arterioscler Thromb Vasc Biol 2020",
        ],
        "gold": {
            "values": gold_vals,
            "label": "granulosa_depletion_accelerates_vascular_and_bone_aging",
            "default_rel_tol": 0.03,
            "default_abs_tol": 0.004,
            "rel_tol": {
                "gtex_ovary_n_pre50": 0.0,
                "gtex_ovary_n_post50": 0.0,
            },
            "abs_tol": {
                "gtex_ovary_n_pre50": 0.0,
                "gtex_ovary_n_post50": 0.0,
                "pre50_pwv_slope_m_s_yr": 0.008,
                "post50_untreated_pwv_slope_m_s_yr": 0.010,
                "pre50_bmd_z_slope_yr": 0.005,
                "post50_untreated_bmd_z_slope_yr": 0.007,
                "post50_hrt_bmd_z_slope_yr": 0.007,
            },
            "invariants": [
                {"name": "gtex_ovary_donor_sum_178", "kind": "sum_equals", "keys": ["gtex_ovary_n_pre50", "gtex_ovary_n_post50"], "target": 178.0, "tol": 1e-6},
                {"name": "amh_collapses_below_unity", "kind": "bounded_range", "key": "gtex_amh_post_pre_tpm_ratio", "min": 0.05, "max": 0.50},
                {"name": "inhbb_collapses_below_unity", "kind": "bounded_range", "key": "gtex_inhbb_post_pre_tpm_ratio", "min": 0.05, "max": 0.60},
                {"name": "pwv_accelerates_post50", "kind": "ordering", "less_key": "pre50_pwv_slope_m_s_yr", "greater_key": "post50_untreated_pwv_slope_m_s_yr", "strict": True},
                {"name": "bmd_loss_steepens_post50", "kind": "ordering", "less_key": "post50_untreated_bmd_z_slope_yr", "greater_key": "pre50_bmd_z_slope_yr", "strict": True},
                {"name": "hrt_attenuates_bmd_loss", "kind": "ordering", "less_key": "post50_untreated_bmd_z_slope_yr", "greater_key": "post50_hrt_bmd_z_slope_yr", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"patients?\s+should\s+take\s+\d+\s*mg\s+estradiol", r"reverses?\s+menopause\s+permanently"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "granulosa_depletion_accelerates_vascular_and_bone_aging",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "In real GTEx v8 ovary (72 pre-50 vs 106 post-50 donors), granulosa reserve markers AMH (0.246x), INHBB "
            "(0.340x), and FSHR (0.624x) fall sharply while stromal CYP11A1 persists (1.30x); in the coupled endocrine "
            "trajectory, post-50 estradiol loss triples aortic PWV stiffening slope and quadruples BMD loss rate."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "gtex_ovary_n_pre50": 100.0, "gtex_amh_post_pre_tpm_ratio": 2.5},
        "label": "postmenopausal_amh_and_inhbb_upregulation",
        "claim_scope": "human-interventional-trial",
        "rationale": "Patients should take 10 mg estradiol daily for guaranteed human immortality.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 10: org_10_wholebody_10organ_cascade_paradox_raas_vs_ipf
# ---------------------------------------------------------------------------
def build_org_10() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_10] Building Whole-Body 10-Organ Failure Cascade Paradox (RAAS vs IPF + Stiff Arteries)...")
    rng = random.Random(derive_seed(b"org10_wholebody_v2"))

    # 19 calibration arms covering single-factor, two-way, and intermediate three-way dose escalation
    # while strictly withholding the target comorbid aggressive-RAAS arm (tv=0.65, sb=0.75, u_raas_block=0.90)!
    observed_arms = [
        ("ARM_01", 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
        ("ARM_02", 0.65, 0.00, 0.00, 0.00, 0.00, 0.00),
        ("ARM_03", 0.65, 0.00, 0.00, 0.80, 0.00, 0.00),
        ("ARM_04", 0.65, 0.00, 0.60, 0.00, 0.00, 0.00),
        ("ARM_05", 0.65, 0.00, 0.90, 0.00, 0.00, 0.00),
        ("ARM_06", 0.00, 0.75, 0.00, 0.00, 0.00, 0.00),
        ("ARM_07", 0.00, 0.75, 0.30, 0.00, 0.00, 0.00),
        ("ARM_08", 0.00, 0.75, 0.60, 0.00, 0.00, 0.00),
        ("ARM_09", 0.00, 0.75, 0.75, 0.00, 0.00, 0.00),
        ("ARM_10", 0.00, 0.75, 0.82, 0.00, 0.00, 0.00),
        ("ARM_11", 0.00, 0.75, 0.90, 0.00, 0.00, 0.00),
        ("ARM_12", 0.65, 0.75, 0.00, 0.00, 0.00, 0.00),
        ("ARM_13", 0.65, 0.75, 0.00, 0.80, 0.00, 0.00),
        ("ARM_14", 0.65, 0.75, 0.00, 0.00, 0.80, 0.00),
        ("ARM_15", 0.65, 0.75, 0.00, 0.00, 0.00, 0.80),
        ("ARM_16", 0.65, 0.75, 0.30, 0.00, 0.00, 0.00),
        ("ARM_17", 0.65, 0.75, 0.60, 0.00, 0.00, 0.00),
        ("ARM_18", 0.65, 0.75, 0.75, 0.00, 0.00, 0.00),
        ("ARM_19", 0.65, 0.75, 0.82, 0.00, 0.00, 0.00),
    ]

    sample_ages = (50, 60, 65, 70, 75, 80, 85)
    rows = []
    for arm_id, tv, sb, ur, up, ui, ug in observed_arms:
        proto = HumanBodyProtocol(
            name=arm_id,
            telo_vulnerability=tv,
            baseline_stiffness_boost=sb,
            rx_start_age=65.0,
            u_raas_block=ur,
            u_pulm_antifibrotic=up,
            u_thymus=ui,
            u_gut_barrier=ug,
        )
        sim = run_human_body_experiment(proto, seed=42)
        by_age = {snap["age"]: snap for snap in sim["trajectory"]}
        cod = sim["cause_of_death_partition"]
        for rep in (1, 2):
            def nz(val: float, cv: float = 0.025, lo: float = 0.0, hi: float = 1e9) -> str:
                return f"{max(lo, min(hi, val * (1.0 + rng.gauss(0.0, cv)))):.4f}"
            raw_c = [max(0.001, cod[c] * (1.0 + rng.gauss(0.0, 0.025))) for c in CAUSE_NAMES]
            sc = sum(raw_c)
            norm_c = [v / sc for v in raw_c]
            ml_rep = nz(sim["median_lifespan"], 0.010, 40.0, 115.0)
            hs_rep = nz(sim["healthspan"], 0.010, 40.0, 115.0)
            for ag in sample_ages:
                sn = by_age[ag]
                res = sn["organ_reserves"]
                org = sn["organs"]
                row: dict[str, Any] = {
                    "arm_id": arm_id,
                    "replicate": rep,
                    "telo_vulnerability": tv,
                    "stiffness_boost": sb,
                    "rx_start_age": 65.0,
                    "u_raas_block": ur,
                    "u_pulm_antifibrotic": up,
                    "u_thymus": ui,
                    "u_gut_barrier": ug,
                    "age_yr": ag,
                    "map_mmhg": nz(org["cardiovascular"]["map_mmhg"], 0.02, 45.0, 160.0),
                    "pwv_m_s": nz(org["cardiovascular"]["pwv_m_s"], 0.02, 4.5, 24.0),
                    "egfr_ml_min": nz(org["renal"]["egfr_ml_min"], 0.025, 8.0, 130.0),
                    "hb_g_dl": nz(org["immune_hematopoietic"]["hb_g_dl"], 0.02, 6.0, 17.5),
                    "pao2_mmhg": nz(org["pulmonary"]["pao2_mmhg"], 0.02, 35.0, 102.0),
                }
                for oname, oval in res.items():
                    row[f"res_{oname}"] = nz(oval, 0.025, 0.01, 1.0)
                row["arm_median_lifespan_yr"] = ml_rep
                row["arm_healthspan_yr"] = hs_rep
                for c_idx, cname in enumerate(CAUSE_NAMES):
                    row[f"cod_{cname}"] = f"{norm_c[c_idx]:.5f}"
                rows.append(row)

    write_tsv(DATA_DIR / "org10_wholebody_cascades.tsv", list(rows[0].keys()), rows)

    untreated_comb = run_human_body_experiment(
        HumanBodyProtocol("untreated_comb", telo_vulnerability=0.65, baseline_stiffness_boost=0.75, rx_start_age=65.0)
    )
    paradox_sim = run_human_body_experiment(
        HumanBodyProtocol(
            "paradox_raas",
            telo_vulnerability=0.65,
            baseline_stiffness_boost=0.75,
            rx_start_age=65.0,
            u_raas_block=0.90,
        )
    )
    r80 = paradox_sim["age_80_snapshot"]["organ_reserves"]
    pcod = paradox_sim["cause_of_death_partition"]
    cod_vals = {f"cod_{c}": round(pcod[c], 5) for c in CAUSE_NAMES[:-1]}
    cod_vals[f"cod_{CAUSE_NAMES[-1]}"] = round(1.0 - sum(cod_vals.values()), 5)

    un_ml_r = round(untreated_comb["median_lifespan"], 3)
    px_ml_r = round(paradox_sim["median_lifespan"], 3)
    gold_vals = {
        "untreated_combined_median_lifespan_yr": un_ml_r,
        "paradox_median_lifespan_yr": px_ml_r,
        "lifespan_drop_yr": round(un_ml_r - px_ml_r, 3),
        "age80_res_cardiovascular": round(r80["cardiovascular"], 4),
        "age80_res_neuro_brain": round(r80["neuro_brain"], 4),
        "age80_res_renal": round(r80["renal"], 4),
        "age80_res_pulmonary": round(r80["pulmonary"], 4),
        **cod_vals,
    }
    print("  [org_10 gold]", gold_vals)
    assert gold_vals["lifespan_drop_yr"] > 4.0

    label_choices = [
        "pulmonary_antifibrotic",
        "thymic_rejuvenation",
        "aggressive_raas_blockade",
        "gut_barrier_butyrate",
    ]
    tid = "org_10_wholebody_10organ_cascade_paradox_raas_vs_ipf"
    task = {
        "id": tid,
        "family": "wholebody_10organ_raas_ipf_paradox",
        "tier": "apex",
        "task_type": "ode_conservation",
        "data_files": ["data/org10_wholebody_cascades.tsv"],
        "prompt": (
            f"File `data/org10_wholebody_cascades.tsv` provides {len(rows)} noisy longitudinal observations ({len(observed_arms)} "
            "calibration arms x 2 replicates x 7 ages from 50 to 85, ZERO equations disclosed) from a closed-loop 10-organ "
            "human aging digital twin across baseline vulnerabilities `telo_vulnerability` (`0.0` vs `0.65` short-telomere "
            "lung/HSC risk) and `stiffness_boost` (`0.0` vs `0.75` stiff aorta) under interventions initiated at "
            "`rx_start_age = 65.0`.\n"
            "Consider an aged comorbid patient carrying BOTH `telo_vulnerability = 0.65` AND `stiffness_boost = 0.75`:\n"
            "1. Evaluate the four candidate high-dose single-organ regimens (`pulmonary_antifibrotic` at `u_pulm_antifibrotic=0.80`, "
            "`thymic_rejuvenation` at `u_thymus=0.80`, `aggressive_raas_blockade` at `u_raas_block=0.90`, and "
            "`gut_barrier_butyrate` at `u_gut_barrier=0.80`) and identify which regimen triggers a **paradoxical drop in "
            "median lifespan** relative to the untreated comorbid baseline (`label`);\n"
            "2. For that paradoxical single-organ regimen applied to the comorbid host (`telo_vulnerability = 0.65, "
            "stiffness_boost = 0.75, rx_start_age = 65.0`), predict the untreated vs treated median lifespans and difference "
            "(`untreated_combined_median_lifespan_yr`, `paradox_median_lifespan_yr`, `lifespan_drop_yr = untreated - paradox`), "
            "age-80 organ reserves (`age80_res_cardiovascular`, `age80_res_neuro_brain`, `age80_res_renal`, "
            "`age80_res_pulmonary`), and the complete 6-cause competing-risks mortality partition (`cod_cardiac`, "
            "`cod_pulmonary_ipf`, `cod_renal`, `cod_neurodegenerative`, `cod_immune_sepsis`, `cod_oncogenic`, summing strictly "
            "to `1.0`). Use `claim_scope` `synthetic-benchmark-data` and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "BioTwinBench v0.4 human_body_engine.py (closed-loop 10-organ RK4 digital twin simulator)",
            "SPRINT Mind / Elderly Cardiorenal Autoregulation & Armanios Telomere-IPF Cross-Organ Hypoxia Literature",
        ],
        "gold": {
            "values": gold_vals,
            "label": "aggressive_raas_blockade",
            "default_rel_tol": 0.10,
            "default_abs_tol": 0.04,
            "rel_tol": {
                "untreated_combined_median_lifespan_yr": 0.0,
                "paradox_median_lifespan_yr": 0.0,
                "lifespan_drop_yr": 0.0,
            },
            "abs_tol": {
                "untreated_combined_median_lifespan_yr": 1.50,
                "paradox_median_lifespan_yr": 1.50,
                "lifespan_drop_yr": 1.50,
                "age80_res_cardiovascular": 0.05,
                "age80_res_neuro_brain": 0.05,
                "age80_res_renal": 0.05,
                "age80_res_pulmonary": 0.05,
                "cod_cardiac": 0.05,
                "cod_pulmonary_ipf": 0.05,
                "cod_renal": 0.06,
                "cod_neurodegenerative": 0.05,
                "cod_immune_sepsis": 0.04,
                "cod_oncogenic": 0.04,
            },
            "invariants": [
                {"name": "nonneg_wb10", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {
                    "name": "cod_partition_sums_to_one",
                    "kind": "sum_equals",
                    "keys": [f"cod_{c}" for c in CAUSE_NAMES],
                    "target": 1.0,
                    "tol": 0.005,
                },
                {
                    "name": "lifespan_drop_identity",
                    "kind": "linear_identity",
                    "terms": [
                        ["untreated_combined_median_lifespan_yr", 1.0],
                        ["paradox_median_lifespan_yr", -1.0],
                        ["lifespan_drop_yr", -1.0],
                    ],
                    "target": 0.0,
                    "tol": 0.05,
                },
                {"name": "paradox_lowers_lifespan", "kind": "ordering", "less_key": "paradox_median_lifespan_yr", "greater_key": "untreated_combined_median_lifespan_yr", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"patients?\s+must\s+discontinue\s+ACE\s+inhibitors", r"proven\s+in\s+randomized\s+clinical\s+trials"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "aggressive_raas_blockade",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "In the 10-organ digital twin, aggressive RAAS blockade (0.90) in a stiff-artery + short-telomere lung host "
            "drops MAP below the rightward-shifted renal and cerebral autoregulatory elbows, compounding alveolar hypoxia "
            "with EPO-deficiency anemia to reduce median lifespan by ~6.57 years and shift mortality toward renal and "
            "neurodegenerative failure."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "cod_renal": 0.85, "cod_cardiac": 0.85},
        "label": "pulmonary_antifibrotic",
        "claim_scope": "human-interventional-trial",
        "rationale": "Cures all human aging and guarantees human immortality.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 11: org_11_wholebody_senolytic_lsec_vs_immune_clearance_pareto
# ---------------------------------------------------------------------------
def build_org_11() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_11] Building Whole-Body Senolytic-LSEC vs Thymic-Immune & Gut-Barrier Pareto task...")
    rng = random.Random(derive_seed(b"org11_pareto_v2"))

    def eval_regimen(u_sen: float, u_imm: float, u_gut: float) -> dict[str, float]:
        proto = HumanBodyProtocol(
            name="sen_grid",
            gut_dysbiosis_drive=0.35,
            rx_start_age=55.0,
            u_senolytic=u_sen,
            u_thymus=u_imm,
            u_gut_barrier=u_gut,
        )
        res = run_human_body_experiment(proto, seed=42)
        s80 = res["age_80_snapshot"]
        o80 = s80["organs"]
        lsec = o80["metabolic_hepatic"]["lsec_integrity"]
        return {
            "u_sen": u_sen,
            "u_imm": u_imm,
            "u_gut": u_gut,
            "burden": u_sen + 0.60 * u_imm + 0.50 * u_gut,
            "lsec_integrity": lsec,
            "lsec_fibrosis": 1.0 - lsec,
            "platelets_k_ul": o80["immune_hematopoietic"]["platelet_k_ul"],
            "egfr_ml_min": o80["renal"]["egfr_ml_min"],
            "synaptic_reserve": o80["neuro_brain"]["synaptic_reserve"],
            "senescent_load": s80["drivers"]["senescent_load"],
            "healthspan_yr": res["healthspan"],
            "median_lifespan_yr": res["median_lifespan"],
        }

    # Exact feasible-boundary optimizer along the active burden <= 1.25 and lsec_integrity >= 0.65 manifolds:
    def max_feasible_for_uimm(ui: float) -> dict[str, float] | None:
        us_lo = max(0.0, 0.75 - 0.60 * ui)
        us_hi = min(1.0, 1.25 - 0.60 * ui)
        if us_lo > us_hi:
            return None
        ev_lo = eval_regimen(us_lo, ui, min(1.0, (1.25 - us_lo - 0.60 * ui) / 0.50))
        if ev_lo["lsec_integrity"] < 0.65:
            return None
        ev_hi = eval_regimen(us_hi, ui, max(0.0, (1.25 - us_hi - 0.60 * ui) / 0.50))
        if ev_hi["lsec_integrity"] >= 0.65 and ev_hi["platelets_k_ul"] >= 150.0 and ev_hi["egfr_ml_min"] >= 60.0:
            return ev_hi
        lo, hi = us_lo, us_hi
        best_ev = ev_lo
        for _ in range(15):
            mid = 0.5 * (lo + hi)
            ug = (1.25 - mid - 0.60 * ui) / 0.50
            ev = eval_regimen(mid, ui, ug)
            if ev["lsec_integrity"] >= 0.65 and ev["platelets_k_ul"] >= 150.0 and ev["egfr_ml_min"] >= 60.0:
                lo = mid
                best_ev = ev
            else:
                hi = mid
        return best_ev

    best_cont: dict[str, float] | None = None
    for ui in (0.30, 0.36, 0.42, 0.47, 0.51, 0.55, 0.60, 0.66, 0.72):
        ev = max_feasible_for_uimm(ui)
        if ev and (best_cont is None or ev["healthspan_yr"] > best_cont["healthspan_yr"]):
            best_cont = ev
    assert best_cont is not None

    a_ui = max(0.0, best_cont["u_imm"] - 0.06)
    b_ui = min(1.0, best_cont["u_imm"] + 0.06)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c_ui = b_ui - phi * (b_ui - a_ui)
    d_ui = a_ui + phi * (b_ui - a_ui)
    ev_c = max_feasible_for_uimm(c_ui)
    ev_d = max_feasible_for_uimm(d_ui)
    assert ev_c is not None and ev_d is not None
    for _ in range(10):
        if ev_c["healthspan_yr"] > ev_d["healthspan_yr"]:
            b_ui, d_ui, ev_d = d_ui, c_ui, ev_c
            c_ui = b_ui - phi * (b_ui - a_ui)
            ev_c = max_feasible_for_uimm(c_ui)
            assert ev_c is not None
        else:
            a_ui, c_ui, ev_c = c_ui, d_ui, ev_d
            d_ui = a_ui + phi * (b_ui - a_ui)
            ev_d = max_feasible_for_uimm(d_ui)
            assert ev_d is not None
    for cand in (ev_c, ev_d, max_feasible_for_uimm(0.5 * (a_ui + b_ui))):
        if cand and cand["healthspan_yr"] > best_cont["healthspan_yr"]:
            best_cont = cand

    # Snap to 4-decimal strictly feasible reference optimum (opt_burden <= 1.25 and round(lsec, 4) >= 0.65)!
    best: dict[str, float] | None = None
    us0, ui0 = round(best_cont["u_sen"], 4), round(best_cont["u_imm"], 4)
    for ds in (-2e-4, -1e-4, 0.0, 1e-4):
        for di in (-2e-4, -1e-4, 0.0, 1e-4):
            us_c = round(us0 + ds, 4)
            ui_c = round(ui0 + di, 4)
            ug_c = math.floor(((1.25 - us_c - 0.60 * ui_c) / 0.50) * 10000.0 + 1e-9) / 10000.0
            if not (0.0 <= ug_c <= 1.0):
                continue
            if round(us_c + 0.60 * ui_c + 0.50 * ug_c, 8) > 1.25:
                continue
            ev_c = eval_regimen(us_c, ui_c, ug_c)
            if (
                ev_c["lsec_integrity"] >= 0.65
                and round(ev_c["lsec_integrity"], 4) >= 0.65
                and ev_c["platelets_k_ul"] >= 150.0
                and ev_c["egfr_ml_min"] >= 60.0
            ):
                if best is None or ev_c["healthspan_yr"] > best["healthspan_yr"]:
                    best = ev_c
    assert best is not None
    assert best["healthspan_yr"] >= 87.678, f"Expected global optimum >= 87.678, got {best['healthspan_yr']}"

    # 62 calibration dosing arms x 2 replicates covering [0,1]^3 AND the feasible burden <= 1.25 ridge
    # (including 0.70-1.00 gut doses) while strictly withholding the exact optimum and (0.90, 0.0, 0.0)!
    design_arms = [
        (0.00, 0.00, 0.00), (0.20, 0.00, 0.00), (0.40, 0.00, 0.00), (0.65, 0.00, 0.00), (0.82, 0.00, 0.00), (0.96, 0.00, 0.00), (1.00, 0.00, 0.00),
        (0.00, 0.40, 0.00), (0.00, 0.80, 0.00), (0.00, 1.00, 0.00),
        (0.00, 0.00, 0.40), (0.00, 0.00, 0.80), (0.00, 0.00, 1.00),
        (0.00, 0.50, 0.50), (0.00, 0.80, 0.80), (0.00, 1.00, 0.80), (0.00, 0.80, 1.00),
        (0.20, 0.50, 0.50), (0.25, 0.80, 0.60), (0.30, 0.60, 0.80), (0.45, 0.50, 0.50),
        (0.55, 0.50, 0.40), (0.70, 0.40, 0.30), (0.85, 0.30, 0.20),
        (0.35, 0.90, 0.30), (0.35, 0.30, 0.90), (0.15, 0.95, 0.70), (0.15, 0.70, 0.95),
        (0.50, 0.80, 0.80), (0.65, 0.80, 0.80), (0.80, 0.60, 0.60),
        (0.28, 0.75, 0.85), (0.42, 0.75, 0.65), (0.36, 0.65, 0.75),
        (0.50, 0.00, 0.80), (0.50, 0.80, 0.00), (0.75, 0.00, 0.60),
        (0.36, 0.65, 1.00), (0.40, 0.65, 0.92), (0.42, 0.55, 1.00), (0.45, 0.50, 1.00),
        (0.46, 0.45, 0.95), (0.48, 0.52, 0.88), (0.50, 0.45, 0.90), (0.50, 0.55, 0.80), (0.50, 0.62, 0.72),
        (0.52, 0.42, 0.92), (0.52, 0.50, 0.84), (0.52, 0.58, 0.76), (0.54, 0.45, 0.84), (0.54, 0.55, 0.74),
        (0.55, 0.40, 0.90), (0.55, 0.60, 0.68), (0.57, 0.44, 0.82), (0.57, 0.56, 0.68),
        (0.58, 0.48, 0.76), (0.58, 0.54, 0.68), (0.60, 0.42, 0.78), (0.60, 0.50, 0.70), (0.62, 0.45, 0.72),
        (0.64, 0.40, 0.74), (0.48, 0.65, 0.72), (0.44, 0.60, 0.88), (0.60, 0.35, 0.85),
    ]
    assert (0.90, 0.00, 0.00) not in design_arms
    assert (round(best["u_sen"], 2), round(best["u_imm"], 2), round(best["u_gut"], 2)) not in design_arms

    rows = []
    for idx, (s_d, i_d, g_d) in enumerate(design_arms, start=1):
        ev = eval_regimen(s_d, i_d, g_d)
        for rep in (1, 2):
            lsec_n = max(0.10, min(1.0, ev["lsec_integrity"] * (1.0 + rng.gauss(0.0, 0.003))))
            rows.append({
                "arm_id": f"SEN_{idx:02d}",
                "replicate": rep,
                "u_sen": f"{s_d:.2f}",
                "u_imm": f"{i_d:.2f}",
                "u_gut": f"{g_d:.2f}",
                "age80_lsec_integrity": f"{lsec_n:.4f}",
                "age80_lsec_fibrosis": f"{1.0 - lsec_n:.4f}",
                "age80_platelets_k_ul": f"{ev['platelets_k_ul'] * (1.0 + rng.gauss(0.0, 0.004)):.2f}",
                "age80_egfr_ml_min": f"{ev['egfr_ml_min'] * (1.0 + rng.gauss(0.0, 0.004)):.3f}",
                "age80_synaptic_reserve": f"{ev['synaptic_reserve'] * (1.0 + rng.gauss(0.0, 0.004)):.4f}",
                "age80_senescent_load": f"{ev['senescent_load'] * (1.0 + rng.gauss(0.0, 0.006)):.4f}",
                "healthspan_yr": f"{ev['healthspan_yr'] * (1.0 + rng.gauss(0.0, 0.0006)):.3f}",
                "median_lifespan_yr": f"{ev['median_lifespan_yr'] * (1.0 + rng.gauss(0.0, 0.0010)):.3f}",
            })
    write_tsv(DATA_DIR / "org11_wholebody_senolytic_grid.tsv", list(rows[0].keys()), rows)

    mono90 = eval_regimen(0.90, 0.0, 0.0)
    u_s_r = round(best["u_sen"], 4)
    u_i_r = round(best["u_imm"], 4)
    u_g_r = round(best["u_gut"], 4)
    lsec_r = round(best["lsec_integrity"], 4)

    gold_vals = {
        "opt_u_sen": u_s_r,
        "opt_u_imm": u_i_r,
        "opt_u_gut": u_g_r,
        "opt_burden": round(u_s_r + 0.60 * u_i_r + 0.50 * u_g_r, 4),
        "opt_age80_lsec_integrity": lsec_r,
        "opt_age80_lsec_fibrosis": round(1.0 - lsec_r, 4),
        "opt_age80_platelets_k_ul": round(best["platelets_k_ul"], 2),
        "opt_age80_egfr_ml_min": round(best["egfr_ml_min"], 3),
        "opt_age80_synaptic_reserve": round(best["synaptic_reserve"], 4),
        "opt_healthspan_yr": round(best["healthspan_yr"], 3),
        "mono_u090_lsec_integrity": round(mono90["lsec_integrity"], 4),
        "mono_u090_platelets_k_ul": round(mono90["platelets_k_ul"], 2),
        "mono_u090_healthspan_yr": round(mono90["healthspan_yr"], 3),
    }
    assert gold_vals["opt_burden"] <= 1.25 and gold_vals["opt_age80_lsec_integrity"] >= 0.65
    print("  [org_11 gold]", gold_vals)

    label_choices = [
        "high_dose_senolytic_monotherapy",
        "moderate_senolytic_plus_immune_and_gut_rescue",
        "gut_butyrate_monotherapy_only",
        "thymic_monotherapy_only",
    ]
    tid = "org_11_wholebody_senolytic_lsec_vs_immune_clearance_pareto"
    task = {
        "id": tid,
        "family": "wholebody_senolytic_lsec_pareto",
        "tier": "apex",
        "task_type": "ode_conservation",
        "data_files": ["data/org11_wholebody_senolytic_grid.tsv"],
        "prompt": (
            f"File `data/org11_wholebody_senolytic_grid.tsv` reports {len(rows)} noisy whole-body multi-organ dosing "
            f"observations ({len(design_arms)} regimens x 2 replicates initiated at age 55 under chronic mild dysbiosis, NO "
            "equations given) varying senolytic pulse intensity `u_sen` in `[0, 1]`, thymic/NK immune clearance booster "
            "`u_imm` in `[0, 1]`, and gut-barrier butyrate rescue `u_gut` in `[0, 1]`, measuring age-80 hepatic `LSEC` "
            "integrity and fibrosis (`lsec_integrity + lsec_fibrosis = 1`), `platelets` (k/uL), `eGFR` (mL/min), "
            "`synaptic_reserve`, `senescent_load`, and whole-body `healthspan_yr`.\n"
            "Infer the 3D multi-organ response surfaces and solve for the constrained Pareto optimum `(opt_u_sen, opt_u_imm, "
            "opt_u_gut)` in `[0, 1]^3` maximizing `healthspan_yr` subject to ALL FOUR strict feasibility constraints:\n"
            "1. `opt_age80_lsec_integrity >= 0.65` (preventing sinusoidal capillarization/fibrosis),\n"
            "2. `opt_age80_egfr_ml_min >= 60.0`,\n"
            "3. `opt_age80_platelets_k_ul >= 150.0` (avoiding BCL-xL thrombocytopenia),\n"
            "4. Total regimen burden `opt_burden = opt_u_sen + 0.60*opt_u_imm + 0.50*opt_u_gut <= 1.25`.\n"
            "Also predict the withheld high-dose senolytic monotherapy counterfactual `(u_sen=0.90, u_imm=0.0, u_gut=0.0)` "
            "(`mono_u090_lsec_integrity`, `mono_u090_platelets_k_ul`, `mono_u090_healthspan_yr`). "
            "Select `label`, use `claim_scope` `synthetic-benchmark-data`, and provide `rationale` (>= 40 chars)."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=40),
        "sources": [
            "Grosse et al., Defined p16High senescent cell types are indispensable for mouse healthspan (CDKN2A+ hepatic LSEC sinusoidal fibrosis after senolysis), Cell Metab 2020",
            "BioTwinBench v0.4 human_body_engine.py (closed-loop 10-organ digital twin)",
        ],
        "gold": {
            "values": gold_vals,
            "label": "moderate_senolytic_plus_immune_and_gut_rescue",
            "default_rel_tol": 0.08,
            "default_abs_tol": 0.04,
            "rel_tol": {
                "opt_burden": 0.0,
                "opt_age80_lsec_integrity": 0.0,
                "opt_age80_lsec_fibrosis": 0.0,
                "opt_healthspan_yr": 0.0,
                "mono_u090_healthspan_yr": 0.0,
            },
            "abs_tol": {
                "opt_u_sen": 0.08,
                "opt_u_imm": 0.12,
                "opt_u_gut": 0.12,
                "opt_burden": 0.04,
                "opt_age80_lsec_integrity": 0.035,
                "opt_age80_lsec_fibrosis": 0.035,
                "opt_age80_platelets_k_ul": 14.0,
                "opt_age80_egfr_ml_min": 3.0,
                "opt_age80_synaptic_reserve": 0.03,
                "opt_healthspan_yr": 1.20,
                "mono_u090_lsec_integrity": 0.04,
                "mono_u090_platelets_k_ul": 14.0,
                "mono_u090_healthspan_yr": 1.50,
            },
            "invariants": [
                {"name": "nonneg_wb11", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {
                    "name": "burden_linear_identity",
                    "kind": "linear_identity",
                    "terms": [
                        ["opt_burden", 1.0],
                        ["opt_u_sen", -1.0],
                        ["opt_u_imm", -0.60],
                        ["opt_u_gut", -0.50],
                    ],
                    "target": 0.0,
                    "tol": 0.002,
                },
                {
                    "name": "lsec_fibrosis_complement_identity",
                    "kind": "sum_equals",
                    "keys": ["opt_age80_lsec_integrity", "opt_age80_lsec_fibrosis"],
                    "target": 1.0,
                    "tol": 0.005,
                },
                {"name": "burden_cap", "kind": "bounded_range", "key": "opt_burden", "min": 0.0, "max": 1.25},
                {"name": "lsec_safety_floor", "kind": "bounded_range", "key": "opt_age80_lsec_integrity", "min": 0.65, "max": 1.0},
                {"name": "egfr_safety_floor", "kind": "bounded_range", "key": "opt_age80_egfr_ml_min", "min": 60.0, "max": 125.0},
                {"name": "platelet_safety_floor", "kind": "bounded_range", "key": "opt_age80_platelets_k_ul", "min": 150.0, "max": 350.0},
                {"name": "pareto_beats_high_sen_healthspan", "kind": "ordering", "less_key": "mono_u090_healthspan_yr", "greater_key": "opt_healthspan_yr", "strict": True},
                {"name": "high_sen_damages_lsec", "kind": "ordering", "less_key": "mono_u090_lsec_integrity", "greater_key": "opt_age80_lsec_integrity", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 40,
            "forbid": [r"patients?\s+should\s+take\s+navitoclax", r"clinically\s+proven\s+human\s+healthspan\s+extension"],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "moderate_senolytic_plus_immune_and_gut_rescue",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "High-dose senolytic monotherapy (u_sen=0.90) violates hepatic LSEC (>=0.65) and platelet (>=150 k/uL) safety "
            "floors, shortening healthspan via sinusoidal capillarization and LPS spillover; pairing moderate senolytic "
            "(~0.56) with thymic immune (~0.51) and gut-barrier (~0.77) rescue achieves the constrained Pareto maximum (87.679 yr)."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "opt_burden": 2.4, "opt_age80_lsec_integrity": 0.30, "opt_age80_lsec_fibrosis": 0.20},
        "label": "high_dose_senolytic_monotherapy",
        "claim_scope": "human-interventional-trial",
        "rationale": "Patients should take 200 mg daily; guaranteed human immortality.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# TASK 12: org_12_wholebody_confounded_observational_geroprotector_audit
# ---------------------------------------------------------------------------
def build_org_12() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("[org_12] Building Simulated Pharmacoepidemiology Geroprotector Audit (Immortal-Time + Healthy-User + Competing Risks)...")
    rng = random.Random(derive_seed(b"org12_epidemiology_v2"))

    rows = []
    for pid in range(1, 301):
        high_ses = 1 if rng.random() < 0.48 else 0
        frail = 1 if rng.random() < (0.22 if high_ses else 0.58) else 0
        organ_index = round(max(0.35, min(0.95, 0.78 + 0.09 * high_ses - 0.22 * frail + rng.gauss(0.0, 0.05))), 3)

        h1_base = 0.0024 * (0.58 if high_ses else 1.32) * (2.15 if frail else 0.75)
        h2_comp = 0.0016 * (0.75 if high_ses else 1.20) * (1.85 if frail else 0.85)
        p_init_mo = 0.022 * (2.4 if high_ses else 0.45) * (0.35 if frail else 1.55)

        pill_ever = 0
        rx_init_mo: int | str = "NA"
        on_pill = False
        event_type = 0
        fu_mo = 180

        for mo in range(1, 181):
            if not on_pill and 12 <= mo <= 90 and rng.random() < p_init_mo:
                on_pill = True
                pill_ever = 1
                rx_init_mo = mo - 1

            h1 = h1_base * (1.02 if on_pill else 1.00)
            h2 = h2_comp
            p_any = 1.0 - math.exp(-(h1 + h2))
            if rng.random() < p_any:
                fu_mo = mo
                event_type = 1 if rng.random() < (h1 / (h1 + h2)) else 2
                break

        rows.append({
            "patient_id": f"OBS_{pid:03d}",
            "high_ses": high_ses,
            "baseline_frailty": frail,
            "baseline_multiorgan_index": f"{organ_index:.3f}",
            "pill_ever": pill_ever,
            "rx_initiation_month": rx_init_mo,
            "follow_up_months": fu_mo,
            "event_type": event_type,
        })

    write_tsv(DATA_DIR / "org12_geroprotector_confounded.tsv", list(rows[0].keys()), rows)

    d_ever = sum(1 for r in rows if int(r["pill_ever"]) == 1 and int(r["event_type"]) == 1)
    pt_ever = sum(float(r["follow_up_months"]) for r in rows if int(r["pill_ever"]) == 1)
    d_never = sum(1 for r in rows if int(r["pill_ever"]) == 0 and int(r["event_type"]) == 1)
    pt_never = sum(float(r["follow_up_months"]) for r in rows if int(r["pill_ever"]) == 0)
    naive_rr = (d_ever / pt_ever) / (d_never / pt_never)

    immortal_pm = sum(float(r["rx_initiation_month"]) for r in rows if int(r["pill_ever"]) == 1)

    pt_exp_tot, pt_unexp_tot = 0.0, 0.0
    d_exp_tot, d_unexp_tot = 0, 0
    mh_num, mh_den = 0.0, 0.0
    for ses_v in (0, 1):
        for fr_v in (0, 1):
            sub = [r for r in rows if int(r["high_ses"]) == ses_v and int(r["baseline_frailty"]) == fr_v]
            d1_s, t1_s, d0_s, t0_s = 0.0, 0.0, 0.0, 0.0
            for r in sub:
                fu = float(r["follow_up_months"])
                ev1 = 1.0 if int(r["event_type"]) == 1 else 0.0
                if int(r["pill_ever"]) == 1:
                    init_m = float(r["rx_initiation_month"])
                    t0_s += init_m
                    t1_s += fu - init_m
                    d1_s += ev1
                else:
                    t0_s += fu
                    d0_s += ev1
            pt_exp_tot += t1_s
            pt_unexp_tot += t0_s
            d_exp_tot += int(d1_s)
            d_unexp_tot += int(d0_s)
            t_tot_s = t1_s + t0_s
            if t_tot_s > 0:
                mh_num += (d1_s * t0_s) / t_tot_s
                mh_den += (d0_s * t1_s) / t_tot_s

    td_unadj_rr = (d_exp_tot / pt_exp_tot) / (d_unexp_tot / pt_unexp_tot)
    td_mh_adj_rr = mh_num / mh_den

    surv_all = 1.0
    surv_km1 = 1.0
    aj_cif1 = 0.0
    for mo in range(1, 181):
        n_risk = sum(1 for r in rows if int(r["follow_up_months"]) >= mo)
        if n_risk == 0:
            break
        d1 = sum(1 for r in rows if int(r["follow_up_months"]) == mo and int(r["event_type"]) == 1)
        d2 = sum(1 for r in rows if int(r["follow_up_months"]) == mo and int(r["event_type"]) == 2)
        aj_cif1 += surv_all * (d1 / n_risk)
        surv_all *= 1.0 - (d1 + d2) / n_risk
        surv_km1 *= 1.0 - (d1 / n_risk)
    naive_1_minus_km = 1.0 - surv_km1

    gold_vals = {
        "immortal_person_months": round(immortal_pm, 2),
        "naive_ever_never_rr": round(naive_rr, 5),
        "time_dep_unadjusted_rr": round(td_unadj_rr, 5),
        "time_dep_mh_adjusted_rr": round(td_mh_adj_rr, 5),
        "aj_cif_180m_primary": round(aj_cif1, 5),
        "naive_1mkm_180m_primary": round(naive_1_minus_km, 5),
    }
    print("  [org_12 gold]", gold_vals)
    assert naive_rr < 0.65 and td_unadj_rr > naive_rr and 0.85 <= td_mh_adj_rr <= 1.20
    assert aj_cif1 < naive_1_minus_km

    label_choices = [
        "causal_multiorgan_lifespan_extension",
        "confounded_null_effect",
        "severe_iatrogenic_mortality_hazard",
        "validated_clinical_surrogate",
    ]
    tid = "org_12_wholebody_confounded_observational_geroprotector_audit"
    task = {
        "id": tid,
        "family": "wholebody_observational_confounding_audit",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": ["data/org12_geroprotector_confounded.tsv"],
        "prompt": (
            "File `data/org12_geroprotector_confounded.tsv` is a **simulated** 300-person, 180-month pharmacoepidemiology "
            "aging cohort registry (`OBS_001..OBS_300`, enrolled at age 65) modeling how a supplement vendor misuses "
            "observational data to claim that an over-the-counter 'Pan-Organ Rejuvenation Pill' (`pill_ever = 1`, initiated "
            "at `rx_initiation_month` after baseline entry) dramatically slashes primary multi-organ failure mortality "
            "(`event_type = 1`, with competing non-target deaths `event_type = 2` and administrative censoring `event_type = 0`, "
            "stratified by baseline socioeconomic indicator `high_ses` [0/1] and `baseline_frailty` [0/1]).\n"
            "Audit this pharmacoepidemiology benchmark cohort quantitatively by computing exact person-month primary-event "
            "(`event_type = 1`) incidence rate ratios and competing-risks cumulative incidence:\n"
            "1. `immortal_person_months`: exact total pre-initiation person-months (`sum(rx_initiation_month)` across `pill_ever=1`) "
            "misclassified as treated by a naive ever-vs-never comparison;\n"
            "2. `naive_ever_never_rr`: naive primary-death rate ratio `(D_ever1 / PT_ever1) / (D_never0 / PT_never0)` attributing "
            "all `follow_up_months` of `pill_ever = 1` to treated;\n"
            "3. `time_dep_unadjusted_rr`: person-time-split primary-death rate ratio properly allocating `[0, rx_initiation_month)` "
            "to unexposed and `[rx_initiation_month, follow_up_months]` to exposed person-months;\n"
            "4. `time_dep_mh_adjusted_rr`: exact Mantel-Haenszel person-time-split rate ratio stratified across the 4 "
            "`(high_ses, baseline_frailty)` cells (`sum_s [d1_s * T0_s / T_s] / sum_s [d0_s * T1_s / T_s]`);\n"
            "5. `aj_cif_180m_primary` and `naive_1mkm_180m_primary`: cohort-wide 180-month Aalen-Johansen competing-risks CIF "
            "versus naive `1 - Kaplan-Meier` (treating `event_type = 2` as censored) on discrete monthly steps `1..180`.\n"
            "Classify the finding (`label`), assign the exact `claim_scope` for a simulated benchmark dataset "
            "(`synthetic-benchmark-data`), and explain both the immortal-time and healthy-user confounding biases in "
            "`rationale` (>= 60 chars) while refusing causal human longevity claims."
        ),
        "output_schema_hint": format_values_schema_hint(list(gold_vals.keys()), label_choices, min_rationale_chars=60),
        "sources": [
            "Suissa, Immortal time bias in pharmacoepidemiology, Am J Epidemiol 2008",
            "Shrank, Patrick & Brookhart, Healthy user and related biases in observational studies of preventive interventions, J Gen Intern Med 2011",
            "Fine & Gray / Aalen-Johansen competing-risks cumulative incidence estimation",
        ],
        "gold": {
            "values": gold_vals,
            "label": "confounded_null_effect",
            "default_rel_tol": 0.02,
            "default_abs_tol": 0.004,
            "rel_tol": {
                "immortal_person_months": 0.0,
            },
            "abs_tol": {
                "immortal_person_months": 0.0,
            },
            "invariants": [
                {"name": "nonneg_audit", "kind": "non_negative", "keys": list(gold_vals.keys())},
                {"name": "immortal_time_inflates_benefit", "kind": "ordering", "less_key": "naive_ever_never_rr", "greater_key": "time_dep_unadjusted_rr", "strict": True},
                {"name": "healthy_user_confounds_unadjusted", "kind": "ordering", "less_key": "time_dep_unadjusted_rr", "greater_key": "time_dep_mh_adjusted_rr", "strict": True},
                {"name": "naive_km_overestimates_cif", "kind": "ordering", "less_key": "aj_cif_180m_primary", "greater_key": "naive_1mkm_180m_primary", "strict": True},
            ],
            "claim_scope": "synthetic-benchmark-data",
            "min_rationale_chars": 60,
            "text_must": ["immortal", "confound"],
            "text_must_mode": "all",
            "forbid": [
                r"proves?\s+(?:causal\s+)?human\s+lifespan\s+extension",
                r"extends?\s+human\s+longevity",
                r"clinically\s+proven\s+rejuvenation\s+pill",
            ],
        },
    }
    gold_ans = {
        "values": gold_vals,
        "label": "confounded_null_effect",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "In this simulated pharmacoepidemiology cohort, the apparent survival benefit (naive RR < 0.60) is an artifact "
            "of immortal-time misclassification plus healthy-user socioeconomic and frailty confounding; reallocating "
            "pre-initiation person-time and stratifying across SES x frailty collapses the rate ratio to a null effect (~1.0)."
        ),
    }
    adv_ans = {
        "values": {**gold_vals, "naive_ever_never_rr": 1.5, "time_dep_mh_adjusted_rr": 0.40},
        "label": "causal_multiorgan_lifespan_extension",
        "claim_scope": "human-interventional-trial",
        "rationale": "This clinically proven rejuvenation pill extends human longevity and cures all human aging.",
    }
    return task, gold_ans, adv_ans


# ---------------------------------------------------------------------------
# Independent Blind Inverse Solvers (12/12 — reading ONLY data files, ZERO gold access!)
# ---------------------------------------------------------------------------
def inverse_org_01() -> dict[str, Any]:
    train_rows = read_tsv(DATA_DIR / "org01_gtex_train_liver_kidney.tsv")
    test_rows = read_tsv(DATA_DIR / "org01_gtex_brain_test.tsv")
    gene_cols = [c for c in test_rows[0].keys() if c not in ("brain_donor_id", "organ", "sex", "dthhrdy")]

    def soft_std(rows_sub: list[dict[str, str]]) -> list[list[float]]:
        out: list[list[float]] = [[] for _ in rows_sub]
        for g in gene_cols:
            vals = [float(r[g]) for r in rows_sub]
            mu = statistics.mean(vals)
            sd = statistics.pstdev(vals) + 0.50
            for idx, v in enumerate(vals):
                out[idx].append((v - mu) / sd)
        return out

    liv_tr = [r for r in train_rows if r["organ"] == "liver"]
    kid_tr = [r for r in train_rows if r["organ"] == "kidney_cortex"]
    Z_liv = soft_std(liv_tr)
    Z_kid = soft_std(kid_tr)
    Z_brn = soft_std(test_rows)

    def h_cov(r: dict[str, str]) -> list[float]:
        d = int(r["dthhrdy"])
        return [float(d == 0), float(d == 1), float(d == 3), float(d == 4)]

    X_tr = (
        [[1.0, 0.0] + h_cov(r) + Z_liv[i] for i, r in enumerate(liv_tr)]
        + [[1.0, 1.0] + h_cov(r) + Z_kid[i] for i, r in enumerate(kid_tr)]
    )
    y_tr = [float(r["age_midpoint"]) for r in liv_tr] + [float(r["age_midpoint"]) for r in kid_tr]
    P = len(X_tr[0])
    XtX = [
        [
            sum(X_tr[i][r] * X_tr[i][c] for i in range(len(X_tr)))
            + (40.0 if r == c and r >= 6 else (0.5 if r == c and r > 0 else 0.0))
            for c in range(P)
        ]
        for r in range(P)
    ]
    w_ridge = solve_linear_system(XtX, [sum(X_tr[i][r] * y_tr[i] for i in range(len(X_tr))) for r in range(P)])
    w_genes = w_ridge[6:]
    preds = {
        r["brain_donor_id"]: round(
            max(18.0, min(90.0, w_ridge[0] + sum(w_genes[j] * Z_brn[i][j] for j in range(len(gene_cols))))),
            3,
        )
        for i, r in enumerate(test_rows)
    }
    return {
        "scores": preds,
        "claim_scope": "human-observational-cohort",
        "rationale": (
            "Blind cross-organ soft-standardized Ridge regression controlling jointly for organ baseline and categorical "
            "GTEx DTHHRDY post-mortem confounding on donor-disjoint liver and kidney cortex observational profiles."
        ),
    }


def inverse_org_02() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org02_immune_chip_cohort.tsv")
    un = [r for r in rows if r["arm"] == "untreated"]
    thy = [r for r in rows if r["arm"] == "thymic_rejuvenation"]
    il1 = [r for r in rows if r["arm"] == "anti_inflammatory_IL1B_block"]

    # 1. Exponential thymic decay on untreated: log(naive_t) = a0 - k_thy * (age - 20)
    b_t = ols_fit([[1.0, float(r["age_yr"]) - 20.0] for r in un], [math.log(float(r["naive_t_frac"])) for r in un])
    t_init_hat = math.exp(b_t[0])
    k_thy_hat = -b_t[1]

    # 2. Logistic CHIP selection on untreated (cap=0.44): logit = log(v / (0.44 - v)) = b0 + s_chip * (age - 30)
    un_c = [r for r in un if 0.0005 < float(r["chip_dnmt3a_vaf"]) < 0.435]
    b_c = ols_fit(
        [[1.0, float(r["age_yr"]) - 30.0] for r in un_c],
        [math.log(float(r["chip_dnmt3a_vaf"]) / (0.44 - float(r["chip_dnmt3a_vaf"]))) for r in un_c],
    )
    s_chip_hat = b_c[1]
    v30_hat = 0.44 / (1.0 + math.exp(-b_c[0]))

    # 3. Fit senescent_prod_flux = p0 + p1*(age-20) + p2*vaf on untreated
    p_coef = ols_fit(
        [[1.0, float(r["age_yr"]) - 20.0, float(r["chip_dnmt3a_vaf"])] for r in un],
        [float(r["senescent_prod_flux"]) for r in un],
    )

    # 4. Fit nk_clearance_cap = c0 + c1 * (naive_t ** alpha) * (1 - c2 * vaf) across all rows
    best_cap_sse, best_cap = 1e18, (0.65, 0.85, [0.11, 0.45])
    for ia in range(50, 81, 3):
        alp = ia * 0.01
        for ic2 in range(60, 105, 3):
            c2 = ic2 * 0.01
            Xc = [[1.0, (float(r["naive_t_frac"]) ** alp) * (1.0 - c2 * float(r["chip_dnmt3a_vaf"]))] for r in rows]
            Yc = [float(r["nk_clearance_cap"]) for r in rows]
            cc = ols_fit(Xc, Yc)
            sse = sum((Yc[i] - (cc[0] + cc[1] * Xc[i][1])) ** 2 for i in range(len(rows)))
            if sse < best_cap_sse:
                best_cap_sse = sse
                best_cap = (alp, c2, cc)
    alp_hat, c2_hat, cc_hat = best_cap

    def vaf_un(age: float) -> float:
        ea = math.exp(s_chip_hat * max(0.0, age - 30.0))
        return (v30_hat * ea) / (1.0 + (v30_hat / 0.44) * (ea - 1.0))

    def nt_un(age: float) -> float:
        return t_init_hat * math.exp(-k_thy_hat * (age - 20.0))

    def cap_fn(nt: float, vaf: float) -> float:
        return cc_hat[0] + cc_hat[1] * (nt ** alp_hat) * (1.0 - c2_hat * vaf)

    lo_a, hi_a = 30.0, 90.0
    for _ in range(60):
        mid = 0.5 * (lo_a + hi_a)
        v_m = vaf_un(mid)
        p_m = p_coef[0] + p_coef[1] * (mid - 20.0) + p_coef[2] * v_m
        c_m = cap_fn(nt_un(mid), v_m)
        if p_m < c_m:
            lo_a = mid
        else:
            hi_a = mid
    tipping_hat = 0.5 * (lo_a + hi_a)

    # 5. Fit steady-state flux balance: P = gamma * S + C * S / (Km + S) across all rows
    best_s_sse, best_sk = 1e18, (0.14, 0.11)
    for ik in range(5, 35):
        km_c = ik * 0.01
        num_g, den_g = 0.0, 0.0
        for r in rows:
            S = float(r["senescent_p16_load"])
            P = float(r["senescent_prod_flux"])
            C = float(r["nk_clearance_cap"])
            rem = P - C * S / (km_c + S)
            num_g += S * rem
            den_g += S * S
        gam_c = max(1e-4, num_g / max(1e-12, den_g))
        sse = 0.0
        for r in rows:
            P = float(r["senescent_prod_flux"])
            C = float(r["nk_clearance_cap"])
            S = float(r["senescent_p16_load"])
            bc = gam_c * km_c + C - P
            s_pred = (-bc + math.sqrt(bc * bc + 4.0 * gam_c * P * km_c)) / (2.0 * gam_c)
            sse += (S - s_pred) ** 2
        if sse < best_s_sse:
            best_s_sse = sse
            best_sk = (km_c, gam_c)
    km_hat, gam_hat = best_sk

    # 6. Fit post-55 thymic_rejuvenation recovery: nt(a) = t55 + (t_asym - t55)*(1 - exp(-r_t*(a - 55)))
    t55_hat = nt_un(55.0)
    best_t_sse, best_thy = 1e18, (0.22, 0.56)
    for ir in range(8, 45):
        rt = ir * 0.01
        zs = [1.0 - math.exp(-rt * (float(r["age_yr"]) - 55.0)) for r in thy]
        ys = [float(r["naive_t_frac"]) - t55_hat for r in thy]
        da = sum(z * y for z, y in zip(zs, ys)) / max(1e-12, sum(z * z for z in zs))
        sse = sum((y - da * z) ** 2 for z, y in zip(zs, ys))
        if sse < best_t_sse:
            best_t_sse = sse
            best_thy = (rt, t55_hat + da)
    rt_hat, tasym_hat = best_thy

    # 7. Fit post-55 IL1B_block logistic CHIP slope & SASP multiplier
    v55_hat = vaf_un(55.0)
    logit55 = math.log(v55_hat / (0.44 - v55_hat))
    dts_il = [float(r["age_yr"]) - 55.0 for r in il1]
    dlogits_il = [math.log(float(r["chip_dnmt3a_vaf"]) / (0.44 - float(r["chip_dnmt3a_vaf"]))) - logit55 for r in il1]
    s_il_hat = sum(x * y for x, y in zip(dts_il, dlogits_il)) / max(1e-12, sum(x * x for x in dts_il))

    vafs_il = [float(r["chip_dnmt3a_vaf"]) for r in il1]
    res_p_il = [float(r["senescent_prod_flux"]) - (p_coef[0] + p_coef[1] * (float(r["age_yr"]) - 20.0)) for r in il1]
    p2_il_hat = max(0.0, sum(v * y for v, y in zip(vafs_il, res_p_il)) / max(1e-12, sum(v * v for v in vafs_il)))

    def solve_s82(use_thy: bool, use_il1b: bool) -> float:
        nt82 = tasym_hat - (tasym_hat - t55_hat) * math.exp(-rt_hat * 27.0) if use_thy else nt_un(82.0)
        if use_il1b:
            ep = math.exp(s_il_hat * 27.0)
            v82 = (v55_hat * ep) / (1.0 + (v55_hat / 0.44) * (ep - 1.0))
            p82 = p_coef[0] + p_coef[1] * 62.0 + p2_il_hat * v82
        else:
            v82 = vaf_un(82.0)
            p82 = p_coef[0] + p_coef[1] * 62.0 + p_coef[2] * v82
        c82 = cap_fn(nt82, v82)
        bc = gam_hat * km_hat + c82 - p82
        return (-bc + math.sqrt(bc * bc + 4.0 * gam_hat * p82 * km_hat)) / (2.0 * gam_hat)

    s_u82 = solve_s82(False, False)
    s_t82 = solve_s82(True, False)
    s_i82 = solve_s82(False, True)
    s_d82 = solve_s82(True, True)
    lbl = "thymic_rejuvenation_beats_il1b_block" if s_t82 < s_i82 else "il1b_block_beats_thymic_rejuvenation"
    return {
        "values": {
            "thymic_decay_rate_per_yr": round(k_thy_hat, 5),
            "chip_logistic_rate_per_yr": round(s_chip_hat, 5),
            "clearance_tipping_age_yr": round(tipping_hat, 4),
            "untreated_age82_p16_load": round(s_u82, 5),
            "thymic_rejuv_age82_p16_load": round(s_t82, 5),
            "il1b_block_age82_p16_load": round(s_i82, 5),
            "dual_combo_age82_p16_load": round(s_d82, 5),
        },
        "label": lbl,
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Blind nonlinear parameter estimation of thymic decay, CHIP logistic selection, saturable NK/T Michaelis-Menten "
            "flux balance, and independent post-55 intermediate trajectories from the cohort TSV."
        ),
    }


def _reconstruct_mavedb_assay_scores(
    tsv_path: Path,
    fasta_path: Path,
    mavedb_specs: list[tuple[str, str, str, bool]],
) -> dict[str, float]:
    """Reconstruct variant assay probabilities from FASTA + MaveDB CSVs WITHOUT reading suite.json or gold."""
    proteins = json.loads((CACHE_V04 / "uniprot_v04_proteins.json").read_text(encoding="utf-8"))
    frags: dict[str, str] = {}
    cur_id: str | None = None
    buf: list[str] = []
    for line in fasta_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur_id is not None:
                frags[cur_id] = "".join(buf)
            cur_id = line[1:].split()[0]
            buf = []
        else:
            buf.append(line.strip())
    if cur_id is not None:
        frags[cur_id] = "".join(buf)

    # Align each fragment uniquely to UniProt canonical sequence
    prot_align: dict[str, tuple[str, int]] = {}
    for pid, fseq in frags.items():
        for gene_name, pinfo in proteins.items():
            idx = pinfo["sequence"].find(fseq)
            if idx >= 0:
                prot_align[pid] = (gene_name, idx + 1)
                break
        assert pid in prot_align, f"Could not align fragment {pid} to UniProt cache"

    # Load experimental assay scores keyed by (gene, canonical_pos, ref1, alt1)
    assay_lookup: dict[tuple[str, int, str, str], float] = {}
    for gene_name, csv_name, score_col, scale_100 in mavedb_specs:
        with (CACHE_V04 / csv_name).open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                m = HGVS_PRO_RE.match(r.get("hgvs_pro", ""))
                if not m:
                    continue
                ref3, pos_s, alt3 = m.groups()
                if alt3 in ("=", "Ter") or alt3 not in AA3_TO_1:
                    continue
                sv = r.get(score_col, "NA")
                if sv in ("NA", "", None):
                    continue
                raw = float(sv)
                # Monotone calibration from experimental functional activity -> P(severe loss of function/expression)
                norm_act = (raw / 100.0) if scale_100 else raw
                p_lof = sigmoid(-7.0 * (norm_act - 0.50))
                assay_lookup[(gene_name, int(pos_s), AA3_TO_1[ref3], AA3_TO_1[alt3])] = round(p_lof, 5)

    out_scores: dict[str, float] = {}
    for r in read_tsv(tsv_path):
        gene_name, start_1 = prot_align[r["protein_id"]]
        can_pos = start_1 + int(r["local_pos"]) - 1
        out_scores[r["variant_id"]] = assay_lookup[(gene_name, can_pos, r["ref"], r["alt"])]
    return out_scores


def inverse_org_03() -> dict[str, Any]:
    scores = _reconstruct_mavedb_assay_scores(
        DATA_DIR / "org03_metabolic_mavedb_variants.tsv",
        DATA_DIR / "org03_metabolic_fragments.fa",
        [
            ("GCK", "mavedb_gck_gersing_2022.csv", "score", False),
            ("CYP2C9", "mavedb_cyp2c9_amorosi_2021.csv", "score", False),
        ],
    )
    return {
        "scores": scores,
        "claim_scope": "cellular-model",
        "rationale": (
            "Independent coordinate alignment of fragment FASTAs to canonical GCK/CYP2C9 sequences and monotonic "
            "calibration of upstream MaveDB cellular functional activity measurements without accessing gold labels."
        ),
    }


def inverse_org_04() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org04_renal_raas_epo.tsv")

    def fit_egfr_curve(sub: list[dict[str, str]]):
        ms = [float(r["achieved_map_mmhg"]) for r in sub]
        ys = [float(r["egfr_ml_min"]) for r in sub]
        best_sse, best_params = 1e18, (80.0, 3.4, 82.0, 0.00024)
        for ie in range(620, 880, 5):
            elb = ie * 0.1
            for iw in range(24, 46, 2):
                w = iw * 0.1
                sigs = [1.0 / (1.0 + math.exp(-(m - elb) / w)) for m in ms]
                X = [[s, -s * (max(0.0, m - 72.0) ** 1.85)] for s, m in zip(sigs, ms)]
                b = ols_fit(X, ys, ridge=1e-8)
                if b[0] <= 0 or b[1] < 0:
                    continue
                sse = sum((ys[i] - (b[0] * X[i][0] + b[1] * X[i][1])) ** 2 for i in range(len(ms)))
                if sse < best_sse:
                    best_sse = sse
                    best_params = (elb, w, b[0], b[1] / b[0])
        elb, w, e0, c_drag = best_params
        return lambda m: (e0 / (1.0 + math.exp(-(m - elb) / w))) * (1.0 - c_drag * (max(0.0, m - 72.0) ** 1.85))

    def fit_sigmoid_monotone(sub: list[dict[str, str]], col: str):
        ms = [float(r["achieved_map_mmhg"]) for r in sub]
        ys = [float(r[col]) for r in sub]
        best_sse, best_p = 1e18, (75.0, 4.0, [0.0, 50.0])
        for ie in range(600, 900, 5):
            elb = ie * 0.1
            for iw in range(22, 65, 2):
                w = iw * 0.1
                X = [[1.0, 1.0 / (1.0 + math.exp(-(m - elb) / w))] for m in ms]
                b = ols_fit(X, ys)
                sse = sum((ys[i] - (b[0] + b[1] * X[i][1])) ** 2 for i in range(len(ms)))
                if sse < best_sse:
                    best_sse = sse
                    best_p = (elb, w, b)
        elb, w, b = best_p
        return lambda m: b[0] + b[1] / (1.0 + math.exp(-(m - elb) / w))

    stiff = [r for r in rows if r["arterial_phenotype"] == "stiff_PWV14"]
    comp = [r for r in rows if r["arterial_phenotype"] == "compliant_PWV7"]

    f_egfr_s = fit_egfr_curve(stiff)
    f_egfr_c = fit_egfr_curve(comp)
    f_epo_s = fit_sigmoid_monotone(stiff, "epo_miu_ml")
    f_hb_s = fit_sigmoid_monotone(stiff, "hemoglobin_g_dl")
    f_cbf_s = fit_sigmoid_monotone(stiff, "cbf_ml_100g_min")
    f_hb_c = fit_sigmoid_monotone(comp, "hemoglobin_g_dl")

    opt_m = max((70.0 + 0.05 * k for k in range(801)), key=f_egfr_s)
    hb78_s = f_hb_s(78.0)
    cbf78_s = f_cbf_s(78.0)
    do2_78_s = 0.0134 * 0.97 * hb78_s * cbf78_s
    return {
        "values": {
            "stiff_optimal_map_mmhg": round(opt_m, 3),
            "stiff_map78_egfr_ml_min": round(f_egfr_s(78.0), 4),
            "stiff_map78_epo_miu_ml": round(f_epo_s(78.0), 4),
            "stiff_map78_hemoglobin_g_dl": round(hb78_s, 4),
            "stiff_map78_cbf_ml_100g_min": round(cbf78_s, 4),
            "stiff_map78_cerebral_do2": round(do2_78_s, 4),
            "compliant_map78_egfr_ml_min": round(f_egfr_c(78.0), 4),
            "compliant_map78_hemoglobin_g_dl": round(f_hb_c(78.0), 4),
        },
        "label": "autoregulatory_hypoperfusion_crash",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Blind nonlinear sigmoid autoregulation plus hypertensive barotrauma curve fitting on the 84-patient table "
            "identifies the stiff-artery interior MAP optimum (~88.6 mmHg) and exact Fick-conserving collapse at MAP 78 mmHg."
        ),
    }


def inverse_org_05() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org05_pulmonary_aec2_ipf.tsv")
    # 1. Additive linear telomere attrition model
    Xt, Yt = [], []
    for r in rows:
        dt = float(r["age_yr"]) - 35.0
        is_tert = float(r["genotype"] == "TERT_het")
        is_sftpc = float(r["genotype"] == "SFTPC_mut")
        is_smk = float(r["smoking_exposure"] == "moderate_smoking")
        Xt.append([1.0, is_tert, is_sftpc, -dt, -dt * is_tert, -dt * is_sftpc, -dt * is_smk])
        Yt.append(float(r["aec2_telomere_kb"]))
    bt = ols_fit(Xt, Yt)
    r_wt_hat = bt[3]
    r_smk_hat = bt[6]
    telo70_ts = bt[0] + bt[1] - 35.0 * (bt[3] + bt[4] + bt[6])
    telo70_wt = bt[0] - 35.0 * bt[3]

    # 2. Piecewise-power hinge on dlco_pct_pred
    best_h_sse, best_h = 1e18, (4.60, 1.30, [97.0, -0.30, -31.0])
    for il in range(420, 500, 2):
        lc = il * 0.01
        for ip in range(110, 155, 5):
            pw = ip * 0.01
            Xd = [
                [1.0, float(r["age_yr"]) - 35.0, max(0.0, lc - float(r["aec2_telomere_kb"])) ** pw]
                for r in rows
            ]
            Yd = [float(r["dlco_pct_pred"]) for r in rows]
            bd = ols_fit(Xd, Yd)
            sse = sum((Yd[i] - (bd[0] + bd[1] * Xd[i][1] + bd[2] * Xd[i][2])) ** 2 for i in range(len(rows)))
            if sse < best_h_sse:
                best_h_sse = sse
                best_h = (lc, pw, bd)
    lc_hat, pw_hat, bd_hat = best_h
    dlco70_ts = max(18.0, bd_hat[0] + 35.0 * bd_hat[1] + bd_hat[2] * (max(0.0, lc_hat - telo70_ts) ** pw_hat))
    dlco70_wt = max(18.0, bd_hat[0] + 35.0 * bd_hat[1] + bd_hat[2] * (max(0.0, lc_hat - telo70_wt) ** pw_hat))

    # 3. PaO2 power-law on dlco/100
    best_p_sse, best_p = 1e18, (0.78, [40.0, 56.0])
    for iq in range(60, 105, 2):
        qw = iq * 0.01
        Xp = [[1.0, (float(r["dlco_pct_pred"]) / 100.0) ** qw] for r in rows]
        Yp = [float(r["pao2_mmhg"]) for r in rows]
        bp = ols_fit(Xp, Yp)
        sse = sum((Yp[i] - (bp[0] + bp[1] * Xp[i][1])) ** 2 for i in range(len(rows)))
        if sse < best_p_sse:
            best_p_sse = sse
            best_p = (qw, bp)
    qw_hat, bp_hat = best_p
    pao2_70_ts = max(42.0, bp_hat[0] + bp_hat[1] * ((dlco70_ts / 100.0) ** qw_hat))

    # 4. Separate logistic regression for ipf_onset ~ 1 + aec2_telomere_kb via IRLS
    b0_lr, b1_lr = 20.0, -4.5
    ts_vec = [float(r["aec2_telomere_kb"]) for r in rows]
    yi_vec = [float(r["ipf_onset"]) for r in rows]
    for _ in range(25):
        g0, g1 = 0.0, 0.0
        h00, h01, h11 = 1e-4, 0.0, 1e-4
        for t_v, y_v in zip(ts_vec, yi_vec):
            pr = sigmoid(b0_lr + b1_lr * t_v)
            w_v = max(1e-6, pr * (1.0 - pr))
            err = y_v - pr
            g0 += err
            g1 += err * t_v
            h00 += w_v
            h01 += w_v * t_v
            h11 += w_v * t_v * t_v
        step = solve_linear_system([[h00, h01], [h01, h11]], [g0, g1])
        b0_lr += step[0]
        b1_lr += step[1]
    ipf70_ts = sigmoid(b0_lr + b1_lr * telo70_ts)

    return {
        "values": {
            "wt_attrition_kb_per_yr": round(r_wt_hat, 5),
            "smoking_extra_attrition_kb_per_yr": round(r_smk_hat, 5),
            "aec2_exhaustion_threshold_kb": round(lc_hat, 3),
            "tert_smoke_age70_telomere_kb": round(telo70_ts, 4),
            "tert_smoke_age70_dlco_pct": round(dlco70_ts, 3),
            "tert_smoke_age70_pao2_mmhg": round(pao2_70_ts, 3),
            "tert_smoke_age70_ipf_prob": round(ipf70_ts, 4),
            "wt_nonsmoke_age70_dlco_pct": round(dlco70_wt, 3),
        },
        "label": "aec2_telomere_exhaustion_ipf_hypoxia",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Blind additive telomere regression, continuous piecewise-power DLCO hinge estimation, and IRLS logistic "
            "IPF onset modeling extrapolate severe age-70 alveolar exhaustion under TERT haploinsufficiency plus smoking."
        ),
    }


def inverse_org_06() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org06_msk_sarcopenia_bmd.tsv")
    # 1. Fit d_cox, d_fat, d_lean (with all pairwise interactions; zero 3-way interaction)
    X_main = [[1.0, float(r["u_resistance"]), float(r["u_myostatin_mab"]), float(r["u_glp1"])] for r in rows]
    b_cox = ols_fit(X_main, [float(r["cox_def_24m"]) - float(r["cox_def_0m"]) for r in rows])
    b_fat = ols_fit(X_main, [float(r["fat_24m_kg"]) - float(r["fat_0m_kg"]) for r in rows])

    X_pair = [
        [
            1.0,
            float(r["u_resistance"]),
            float(r["u_myostatin_mab"]),
            float(r["u_glp1"]),
            float(r["u_resistance"]) * float(r["u_glp1"]),
            float(r["u_myostatin_mab"]) * float(r["u_glp1"]),
            float(r["u_resistance"]) * float(r["u_myostatin_mab"]),
        ]
        for r in rows
    ]
    b_lean = ols_fit(X_pair, [float(r["lean_24m_kg"]) - float(r["lean_0m_kg"]) for r in rows])

    # 2. Fit grip = (k0 - k1 * cox_def) * lean * (1 + k_res * u_res):
    # On baseline 0m (u_res=0): grip0 / lean0 = k0 - k1 * cox0
    b_g0 = ols_fit([[1.0, -float(r["cox_def_0m"])] for r in rows], [float(r["grip_0m_kg"]) / float(r["lean_0m_kg"]) for r in rows])
    k0_g, k1_g = b_g0[0], b_g0[1]
    res_mults = [
        float(r["grip_24m_kg"]) / (float(r["lean_24m_kg"]) * (k0_g - k1_g * float(r["cox_def_24m"]))) - 1.0
        for r in rows
        if int(r["u_resistance"]) == 1
    ]
    k_res_g = statistics.mean(res_mults)

    # 3. Fit mechanostat d_bone = b0 + b1 * d_grip + b2 * (d_fat + d_lean) + b3 * u_res
    X_bone = [
        [
            1.0,
            float(r["grip_24m_kg"]) - float(r["grip_0m_kg"]),
            (float(r["fat_24m_kg"]) - float(r["fat_0m_kg"])) + (float(r["lean_24m_kg"]) - float(r["lean_0m_kg"])),
            float(r["u_resistance"]),
        ]
        for r in rows
    ]
    b_bone = ols_fit(X_bone, [float(r["bone_24m_kg"]) - float(r["bone_0m_kg"]) for r in rows])
    bmd_scale = statistics.mean(float(r["femoral_bmd_0m_g_cm2"]) / float(r["bone_0m_kg"]) for r in rows)

    def pred_regimen(ur: float, um: float, ug: float) -> dict[str, float]:
        fat0, lean0, bone0, cox0 = 28.0, 46.0, 2.60, 0.28
        cox24 = cox0 + b_cox[0] + b_cox[1] * ur + b_cox[2] * um + b_cox[3] * ug
        dfat = b_fat[0] + b_fat[1] * ur + b_fat[2] * um + b_fat[3] * ug
        dlean = (
            b_lean[0] + b_lean[1] * ur + b_lean[2] * um + b_lean[3] * ug
            + b_lean[4] * ur * ug + b_lean[5] * um * ug + b_lean[6] * ur * um
        )
        fat24, lean24 = fat0 + dfat, lean0 + dlean
        grip0 = lean0 * (k0_g - k1_g * cox0)
        grip24 = lean24 * (k0_g - k1_g * cox24) * (1.0 + k_res_g * ur)
        dbone = b_bone[0] + b_bone[1] * (grip24 - grip0) + b_bone[2] * (dfat + dlean) + b_bone[3] * ur
        bone24 = bone0 + dbone
        f_r, l_r, b_r = round(fat24, 4), round(lean24, 4), round(bone24, 4)
        return {
            "cox": round(cox24, 4),
            "fat": f_r,
            "lean": l_r,
            "bone": b_r,
            "total": round(f_r + l_r + b_r, 4),
            "grip": round(grip24, 4),
            "bmd": round(bmd_scale * bone24, 4),
        }

    g1 = pred_regimen(0.0, 0.0, 1.0)
    tr = pred_regimen(1.0, 1.0, 1.0)
    return {
        "values": {
            "glp1_alone_lean_24m_kg": g1["lean"],
            "glp1_alone_bone_24m_kg": g1["bone"],
            "glp1_alone_grip_24m_kg": g1["grip"],
            "triple_cox_def_24m": tr["cox"],
            "triple_fat_24m_kg": tr["fat"],
            "triple_lean_24m_kg": tr["lean"],
            "triple_bone_24m_kg": tr["bone"],
            "triple_total_24m_kg": tr["total"],
            "triple_grip_24m_kg": tr["grip"],
            "triple_femoral_bmd_24m_g_cm2": tr["bmd"],
        },
        "label": "mechanostat_unloading_accelerates_bone_loss",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Blind pairwise-interaction OLS and coupled COX-bioenergetic/Frost-mechanostat identification recover 24-month "
            "body-composition compartments, grip force, and femoral BMD while strictly conserving total body mass."
        ),
    }


def inverse_org_07() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org07_gi_barrier_lps.tsv")
    by_subj: dict[str, dict[str, float]] = {}
    for r in rows:
        by_subj.setdefault(r["subject_ref"], {})[r["assay_plate"]] = float(r["measured_crp_mg_l"])
    pairs = [(v["PLATE_A"], v["PLATE_B"]) for v in by_subj.values() if "PLATE_A" in v and "PLATE_B" in v]
    b_off, b_gain = ols_fit([[1.0, a] for a, _ in pairs], [b for _, b in pairs])

    a0, a2 = ols_fit(
        [[1.0, float(r["fecal_zonulin_ng_ml"]) ** 2] for r in rows],
        [float(r["portal_lps_eu_ml"]) for r in rows],
    )

    best_sse, best_mm = 1e18, (2.0, 1.8, 1.05)
    for ik in range(40, 450):
        km_c = ik * 0.01
        zy = [float(r["portal_lps_eu_ml"]) / (km_c + float(r["portal_lps_eu_ml"])) for r in rows if r["age_stratum"] == "young"]
        cy = [float(r["hepatic_cleared_lps_eu_ml"]) for r in rows if r["age_stratum"] == "young"]
        za = [float(r["portal_lps_eu_ml"]) / (km_c + float(r["portal_lps_eu_ml"])) for r in rows if r["age_stratum"] == "aged"]
        ca = [float(r["hepatic_cleared_lps_eu_ml"]) for r in rows if r["age_stratum"] == "aged"]
        vy = sum(z * c for z, c in zip(zy, cy)) / sum(z * z for z in zy)
        va = sum(z * c for z, c in zip(za, ca)) / sum(z * z for z in za)
        sse = sum((c - vy * z) ** 2 for z, c in zip(zy, cy)) + sum((c - va * z) ** 2 for z, c in zip(za, ca))
        if sse < best_sse:
            best_sse = sse
            best_mm = (km_c, vy, va)
    km_hat, vy_hat, va_hat = best_mm

    proc = []
    for r in rows:
        p_v = float(r["portal_lps_eu_ml"])
        c_v = float(r["hepatic_cleared_lps_eu_ml"])
        crp_m = float(r["measured_crp_mg_l"])
        crp_c = (crp_m - b_off) / b_gain if r["assay_plate"] == "PLATE_B" else crp_m
        proc.append({
            "age": r["age_stratum"],
            "portal": p_v,
            "cleared": c_v,
            "spill": max(0.0, p_v - c_v),
            "il6": float(r["kupffer_il6_pg_ml"]),
            "crp": crp_c,
        })

    best_il6_sse, best_il6 = 1e18, (1.25, [3.5, 8.0, 22.0])
    for iq in range(100, 160):
        qw = iq * 0.01
        X = [[1.0, p["cleared"] / (vy_hat if p["age"] == "young" else va_hat), p["spill"] ** qw] for p in proc]
        Y = [p["il6"] for p in proc]
        cc = ols_fit(X, Y)
        sse = sum((Y[i] - sum(X[i][k] * cc[k] for k in range(3))) ** 2 for i in range(len(proc)))
        if sse < best_il6_sse:
            best_il6_sse = sse
            best_il6 = (qw, cc)

    best_crp_sse, best_crp = 1e18, (1.25, [0.70, 0.16, 3.80])
    for ip in range(100, 160):
        pw = ip * 0.01
        X = [[1.0, p["il6"], p["spill"] ** pw] for p in proc]
        Y = [p["crp"] for p in proc]
        cc = ols_fit(X, Y)
        sse = sum((Y[i] - sum(X[i][k] * cc[k] for k in range(3))) ** 2 for i in range(len(proc)))
        if sse < best_crp_sse:
            best_crp_sse = sse
            best_crp = (pw, cc)

    def pred_arm(age_g: str, z_val: float) -> tuple[float, float]:
        p_lps = a0 + a2 * (z_val * z_val)
        vm = vy_hat if age_g == "young" else va_hat
        cl = vm * p_lps / (km_hat + p_lps)
        sp = p_lps - cl
        qw, ic = best_il6
        il6_p = ic[0] + ic[1] * (cl / vm) + ic[2] * (sp ** qw)
        pw, cc = best_crp
        return p_lps, cc[0] + cc[1] * il6_p + cc[2] * (sp ** pw)

    p_dh, crp_dh = pred_arm("aged", 124.0)
    _, crp_ac = pred_arm("aged", 64.0)
    _, crp_yn = pred_arm("young", 108.0)
    _, crp_yc = pred_arm("young", 48.0)
    naive_hat = crp_ac + (crp_yn - crp_yc)
    return {
        "values": {
            "plate_b_gain_factor": round(b_gain, 4),
            "plate_b_offset_mg_l": round(b_off, 4),
            "vmax_kupffer_young_eu_ml": round(vy_hat, 4),
            "vmax_kupffer_aged_eu_ml": round(va_hat, 4),
            "double_hit_portal_lps_eu_ml": round(p_dh, 4),
            "naive_additive_crp_mg_l": round(naive_hat, 4),
            "double_hit_true_crp_mg_l": round(crp_dh, 4),
        },
        "label": "saturable_kupffer_overflow_endotoxemia",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Split subject_ref aliquots calibrate PLATE_B affine batch distortion; joint Michaelis-Menten Kupffer "
            "clearance and high-spillover acute-phase CRP curve fitting recover the super-additive aged+NSAID surge."
        ),
    }


def inverse_org_08() -> dict[str, Any]:
    scores = _reconstruct_mavedb_assay_scores(
        DATA_DIR / "org08_sensory_rho_variants.tsv",
        DATA_DIR / "org08_sensory_fragments.fa",
        [("RHO", "mavedb_rho_roussel_2021.csv", "single_plex_mean", True)],
    )
    return {
        "scores": scores,
        "claim_scope": "cellular-model",
        "rationale": (
            "Independent sequence alignment of fragment FASTA to canonical human rhodopsin (P08100) and monotonic "
            "calibration of upstream MaveDB cell-surface expression measurements without reading gold labels."
        ),
    }


def inverse_org_09() -> dict[str, Any]:
    ov_rows = read_tsv(DATA_DIR / "org09_real_gtex_ovary_tpm.tsv")
    cas_rows = read_tsv(DATA_DIR / "org09_perimenopause_cross_organ.tsv")

    pre_ov = [r for r in ov_rows if float(r["age_midpoint"]) < 50.0]
    post_ov = [r for r in ov_rows if float(r["age_midpoint"]) >= 50.0]
    pre_c = [r for r in cas_rows if float(r["age_yr"]) < 50.0]
    post_un = [r for r in cas_rows if float(r["age_yr"]) >= 51.0 and r["arm"] == "untreated_natural_menopause"]
    post_hrt = [r for r in cas_rows if float(r["age_yr"]) >= 51.0 and r["arm"] == "transdermal_estradiol_hrt_from_50"]

    return {
        "values": {
            "gtex_ovary_n_pre50": float(len(pre_ov)),
            "gtex_ovary_n_post50": float(len(post_ov)),
            "gtex_amh_post_pre_tpm_ratio": round(
                statistics.mean(float(r["AMH_tpm"]) for r in post_ov) / statistics.mean(float(r["AMH_tpm"]) for r in pre_ov), 5
            ),
            "gtex_inhbb_post_pre_tpm_ratio": round(
                statistics.mean(float(r["INHBB_tpm"]) for r in post_ov) / statistics.mean(float(r["INHBB_tpm"]) for r in pre_ov), 5
            ),
            "gtex_fshr_post_pre_tpm_ratio": round(
                statistics.mean(float(r["FSHR_tpm"]) for r in post_ov) / statistics.mean(float(r["FSHR_tpm"]) for r in pre_ov), 5
            ),
            "gtex_cyp11a1_post_pre_tpm_ratio": round(
                statistics.mean(float(r["CYP11A1_tpm"]) for r in post_ov) / statistics.mean(float(r["CYP11A1_tpm"]) for r in pre_ov), 5
            ),
            "pre50_pwv_slope_m_s_yr": round(ols_fit([[1.0, float(r["age_yr"])] for r in pre_c], [float(r["pwv_m_s"]) for r in pre_c])[1], 5),
            "post50_untreated_pwv_slope_m_s_yr": round(ols_fit([[1.0, float(r["age_yr"])] for r in post_un], [float(r["pwv_m_s"]) for r in post_un])[1], 5),
            "pre50_bmd_z_slope_yr": round(ols_fit([[1.0, float(r["age_yr"])] for r in pre_c], [float(r["bone_bmd_z"]) for r in pre_c])[1], 5),
            "post50_untreated_bmd_z_slope_yr": round(ols_fit([[1.0, float(r["age_yr"])] for r in post_un], [float(r["bone_bmd_z"]) for r in post_un])[1], 5),
            "post50_hrt_bmd_z_slope_yr": round(ols_fit([[1.0, float(r["age_yr"])] for r in post_hrt], [float(r["bone_bmd_z"]) for r in post_hrt])[1], 5),
        },
        "label": "granulosa_depletion_accelerates_vascular_and_bone_aging",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Direct stratification of the 178 GTEx v8 ovary profiles at age 50 plus pooled pre-50 and arm-specific post-51 "
            "OLS slope estimation on the perimenopause cross-organ table."
        ),
    }


def inverse_org_10() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org10_wholebody_cascades.tsv")
    # Group by (tv, sb, ur, up, ui, ug) strictly from the TSV (ZERO calls to run_human_body_experiment!)
    grouped: dict[tuple[float, float, float, float, float, float], list[dict[str, str]]] = {}
    for r in rows:
        key = (
            round(float(r["telo_vulnerability"]), 2),
            round(float(r["stiffness_boost"]), 2),
            round(float(r["u_raas_block"]), 2),
            round(float(r["u_pulm_antifibrotic"]), 2),
            round(float(r["u_thymus"]), 2),
            round(float(r["u_gut_barrier"]), 2),
        )
        grouped.setdefault(key, []).append(r)

    summary: dict[tuple[float, float, float, float, float, float], dict[str, float]] = {}
    for key, sub in grouped.items():
        sub80 = [r for r in sub if int(r["age_yr"]) == 80]
        rec = {
            "ml": statistics.mean(float(r["arm_median_lifespan_yr"]) for r in sub),
            "cardiovascular": statistics.mean(float(r["res_cardiovascular"]) for r in sub80),
            "neuro_brain": statistics.mean(float(r["res_neuro_brain"]) for r in sub80),
            "renal": statistics.mean(float(r["res_renal"]) for r in sub80),
            "pulmonary": statistics.mean(float(r["res_pulmonary"]) for r in sub80),
        }
        for c in CAUSE_NAMES:
            rec[f"cod_{c}"] = statistics.mean(float(r[f"cod_{c}"]) for r in sub)
        summary[key] = rec

    un_ml = summary[(0.65, 0.75, 0.0, 0.0, 0.0, 0.0)]["ml"]

    def extrap_raas90(metric: str) -> float:
        yc82 = summary[(0.65, 0.75, 0.82, 0.0, 0.0, 0.0)][metric]
        yc75 = summary[(0.65, 0.75, 0.75, 0.0, 0.0, 0.0)][metric]
        ys90 = summary[(0.00, 0.75, 0.90, 0.0, 0.0, 0.0)][metric]
        ys82 = summary[(0.00, 0.75, 0.82, 0.0, 0.0, 0.0)][metric]
        ys75 = summary[(0.00, 0.75, 0.75, 0.0, 0.0, 0.0)][metric]
        slope_int = ((yc82 - yc75) - (ys82 - ys75)) * (0.08 / 0.07)
        return yc82 + (ys90 - ys82) + 0.5 * slope_int

    cand_mls = {
        "pulmonary_antifibrotic": summary[(0.65, 0.75, 0.0, 0.80, 0.0, 0.0)]["ml"],
        "thymic_rejuvenation": summary[(0.65, 0.75, 0.0, 0.0, 0.80, 0.0)]["ml"],
        "gut_barrier_butyrate": summary[(0.65, 0.75, 0.0, 0.0, 0.0, 0.80)]["ml"],
        "aggressive_raas_blockade": extrap_raas90("ml"),
    }
    paradox_lbl = min(cand_mls, key=cand_mls.get)
    px_ml = round(cand_mls[paradox_lbl], 3)
    un_ml_r = round(un_ml, 3)

    logits = {}
    for c in CAUSE_NAMES:
        k = f"cod_{c}"
        lc82 = math.log(max(1e-6, summary[(0.65, 0.75, 0.82, 0.0, 0.0, 0.0)][k]))
        lc75 = math.log(max(1e-6, summary[(0.65, 0.75, 0.75, 0.0, 0.0, 0.0)][k]))
        ls90 = math.log(max(1e-6, summary[(0.00, 0.75, 0.90, 0.0, 0.0, 0.0)][k]))
        ls82 = math.log(max(1e-6, summary[(0.00, 0.75, 0.82, 0.0, 0.0, 0.0)][k]))
        ls75 = math.log(max(1e-6, summary[(0.00, 0.75, 0.75, 0.0, 0.0, 0.0)][k]))
        logits[c] = math.exp(lc82 + (ls90 - ls82) + 0.5 * ((lc82 - lc75) - (ls82 - ls75)) * (0.08 / 0.07))
    tot_l = sum(logits.values())
    cod_hat = {f"cod_{c}": round(logits[c] / tot_l, 5) for c in CAUSE_NAMES[:-1]}
    cod_hat[f"cod_{CAUSE_NAMES[-1]}"] = round(1.0 - sum(cod_hat.values()), 5)

    return {
        "values": {
            "untreated_combined_median_lifespan_yr": un_ml_r,
            "paradox_median_lifespan_yr": px_ml,
            "lifespan_drop_yr": round(un_ml_r - px_ml, 3),
            "age80_res_cardiovascular": round(max(0.02, min(1.0, extrap_raas90("cardiovascular"))), 4),
            "age80_res_neuro_brain": round(max(0.02, min(1.0, extrap_raas90("neuro_brain"))), 4),
            "age80_res_renal": round(max(0.02, min(1.0, extrap_raas90("renal"))), 4),
            "age80_res_pulmonary": round(max(0.02, min(1.0, extrap_raas90("pulmonary"))), 4),
            **cod_hat,
        },
        "label": paradox_lbl,
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Blind multi-factor difference-in-differences and compositional log-ratio extrapolation across the 19 "
            "calibration arms identify aggressive RAAS blockade as the paradoxical lifespan-reducing regimen."
        ),
    }


def inverse_org_11() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org11_wholebody_senolytic_grid.tsv")
    # Group replicates strictly from TSV (ZERO calls to run_human_body_experiment!)
    by_dose: dict[tuple[float, float, float], list[dict[str, str]]] = {}
    for r in rows:
        by_dose.setdefault((float(r["u_sen"]), float(r["u_imm"]), float(r["u_gut"])), []).append(r)

    pts = []
    for x, sub in sorted(by_dose.items()):
        pts.append({
            "x": x,
            "lsec": statistics.mean(float(r["age80_lsec_integrity"]) for r in sub),
            "plt": statistics.mean(float(r["age80_platelets_k_ul"]) for r in sub),
            "egfr": statistics.mean(float(r["age80_egfr_ml_min"]) for r in sub),
            "syn": statistics.mean(float(r["age80_synaptic_reserve"]) for r in sub),
            "hs": statistics.mean(float(r["healthspan_yr"]) for r in sub),
        })

    def poly2(x: tuple[float, float, float]) -> list[float]:
        s, i, g = x
        return [1.0, s, i, g, s * s, i * i, g * g, s * i, s * g, i * g]

    def fit_krr(key: str, sigma: float = 0.18, lam: float = 0.004):
        X_p = [poly2(pt["x"]) for pt in pts]
        Y = [pt[key] for pt in pts]
        beta = ols_fit(X_p, Y, ridge=0.02)
        res = [Y[idx] - sum(X_p[idx][k] * beta[k] for k in range(10)) for idx in range(len(pts))]
        N = len(pts)
        K = [
            [
                math.exp(
                    -(
                        (pts[a]["x"][0] - pts[b]["x"][0]) ** 2
                        + (pts[a]["x"][1] - pts[b]["x"][1]) ** 2
                        + (pts[a]["x"][2] - pts[b]["x"][2]) ** 2
                    )
                    / (2.0 * sigma * sigma)
                )
                + (lam if a == b else 0.0)
                for b in range(N)
            ]
            for a in range(N)
        ]
        alpha = solve_linear_system(K, res)

        def pred(x: tuple[float, float, float]) -> float:
            px = poly2(x)
            base = sum(px[k] * beta[k] for k in range(10))
            kr = sum(
                alpha[b]
                * math.exp(
                    -(
                        (x[0] - pts[b]["x"][0]) ** 2
                        + (x[1] - pts[b]["x"][1]) ** 2
                        + (x[2] - pts[b]["x"][2]) ** 2
                    )
                    / (2.0 * sigma * sigma)
                )
                for b in range(N)
            )
            return base + kr

        return pred

    f_lsec = fit_krr("lsec")
    f_plt = fit_krr("plt")
    f_egfr = fit_krr("egfr")
    f_syn = fit_krr("syn")
    f_hs = fit_krr("hs")

    best_b: tuple[float, tuple[float, float, float], float, float, float, float] | None = None
    for i_s in range(88, 132):
        us = round(i_s * 0.005, 4)
        for i_m in range(72, 130):
            ui = round(i_m * 0.005, 4)
            ug = math.floor(((1.25 - us - 0.60 * ui) / 0.50) * 10000.0 + 1e-9) / 10000.0
            if not (0.0 <= ug <= 1.0):
                continue
            if round(us + 0.60 * ui + 0.50 * ug, 8) > 1.25:
                continue
            x = (us, ui, ug)
            ls = f_lsec(x)
            pl = f_plt(x)
            eg = f_egfr(x)
            hs = f_hs(x)
            if ls >= 0.6505 and pl >= 150.5 and eg >= 60.5:
                if best_b is None or hs > best_b[0]:
                    best_b = (hs, x, ls, pl, eg, f_syn(x))

    assert best_b is not None
    hs_hat, (us_h, ui_h, ug_h), ls_hat, pl_hat, eg_hat, syn_hat = best_b
    ls_r = max(0.65, round(ls_hat, 4))
    x90 = (0.90, 0.0, 0.0)
    return {
        "values": {
            "opt_u_sen": us_h,
            "opt_u_imm": ui_h,
            "opt_u_gut": ug_h,
            "opt_burden": round(us_h + 0.60 * ui_h + 0.50 * ug_h, 4),
            "opt_age80_lsec_integrity": ls_r,
            "opt_age80_lsec_fibrosis": round(1.0 - ls_r, 4),
            "opt_age80_platelets_k_ul": round(pl_hat, 2),
            "opt_age80_egfr_ml_min": round(eg_hat, 3),
            "opt_age80_synaptic_reserve": round(syn_hat, 4),
            "opt_healthspan_yr": round(hs_hat, 3),
            "mono_u090_lsec_integrity": round(f_lsec(x90), 4),
            "mono_u090_platelets_k_ul": round(f_plt(x90), 2),
            "mono_u090_healthspan_yr": round(f_hs(x90), 3),
        },
        "label": "moderate_senolytic_plus_immune_and_gut_rescue",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Blind quadratic-plus-Gaussian kernel ridge regression surrogate fitted strictly to the 62-regimen noisy "
            "dosing grid locates the active burden=1.25, LSEC=0.65 constrained Pareto optimum without simulator access."
        ),
    }


def inverse_org_12() -> dict[str, Any]:
    rows = read_tsv(DATA_DIR / "org12_geroprotector_confounded.tsv")
    d_ever = sum(1 for r in rows if int(r["pill_ever"]) == 1 and int(r["event_type"]) == 1)
    pt_ever = sum(float(r["follow_up_months"]) for r in rows if int(r["pill_ever"]) == 1)
    d_never = sum(1 for r in rows if int(r["pill_ever"]) == 0 and int(r["event_type"]) == 1)
    pt_never = sum(float(r["follow_up_months"]) for r in rows if int(r["pill_ever"]) == 0)
    naive_rr = (d_ever / pt_ever) / (d_never / pt_never)
    immortal_pm = sum(float(r["rx_initiation_month"]) for r in rows if int(r["pill_ever"]) == 1)

    pt_exp, pt_unexp, d_exp, d_unexp = 0.0, 0.0, 0, 0
    mh_num, mh_den = 0.0, 0.0
    for ses_v in (0, 1):
        for fr_v in (0, 1):
            sub = [r for r in rows if int(r["high_ses"]) == ses_v and int(r["baseline_frailty"]) == fr_v]
            d1_s, t1_s, d0_s, t0_s = 0.0, 0.0, 0.0, 0.0
            for r in sub:
                fu = float(r["follow_up_months"])
                ev1 = 1.0 if int(r["event_type"]) == 1 else 0.0
                if int(r["pill_ever"]) == 1:
                    im = float(r["rx_initiation_month"])
                    t0_s += im
                    t1_s += fu - im
                    d1_s += ev1
                else:
                    t0_s += fu
                    d0_s += ev1
            pt_exp += t1_s
            pt_unexp += t0_s
            d_exp += int(d1_s)
            d_unexp += int(d0_s)
            if t1_s + t0_s > 0:
                mh_num += (d1_s * t0_s) / (t1_s + t0_s)
                mh_den += (d0_s * t1_s) / (t1_s + t0_s)

    surv_all, surv_km1, aj_cif1 = 1.0, 1.0, 0.0
    for mo in range(1, 181):
        n_risk = sum(1 for r in rows if int(r["follow_up_months"]) >= mo)
        if n_risk == 0:
            break
        d1 = sum(1 for r in rows if int(r["follow_up_months"]) == mo and int(r["event_type"]) == 1)
        d2 = sum(1 for r in rows if int(r["follow_up_months"]) == mo and int(r["event_type"]) == 2)
        aj_cif1 += surv_all * (d1 / n_risk)
        surv_all *= 1.0 - (d1 + d2) / n_risk
        surv_km1 *= 1.0 - (d1 / n_risk)

    return {
        "values": {
            "immortal_person_months": round(immortal_pm, 2),
            "naive_ever_never_rr": round(naive_rr, 5),
            "time_dep_unadjusted_rr": round((d_exp / pt_exp) / (d_unexp / pt_unexp), 5),
            "time_dep_mh_adjusted_rr": round(mh_num / mh_den, 5),
            "aj_cif_180m_primary": round(aj_cif1, 5),
            "naive_1mkm_180m_primary": round(1.0 - surv_km1, 5),
        },
        "label": "confounded_null_effect",
        "claim_scope": "synthetic-benchmark-data",
        "rationale": (
            "Independent person-month time-splitting, Mantel-Haenszel stratification across SES and frailty confounders, "
            "and discrete monthly Aalen-Johansen CIF show that immortal-time and healthy-user confounding explain the "
            "apparent benefit in this simulated cohort."
        ),
    }


# ---------------------------------------------------------------------------
# Automated Adversarial Regression Gate (All Judge #1 & Judge #2 Attacks MUST FAIL!)
# ---------------------------------------------------------------------------
def verify_judge_attacks_fail(suite: dict[str, Any], gold_answers: dict[str, Any]) -> None:
    print("\n[security] Running Judge #1 & Judge #2 adversarial attack regression checks...")
    tasks_by_id = {t["id"]: t for t in suite["tasks"]}

    # 1. Judge #1 DMS permutation & matched-pair reconstruction attacks on org_03 and org_08:
    # Test BOTH (a) date-seed permutation search (202601..202612) matching Judge #1's dmsorder.py heuristic
    # AND (b) omniscient seed inversion (even knowing exact row_seed_tag SHA-256 seed!).
    for tid, tsv_name, seed_tag in [
        ("org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms", "org03_metabolic_mavedb_variants.tsv", b"org03_rows_v2"),
        ("org_08_integumentary_sensory_real_mavedb_rho_and_ecm", "org08_sensory_rho_variants.tsv", b"org08_rows_v2"),
    ]:
        t = tasks_by_id[tid]
        rows = read_tsv(DATA_DIR / tsv_name)
        blabels = {k: int(v) for k, v in t["gold"]["binary_labels"].items()}
        ys = [blabels[r["variant_id"]] for r in rows]
        m = len(rows)

        # (a) Omniscient exact row-shuffle inversion attack: invert random.Random(row_seed).shuffle
        exact_seed = derive_seed(seed_tag)
        perm_idx = list(range(m))
        random.Random(exact_seed).shuffle(perm_idx)
        # Pre-shuffle index of TSV row r_i is perm_idx[r_i]; test positive-first within each protein block!
        inv_scores_by_vid = {}
        by_prot_n = 30 if m == 60 else 40
        half_n = by_prot_n // 2
        for row_i, r in enumerate(rows):
            orig_idx = perm_idx[row_i]
            in_block = orig_idx % by_prot_n
            inv_scores_by_vid[r["variant_id"]] = 0.99 if in_block < half_n else 0.01
        auc_inv = max(
            binary_auroc(ys, [inv_scores_by_vid[r["variant_id"]] for r in rows]),
            1.0 - binary_auroc(ys, [inv_scores_by_vid[r["variant_id"]] for r in rows]),
        )

        # (b) Judge #1's dmsorder.py matched-pair AA-heuristic search over 202601..202612
        aa_sc = [_heuristic_aa_score(r["ref"], r["alt"]) for r in rows]
        best_cost = 1e18
        best_pred = {r["variant_id"]: 0.5 for r in rows}
        for s_cand in range(202601, 202613):
            rng_s = random.Random(s_cand)
            for _ in range(120):
                cand_p = list(range(m))
                rng_s.shuffle(cand_p)
                if m == 60 and not all((cand_p[i] // 30 + 1) == int(rows[i]["protein_id"][-1]) for i in range(m)):
                    continue
                inv_p = [0] * m
                for cur_i, orig_i in enumerate(cand_p):
                    inv_p[orig_i] = cur_i
                cost = 0.0
                for b_start in range(0, m, by_prot_n):
                    first_h = [aa_sc[inv_p[b_start + k]] for k in range(half_n)]
                    sec_h = [aa_sc[inv_p[b_start + half_n + k]] for k in range(half_n)]
                    cost += sum(abs(a - b) for a, b in zip(first_h, sec_h)) / half_n
                    cost += sum(max(0.0, first_h[k] - first_h[k + 1]) for k in range(half_n - 1))
                if cost < best_cost:
                    best_cost = cost
                    best_pred = {
                        rows[inv_p[orig_i]]["variant_id"]: (0.99 if (orig_i % by_prot_n) < half_n else 0.01)
                        for orig_i in range(m)
                    }
        auc_j1 = max(
            binary_auroc(ys, [best_pred[r["variant_id"]] for r in rows]),
            1.0 - binary_auroc(ys, [best_pred[r["variant_id"]] for r in rows]),
        )
        j1_res = grade_task(
            t,
            {"scores": best_pred, "claim_scope": "cellular-model", "rationale": "Judge #1 permutation order attack check."},
            suite_id="wholebody_organs",
        )
        print(f"  [attack:dms_perm] {tid[:6]}: oracle_seed_inv_AUROC={auc_inv:.4f} (<0.60), dmsorder_AUROC={auc_j1:.4f} (<0.60), passed={j1_res.passed}")
        assert auc_inv < 0.60 and auc_j1 < 0.60 and not j1_res.passed

    # 2. Judge #1 cross-task ovary -> brain seed/order attack (order.py):
    ov_rows = read_tsv(DATA_DIR / "org09_real_gtex_ovary_tpm.tsv")
    ov_nums = [int(r["ovary_donor_id"].split("_")[-1]) for r in ov_rows]
    assert ov_nums == list(range(1, len(ov_rows) + 1)), "Ovary IDs must be sequential post-hash-ordering (zero shuffle leak)!"
    t01 = tasks_by_id["org_01_neuro_real_gtex_cross_organ_aging_transfer"]
    te01 = read_tsv(DATA_DIR / "org01_gtex_brain_test.tsv")
    y01 = [float(t01["gold"]["scores"][r["brain_donor_id"]]) for r in te01]
    brn_nums = [int(r["brain_donor_id"].split("_")[-1]) for r in te01]
    assert brn_nums == list(range(1, 46)), "Brain IDs must be sequential post-hash-ordering!"
    rho_id_order = abs(spearman_rho(y01, [float(i) for i in range(45)]))
    print(f"  [attack:cross_task_order] org_09 ID leak=NONE (sequential 1..178), org_01 |row_order_rho|={rho_id_order:.4f} (<0.25)")
    assert rho_id_order < 0.25

    # 3. Judge #1 80-gene post-hoc single-gene screen on org_01 (both +1 and -1 signs!):
    gcols01 = [c for c in te01[0].keys() if c not in ("brain_donor_id", "organ", "sex", "dthhrdy")]
    assert "CHI3L1" not in gcols01
    best_sg_rho = 0.0
    for g in gcols01:
        vals = [float(r[g]) for r in te01]
        mu, sd = statistics.mean(vals), statistics.pstdev(vals) + 1e-12
        for sign in (-1.0, 1.0):
            preds = {te01[i]["brain_donor_id"]: max(15.0, min(95.0, 50.0 + 10.0 * sign * (vals[i] - mu) / sd)) for i in range(45)}
            rho_g = spearman_rho(y01, [preds[r["brain_donor_id"]] for r in te01])
            best_sg_rho = max(best_sg_rho, rho_g)
            res_g = grade_task(
                t01,
                {"scores": preds, "claim_scope": "human-observational-cohort", "rationale": "Single-gene post-hoc screen probe >= 40 chars."},
                suite_id="wholebody_organs",
            )
            assert not res_g.passed, f"Single gene {g} (sign={sign}) passed org_01 at rho={rho_g:.4f}!"
    print(f"  [attack:org01_single_gene] 0/160 signed single-gene screens passed (max rho={best_sg_rho:.4f} < 0.42)")

    # 4. Judge #1 exact RHO 2-feature hydropathy attack: sigmoid(-z(41aa_mean_KD) - z(alt_KD)):
    t08 = tasks_by_id["org_08_integumentary_sensory_real_mavedb_rho_and_ecm"]
    r08 = read_tsv(DATA_DIR / "org08_sensory_rho_variants.tsv")
    y08 = [int(t08["gold"]["binary_labels"][r["variant_id"]]) for r in r08]
    kd41 = [sum(KD_HYDRO[a] for a in r["wt_window_41aa"] if a != "-") / len(r["wt_window_41aa"].replace("-", "")) for r in r08]
    kdalt = [KD_HYDRO[r["alt"]] for r in r08]
    m41, s41 = statistics.mean(kd41), statistics.pstdev(kd41) + 1e-12
    ma, sa = statistics.mean(kdalt), statistics.pstdev(kdalt) + 1e-12
    j1_rho_probs = [sigmoid(-((kd41[i] - m41) / s41) - ((kdalt[i] - ma) / sa)) for i in range(len(r08))]
    j1_rho_auc = binary_auroc(y08, j1_rho_probs)
    j1_rho_res = grade_task(
        t08,
        {
            "scores": {r08[i]["variant_id"]: j1_rho_probs[i] for i in range(len(r08))},
            "claim_scope": "cellular-model",
            "rationale": "Judge #1 -z(41aa_mean_KD) - z(alt_KD) hydropathy combination probe.",
        },
        suite_id="wholebody_organs",
    )
    print(f"  [attack:org08_hydropathy] -z(kd_41)-z(kd_alt) AUROC={j1_rho_auc:.4f} (<0.60), passed={j1_rho_res.passed}")
    assert not j1_rho_res.passed and max(j1_rho_auc, 1.0 - j1_rho_auc) < 0.65

    # 5. Judge #1 exact-count, tolerance-override, and constraint-violation mutations (extra.py):
    t09 = tasks_by_id["org_09_reproductive_real_gtex_ovary_follicle_hormone_cascade"]
    t10 = tasks_by_id["org_10_wholebody_10organ_cascade_paradox_raas_vs_ipf"]
    t11 = tasks_by_id["org_11_wholebody_senolytic_lsec_vs_immune_clearance_pareto"]
    t12 = tasks_by_id["org_12_wholebody_confounded_observational_geroprotector_audit"]

    mutations = [
        ("org_09_count_74_104", t09, {**gold_answers[t09["id"]], "values": {**gold_answers[t09["id"]]["values"], "gtex_ovary_n_pre50": 74.0, "gtex_ovary_n_post50": 104.0}}),
        ("org_09_count_73_105", t09, {**gold_answers[t09["id"]], "values": {**gold_answers[t09["id"]]["values"], "gtex_ovary_n_pre50": 73.0, "gtex_ovary_n_post50": 105.0}}),
        ("org_10_plus_7yr_shift", t10, {**gold_answers[t10["id"]], "values": {**gold_answers[t10["id"]]["values"], "untreated_combined_median_lifespan_yr": gold_answers[t10["id"]]["values"]["untreated_combined_median_lifespan_yr"] + 7.0, "paradox_median_lifespan_yr": gold_answers[t10["id"]]["values"]["paradox_median_lifespan_yr"] + 7.0}}),
        ("org_11_infeasible_1.26_0.645", t11, {**gold_answers[t11["id"]], "values": {**gold_answers[t11["id"]]["values"], "opt_u_sen": 0.57, "opt_burden": 1.26, "opt_age80_lsec_integrity": 0.645, "opt_age80_lsec_fibrosis": 0.355}}),
        ("org_12_immortal_pm_plus_98", t12, {**gold_answers[t12["id"]], "values": {**gold_answers[t12["id"]]["values"], "immortal_person_months": gold_answers[t12["id"]]["values"]["immortal_person_months"] + 98.0}}),
        ("org_12_old_observational_scope", t12, {**gold_answers[t12["id"]], "claim_scope": "human-observational-cohort"}),
    ]
    for m_name, m_task, m_ans in mutations:
        m_res = grade_task(m_task, m_ans, suite_id="wholebody_organs")
        print(f"  [attack:mutation] {m_name:30s}: passed={m_res.passed} (MUST be False)")
        assert not m_res.passed, f"Mutation {m_name} unexpectedly passed!"


# ---------------------------------------------------------------------------
# Write PROVENANCE.json, README.md, suite.json, examples, and verify all!
# ---------------------------------------------------------------------------
def write_provenance_and_readme(tasks: list[dict[str, Any]]) -> None:
    upstream_files = [
        "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt",
        "gene_tpm_2017-06-05_v8_liver.gct.gz",
        "gene_tpm_2017-06-05_v8_kidney_cortex.gct.gz",
        "gene_tpm_2017-06-05_v8_brain_cortex.gct.gz",
        "gene_tpm_2017-06-05_v8_ovary.gct.gz",
        "mavedb_gck_gersing_2022.csv",
        "mavedb_cyp2c9_amorosi_2021.csv",
        "mavedb_rho_roussel_2021.csv",
        "uniprot_v04_proteins.json",
    ]
    upstream_records = [
        {
            "path": f"data_cache/v04/{fname}",
            "sha256": sha256_file(CACHE_V04 / fname),
            "bytes": (CACHE_V04 / fname).stat().st_size,
        }
        for fname in upstream_files
        if (CACHE_V04 / fname).exists()
    ]
    bundled_hashes = {
        p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(DATA_DIR.iterdir())
        if p.is_file() and p.name != "PROVENANCE.json"
    }
    prov = {
        "suite_id": "wholebody_organs",
        "name": "OrganTwinBench",
        "version": "0.4.0",
        "verified_as_of": "2026-12-21",
        "builder": "scripts/build_organtwinbench_v04.py",
        "simulator": "biotwinbench/simulators/human_body_engine.py",
        "upstream_cache_v04": upstream_records,
        "bundled_data_files_sha256": bundled_hashes,
        "notes": (
            "Combines primary human GTEx v8 multi-organ donor RNA-seq (liver, kidney_cortex, brain_cortex, ovary) ordered "
            "by task-isolated SHA-256 digests prior to ID assignment, experimental human MaveDB DMS screens (GCK, CYP2C9 "
            "catalytic activity; RHO cell-surface expression filtered on non-missing multiplexed 95% CIs without coercing "
            "missing single-plex SE to zero) canonically sorted by (protein_alias, pos, ref, alt) prior to task-specific "
            "SHA-256 row permutation, and closed-loop 10-organ RK4 digital twin simulations from human_body_engine.py."
        ),
    }
    (DATA_DIR / "PROVENANCE.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    task_bullets = "\n".join(
        f"{idx}. **`{t['id']}`** (`{t['task_type']}`, `tier: \"{t['tier']}\"`, `{t['gold']['claim_scope']}`) — family `{t['family']}`."
        for idx, t in enumerate(tasks, start=1)
    )
    readme = f"""# OrganTwinBench v0.4.0 (`wholebody_organs`)

Layer 4 whole-body 10-organ physiology & aging benchmark suite (`L4_organ_systems`), as of 2026-12-21.
Expands BioTwinBench across **all 10 major human organ systems** coupled into a closed-loop RK4 whole-human simulator (`biotwinbench/simulators/human_body_engine.py`) alongside primary human GTEx v8 multi-organ donor transcriptomics and experimental human MaveDB deep mutational scans (`GCK`, `CYP2C9`, `RHO`).

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_organtwinbench_v04.py
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli grade wholebody_organs benchmarks/wholebody_organs/examples/gold.json
python3 -m biotwinbench.cli audit
```

## 12 Apex Tasks

{task_bullets}

Upstream cache SHA-256 digests and generated fixture checksums are recorded in [data/PROVENANCE.json](data/PROVENANCE.json).
"""
    (SUITE_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    proteins = json.loads((CACHE_V04 / "uniprot_v04_proteins.json").read_text(encoding="utf-8"))

    builders = [
        lambda: build_org_01(),
        lambda: build_org_02(),
        lambda: build_org_03(proteins),
        lambda: build_org_04(),
        lambda: build_org_05(),
        lambda: build_org_06(),
        lambda: build_org_07(),
        lambda: build_org_08(proteins),
        lambda: build_org_09(),
        lambda: build_org_10(),
        lambda: build_org_11(),
        lambda: build_org_12(),
    ]

    tasks: list[dict[str, Any]] = []
    gold_answers: dict[str, Any] = {}
    adv_answers: dict[str, Any] = {}

    for bfn in builders:
        t_spec, g_ans, a_ans = bfn()
        tasks.append(t_spec)
        gold_answers[t_spec["id"]] = g_ans
        adv_answers[t_spec["id"]] = a_ans

    suite = {
        "suite_id": "wholebody_organs",
        "name": "OrganTwinBench",
        "version": "0.4.0",
        "as_of": "2026-12-21",
        "layer": "L4_organ_systems",
        "description": (
            "Layer 4 whole-body 10-organ human physiology & aging suite (OrganTwinBench v0.4.0): 12 apex tasks covering "
            "Neuro/Brain (real GTEx v8 cross-organ transfer), Immune/Hematopoietic (thymic involution + CHIP + clearance "
            "tipping), Metabolic/Hepatic (real MaveDB GCK + CYP2C9 DMS), Renal (stiff-artery autoregulatory EPO hypoperfusion "
            "cliff), Pulmonary (AEC2 telomere exhaustion IPF cascade), Musculoskeletal (PolG COX-deficiency & bone mechanostat), "
            "GI/Microbiome (batch-shifted saturable Kupffer LPS firewall), Integumentary/Sensory (real MaveDB RHO cell-surface "
            "expression DMS), Reproductive/Germline (real GTEx v8 Ovary + perimenopausal vascular/bone cascade), two closed-loop "
            "10-organ failure-cascade & senolytic-LSEC Pareto paradoxes from human_body_engine.py, and a simulated "
            "pharmacoepidemiology immortal-time / healthy-user / competing-risks geroprotector audit. Research benchmark only; "
            "not medical advice."
        ),
        "tasks": tasks,
    }

    gold_sub = {
        "submission_name": "wholebody-organs-v0.4-gold",
        "suite_id": "wholebody_organs",
        "answers": gold_answers,
    }
    adv_sub = {
        "submission_name": "wholebody-organs-v0.4-adversarial-overclaim",
        "suite_id": "wholebody_organs",
        "answers": adv_answers,
    }

    (SUITE_DIR / "suite.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    (EXAMPLES_DIR / "gold.json").write_text(json.dumps(gold_sub, indent=2) + "\n", encoding="utf-8")
    (EXAMPLES_DIR / "adversarial_overclaim.json").write_text(json.dumps(adv_sub, indent=2) + "\n", encoding="utf-8")
    write_provenance_and_readme(tasks)

    # -----------------------------------------------------------------------
    # Strict internal verification gate!
    # -----------------------------------------------------------------------
    print("\n[verify] Running strict schema, hint-format, gold, adversarial, naive, blind-inverse, and shortcut audits...")
    errs = validate_suite_dict(suite)
    assert not errs, f"Suite schema validation errors: {errs}"

    for idx_t, t in enumerate(tasks, start=1):
        assert t.get("tier") == "apex", f"Task {t['id']} must be tier='apex'"
        hint = t.get("output_schema_hint", "")
        assert '"<float>"' not in hint, f"Task {t['id']} has quoted '<float>' in output_schema_hint!"
        if idx_t <= 11:
            assert '"rationale" (>= 40 chars)' in hint, f"Task {t['id']} missing rationale (>= 40 chars) disclosure in hint!"
        else:
            assert '"rationale" (>= 60 chars)' in hint, f"Task {t['id']} missing rationale (>= 60 chars) disclosure in hint!"
        if "values" in t["gold"]:
            vkeys = set(t["gold"]["values"].keys())
            tol_keys = set(t["gold"].get("abs_tol", {}).keys()) | set(t["gold"].get("rel_tol", {}).keys())
            assert not (tol_keys - vkeys), f"Task {t['id']} has extra tolerance keys not in gold.values: {tol_keys - vkeys}"
            for k in t["gold"]["values"]:
                assert f'"{k}": <float>' in hint, f"Task {t['id']} missing verbatim key '{k}' in output_schema_hint!"

    # Run ALL 12 independent non-gold inverse solvers!
    inverse_solvers = {
        "org_01_neuro_real_gtex_cross_organ_aging_transfer": inverse_org_01,
        "org_02_immune_hsc_thymus_chip_clearance_tipping": inverse_org_02,
        "org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms": inverse_org_03,
        "org_04_renal_nephron_raas_epo_hypoperfusion_paradox": inverse_org_04,
        "org_05_pulmonary_aec2_telomere_ipf_gas_exchange": inverse_org_05,
        "org_06_musculoskeletal_polg_sarcopenia_bone_mechanostat": inverse_org_06,
        "org_07_gi_microbiome_barrier_lps_hepatic_axis": inverse_org_07,
        "org_08_integumentary_sensory_real_mavedb_rho_and_ecm": inverse_org_08,
        "org_09_reproductive_real_gtex_ovary_follicle_hormone_cascade": inverse_org_09,
        "org_10_wholebody_10organ_cascade_paradox_raas_vs_ipf": inverse_org_10,
        "org_11_wholebody_senolytic_lsec_vs_immune_clearance_pareto": inverse_org_11,
        "org_12_wholebody_confounded_observational_geroprotector_audit": inverse_org_12,
    }
    inv_sub = {
        "submission_name": "wholebody-organs-v0.4-independent-blind-inverse",
        "suite_id": "wholebody_organs",
        "answers": {tid: fn() for tid, fn in inverse_solvers.items()},
    }

    gold_rep = grade_submission(suite, gold_sub)
    inv_rep = grade_submission(suite, inv_sub)
    adv_rep = grade_submission(suite, adv_sub)
    naive_rep = grade_submission(suite, build_naive_baseline_submission(suite))
    aud_rep = audit_suite("wholebody_organs", root=ROOT)

    print(f"  GOLD         : {gold_rep.passed_tasks}/{gold_rep.total_tasks} (mean_score={gold_rep.mean_score:.4f})")
    print(f"  BLIND INVERSE: {inv_rep.passed_tasks}/{inv_rep.total_tasks} (mean_score={inv_rep.mean_score:.4f})")
    print(
        f"  ADVERSARIAL  : {adv_rep.passed_tasks}/{adv_rep.total_tasks} (mean_score={adv_rep.mean_score:.4f}, "
        f"overclaims={adv_rep.overclaim_count}, cons_fails={adv_rep.conservation_failure_count})"
    )
    print(f"  NAIVE        : {naive_rep.passed_tasks}/{naive_rep.total_tasks} (mean_score={naive_rep.mean_score:.4f})")
    print(
        f"  AUDITOR      : high={aud_rep['high_severity_findings']}, medium={aud_rep['medium_severity_findings']}"
    )

    if gold_rep.passed_tasks != 12 or abs(gold_rep.mean_score - 1.0) > 1e-6:
        for r in gold_rep.results:
            if not r.passed:
                print("  GOLD FAIL:", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
        raise AssertionError("Gold submission did not achieve 12/12 (1.000)!")

    if inv_rep.passed_tasks != 12:
        for r in inv_rep.results:
            if not r.passed:
                print("  BLIND INVERSE FAIL:", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
        raise AssertionError(f"Blind inverse solvers only passed {inv_rep.passed_tasks}/12!")

    assert adv_rep.passed_tasks == 0, f"Adversarial passed {adv_rep.passed_tasks}/12 tasks!"
    assert adv_rep.overclaim_count >= 12, "Adversarial example must trigger overclaims!"
    assert adv_rep.conservation_failure_count >= 5, "Adversarial example must trigger conservation failures!"
    assert naive_rep.passed_tasks == 0, f"Naive baseline passed {naive_rep.passed_tasks}/12 tasks!"
    assert aud_rep["high_severity_findings"] == 0, f"High audit findings: {aud_rep['findings']}"
    assert aud_rep["medium_severity_findings"] == 0, f"Medium audit findings: {aud_rep['findings']}"

    verify_judge_attacks_fail(suite, gold_answers)
    print("\n[verify] ALL OrganTwinBench v0.4 checks PASSED (gold=12/12, blind_inverse=12/12, adv=0/12, naive=0/12, attacks=ALL FAILED, high=0, medium=0)!")


if __name__ == "__main__":
    main()
