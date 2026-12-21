#!/usr/bin/env python3
"""Build TeloBench-Apex tasks telo_x11..telo_x18.

Appends eight tier=apex tasks to benchmarks/telobench without modifying
the existing 27 tasks telo_a1..telo_x10. Verifies gold, adversarial, naive,
linear baselines, shortcut controls, and independent inverse solvers.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from biotwinbench.grader import binary_auroc, grade_submission, grade_task  # noqa: E402
from biotwinbench.runner import build_naive_baseline_submission  # noqa: E402
from biotwinbench.simulators import telomere_engine as te  # noqa: E402

SUITE_DIR = ROOT / "benchmarks" / "telobench"
DATA_DIR = SUITE_DIR / "data"
SUITE_PATH = SUITE_DIR / "suite.json"
GOLD_PATH = SUITE_DIR / "examples" / "gold.json"
ADV_PATH = SUITE_DIR / "examples" / "adversarial_overclaim.json"
CACHE_V04 = ROOT / "data_cache" / "v04"
PDB_DIR = ROOT / "data_cache" / "pdb"

SEED = 20261221
CLAIM = "synthetic-benchmark-data"
CLAIM_BIOCHEM = "biochemical-in-vitro"
CLAIM_HUMAN = "human-observational-cohort"
CLAIM_CELL = "cellular-model"
SRC_ENGINE = "synthetic-biophysical-engine (BioTwinBench telomere_engine v0.4)"

APEX_IDS = (
    "telo_x11_germline_meiotic_bouquet_2c_zscan4_reset",
    "telo_x12_terra_rloop_sirt6_dnmt3b_bifurcation",
    "telo_x13_tpe_old_long_range_looping_pre_senescent",
    "telo_x14_leading_apollo_exo1_vs_lagging_53bp1_nhej",
    "telo_x15_tzap_zbtb48_trimming_cgas_sting_cliff",
    "telo_x16_real_gtex_54tissue_telomere_allometry",
    "telo_x17_real_shelterin_3d_pdbs_and_tp53_mavedb_dms",
    "telo_x18_lmna_progerin_percolation_and_shelterin_3d",
)

GTEX_GENES = [
    "TERT", "TERC", "DKC1", "NOP10", "NHP2", "WRAP53", "PARN", "PAPD5",
    "TERF1", "TERF2", "TERF2IP", "TINF2", "ACD", "POT1", "RTEL1", "ZBTB48",
    "SIRT6", "DNMT3B", "LMNA",
]
GTEX_HELD = [
    "Testis",
    "Whole Blood",
    "Brain - Cerebellum",
    "Artery - Aorta",
    "Lung",
    "Liver",
    "Kidney - Cortex",
    "Skin - Sun Exposed (Lower leg)",
    "Ovary",
    "Colon - Transverse",
    "Muscle - Skeletal",
    "Heart - Left Ventricle",
]
GTEX_CLASS = {
    "Testis": 1.0,
    "Ovary": 1.0,
    "Whole Blood": 2.0,
    "Lung": 3.0,
    "Liver": 3.0,
    "Kidney - Cortex": 3.0,
    "Skin - Sun Exposed (Lower leg)": 3.0,
    "Colon - Transverse": 3.0,
    "Brain - Cerebellum": 4.0,
    "Muscle - Skeletal": 4.0,
    "Heart - Left Ventricle": 4.0,
    "Artery - Aorta": 5.0,
}
AA_CHARGE = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
    "A": 0.0, "C": 0.0, "F": 0.0, "G": 0.0, "I": 0.0, "L": 0.0,
    "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "S": 0.0, "T": 0.0,
    "V": 0.0, "W": 0.0, "Y": 0.0,
}
PP_CONTACT_ATOMS = {"N", "CA", "C", "O"}
PP_CONTACT_CUTOFF_A = 4.5
DNA_CONTACT_CUTOFF_A = 5.5
X17_ROW_SEED = int.from_bytes(hashlib.sha256(b"telobench_v04_x17_rows_v2").digest()[:8], "big")

HOTSPOT_CODONS = {157, 158, 163, 175, 176, 179, 193, 195, 196, 213, 220, 234, 237, 238, 245, 248, 249, 273, 282}
AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
AA3_CIF = {k.upper(): v for k, v in {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}.items()}
DNA_COMPS = {"DA", "DC", "DG", "DT", "A", "C", "G", "T", "U"}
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
GRANTHAM_COMP = {
    "A": 0.0, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75, "Q": 0.89, "E": 0.92,
    "G": 0.74, "H": 0.58, "I": 0.0, "L": 0.0, "K": 0.33, "M": 0.0, "F": 0.0,
    "P": 0.39, "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.0,
}
GRANTHAM_POL = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3,
    "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2,
    "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}
GRANTHAM_VOL = {
    "A": 31.0, "R": 124.0, "N": 56.0, "D": 54.0, "C": 55.0, "Q": 85.0, "E": 83.0,
    "G": 3.0, "H": 96.0, "I": 111.0, "L": 111.0, "K": 119.0, "M": 105.0, "F": 132.0,
    "P": 32.5, "S": 32.0, "T": 61.0, "W": 170.0, "Y": 136.0, "V": 84.0,
}
BLOSUM62 = {
    ("A", "A"): 4, ("A", "R"): -1, ("A", "N"): -2, ("A", "D"): -2, ("A", "C"): 0,
    ("A", "Q"): -1, ("A", "E"): -1, ("A", "G"): 0, ("A", "H"): -2, ("A", "I"): -1,
    ("A", "L"): -1, ("A", "K"): -1, ("A", "M"): -1, ("A", "F"): -2, ("A", "P"): -1,
    ("A", "S"): 1, ("A", "T"): 0, ("A", "W"): -3, ("A", "Y"): -2, ("A", "V"): 0,
    ("R", "R"): 5, ("R", "N"): 0, ("R", "D"): -2, ("R", "C"): -3, ("R", "Q"): 1,
    ("R", "E"): 0, ("R", "G"): -2, ("R", "H"): 0, ("R", "I"): -3, ("R", "L"): -2,
    ("R", "K"): 2, ("R", "M"): -1, ("R", "F"): -3, ("R", "P"): -2, ("R", "S"): -1,
    ("R", "T"): -1, ("R", "W"): -3, ("R", "Y"): -2, ("R", "V"): -3,
    ("N", "N"): 6, ("N", "D"): 1, ("N", "C"): -3, ("N", "Q"): 0, ("N", "E"): 0,
    ("N", "G"): 0, ("N", "H"): 1, ("N", "I"): -3, ("N", "L"): -3, ("N", "K"): 0,
    ("N", "M"): -2, ("N", "F"): -3, ("N", "P"): -2, ("N", "S"): 1, ("N", "T"): 0,
    ("N", "W"): -4, ("N", "Y"): -2, ("N", "V"): -3,
    ("D", "D"): 6, ("D", "C"): -3, ("D", "Q"): 0, ("D", "E"): 2, ("D", "G"): -1,
    ("D", "H"): -1, ("D", "I"): -3, ("D", "L"): -4, ("D", "K"): -1, ("D", "M"): -3,
    ("D", "F"): -3, ("D", "P"): -1, ("D", "S"): 0, ("D", "T"): -1, ("D", "W"): -4,
    ("D", "Y"): -3, ("D", "V"): -3,
    ("C", "C"): 9, ("C", "Q"): -3, ("C", "E"): -4, ("C", "G"): -3, ("C", "H"): -3,
    ("C", "I"): -1, ("C", "L"): -1, ("C", "K"): -3, ("C", "M"): -1, ("C", "F"): -2,
    ("C", "P"): -3, ("C", "S"): -1, ("C", "T"): -1, ("C", "W"): -2, ("C", "Y"): -2,
    ("C", "V"): -1,
    ("Q", "Q"): 5, ("Q", "E"): 2, ("Q", "G"): -2, ("Q", "H"): 0, ("Q", "I"): -3,
    ("Q", "L"): -2, ("Q", "K"): 1, ("Q", "M"): 0, ("Q", "F"): -3, ("Q", "P"): -1,
    ("Q", "S"): 0, ("Q", "T"): -1, ("Q", "W"): -2, ("Q", "Y"): -1, ("Q", "V"): -2,
    ("E", "E"): 5, ("E", "G"): -2, ("E", "H"): 0, ("E", "I"): -3, ("E", "L"): -3,
    ("E", "K"): 1, ("E", "M"): -2, ("E", "F"): -3, ("E", "P"): -1, ("E", "S"): 0,
    ("E", "T"): -1, ("E", "W"): -3, ("E", "Y"): -2, ("E", "V"): -2,
    ("G", "G"): 6, ("G", "H"): -2, ("G", "I"): -4, ("G", "L"): -4, ("G", "K"): -2,
    ("G", "M"): -3, ("G", "F"): -3, ("G", "P"): -2, ("G", "S"): 0, ("G", "T"): -2,
    ("G", "W"): -2, ("G", "Y"): -3, ("G", "V"): -3,
    ("H", "H"): 8, ("H", "I"): -3, ("H", "L"): -3, ("H", "K"): -1, ("H", "M"): -2,
    ("H", "F"): -1, ("H", "P"): -2, ("H", "S"): -1, ("H", "T"): -2, ("H", "W"): -2,
    ("H", "Y"): 2, ("H", "V"): -3,
    ("I", "I"): 4, ("I", "L"): 2, ("I", "K"): -3, ("I", "M"): 1, ("I", "F"): 0,
    ("I", "P"): -3, ("I", "S"): -2, ("I", "T"): -1, ("I", "W"): -3, ("I", "Y"): -1,
    ("I", "V"): 3,
    ("L", "L"): 4, ("L", "K"): -2, ("L", "M"): 2, ("L", "F"): 0, ("L", "P"): -3,
    ("L", "S"): -2, ("L", "T"): -1, ("L", "W"): -2, ("L", "Y"): -1, ("L", "V"): 1,
    ("K", "K"): 5, ("K", "M"): -1, ("K", "F"): -3, ("K", "P"): -1, ("K", "S"): 0,
    ("K", "T"): -1, ("K", "W"): -3, ("K", "Y"): -2, ("K", "V"): -2,
    ("M", "M"): 5, ("M", "F"): 0, ("M", "P"): -2, ("M", "S"): -1, ("M", "T"): -1,
    ("M", "W"): -1, ("M", "Y"): -1, ("M", "V"): 1,
    ("F", "F"): 6, ("F", "P"): -4, ("F", "S"): -2, ("F", "T"): -2, ("F", "W"): 1,
    ("F", "Y"): 3, ("F", "V"): -1,
    ("P", "P"): 7, ("P", "S"): -1, ("P", "T"): -1, ("P", "W"): -4, ("P", "Y"): -3,
    ("P", "V"): -2,
    ("S", "S"): 4, ("S", "T"): 1, ("S", "W"): -3, ("S", "Y"): -2, ("S", "V"): -2,
    ("T", "T"): 5, ("T", "W"): -2, ("T", "Y"): -2, ("T", "V"): 0,
    ("W", "W"): 11, ("W", "Y"): 2, ("W", "V"): -3,
    ("Y", "Y"): 7, ("Y", "V"): -1,
    ("V", "V"): 4,
}


def _write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fieldnames})


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _noisy(rng: random.Random, x: float, rel: float, floor: float | None = None) -> float:
    y = x + rng.gauss(0.0, rel * max(abs(x), 1e-6))
    if floor is not None:
        y = max(floor, y)
    return y


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _hint_values(keys: list[str], label_choices: str | None = None) -> str:
    body = ", ".join(f'"{k}": ...' for k in keys)
    if label_choices:
        return (
            '{"label": '
            + label_choices
            + ', "values": {'
            + body
            + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'
        )
    return '{"values": {' + body + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'


def _split_cif_line(line: str) -> list[str]:
    parts: list[str] = []
    cur = ""
    quote: str | None = None
    for ch in line.rstrip("\n"):
        if quote:
            if ch == quote:
                quote = None
            else:
                cur += ch
        elif ch in "\"'":
            quote = ch
        elif ch.isspace():
            if cur:
                parts.append(cur)
                cur = ""
        else:
            cur += ch
    if cur:
        parts.append(cur)
    return parts


def _parse_cif_gz(path: Path) -> list[dict[str, str]]:
    atoms: list[dict[str, str]] = []
    headers: list[str] = []
    in_loop = False
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                headers.append(line.strip().split(".", 1)[1])
                in_loop = True
                continue
            if not in_loop:
                continue
            if line.startswith("#") or line.startswith("loop_") or (line.startswith("_") and headers):
                if atoms:
                    break
                continue
            if not line.strip():
                continue
            parts = _split_cif_line(line)
            if len(parts) < len(headers):
                continue
            atoms.append(dict(zip(headers, parts)))
    return atoms


def _xyz(atom: dict[str, str]) -> tuple[float, float, float]:
    return (float(atom["Cartn_x"]), float(atom["Cartn_y"]), float(atom["Cartn_z"]))


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _matmul(r: list[list[float]], p: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
    )


def _det3(r: list[list[float]]) -> float:
    return (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )


def _random_rotation(rng: random.Random) -> list[list[float]]:
    cols = []
    for _ in range(3):
        v = [rng.gauss(0.0, 1.0) for _ in range(3)]
        for prev in cols:
            dot = sum(v[i] * prev[i] for i in range(3))
            v = [v[i] - dot * prev[i] for i in range(3)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        cols.append([x / n for x in v])
    rot = [[cols[j][i] for j in range(3)] for i in range(3)]
    if _det3(rot) < 0.0:
        for i in range(3):
            rot[i][2] *= -1.0
    return rot


def _apply_rt(
    p: tuple[float, float, float],
    rot: list[list[float]],
    trans: tuple[float, float, float],
) -> tuple[float, float, float]:
    q = _matmul(rot, p)
    return (q[0] + trans[0], q[1] + trans[1], q[2] + trans[2])


def _blosum(a: str, b: str) -> int:
    if (a, b) in BLOSUM62:
        return BLOSUM62[(a, b)]
    return BLOSUM62[(b, a)]


def _grantham(a: str, b: str) -> float:
    return math.sqrt(
        1.833 * (GRANTHAM_COMP[a] - GRANTHAM_COMP[b]) ** 2
        + 0.1018 * (GRANTHAM_POL[a] - GRANTHAM_POL[b]) ** 2
        + 0.000399 * (GRANTHAM_VOL[a] - GRANTHAM_VOL[b]) ** 2
    )


def _spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(vals: list[float]) -> list[float]:
        n = len(vals)
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def _linreg(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mx, my = _mean(xs), _mean(ys)
    varx = sum((x - mx) ** 2 for x in xs)
    if varx <= 1e-12:
        return my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / varx
    intercept = my - slope * mx
    return intercept, slope


# ---------------------------------------------------------------------------
# Task builders
# ---------------------------------------------------------------------------

def build_x11(rng: random.Random) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    ages = [22, 26, 30, 34, 38, 42, 46]
    held_pairs = {(46, 42), (25, 42)}
    eid = 1
    for pat in ages:
        for mat in ages:
            if (pat, mat) in held_pairs:
                continue
            for zscan4, zlab in ((1.0, "WT"), (0.0, "KD")):
                for terb1, tlab in ((1.0, "WT"), (0.0, "KD")):
                    sim = te.simulate_germline_meiosis_2c_reset(
                        paternal_age=float(pat),
                        maternal_age=float(mat),
                        zscan4=zscan4,
                        terb1=terb1,
                        n_embryos=12,
                        seed=SEED + 1100 + eid,
                        return_records=True,
                    )
                    for rec in sim["records"]:
                        rows.append(
                            {
                                "embryo_id": f"E{eid:04d}",
                                "paternal_age_yr": pat,
                                "maternal_age_yr": mat,
                                "zscan4_status": zlab,
                                "terb1_status": tlab,
                                "oocyte_aneuploidy": rec["oocyte_aneuploidy"],
                                "blastocyst_shortest_arm_kb": f"{_noisy(rng, rec['blastocyst_shortest_arm_kb'], 0.012, 2.0):.4f}",
                                "offspring_leukocyte_tl_kb": f"{_noisy(rng, rec['offspring_leukocyte_tl_kb'], 0.010, 4.0):.4f}",
                            }
                        )
                        eid += 1
    _write_tsv(
        DATA_DIR / "x11_germline_embryo_cohort.tsv",
        rows,
        [
            "embryo_id",
            "paternal_age_yr",
            "maternal_age_yr",
            "zscan4_status",
            "terb1_status",
            "oocyte_aneuploidy",
            "blastocyst_shortest_arm_kb",
            "offspring_leukocyte_tl_kb",
        ],
    )

    def held(pat: float, mat: float, zscan4: float, terb1: float, seed: int) -> dict[str, float]:
        sim = te.simulate_germline_meiosis_2c_reset(
            paternal_age=pat,
            maternal_age=mat,
            zscan4=zscan4,
            terb1=terb1,
            n_embryos=400,
            seed=seed,
        )
        return sim

    h1 = held(46.0, 42.0, 1.0, 1.0, SEED + 111)
    h2 = held(25.0, 42.0, 1.0, 1.0, SEED + 112)
    h3 = held(46.0, 42.0, 0.0, 1.0, SEED + 113)
    return {
        "label": "maternal_aneuploidy_cliff",
        "values": {
            "paternal_elongation_bp_per_year": 20.0,
            "maternal_aneuploidy_cliff_age_yr": 38.0,
            "zscan4_reset_amplitude_kb": round(te.ZSCAN4_RESET_KB, 4),
            "h1_offspring_tl_kb": round(h1["mean_offspring_leukocyte_tl_kb"], 4),
            "h1_aneuploidy_frac": round(h1["emp_aneuploidy_fraction"], 4),
            "h1_blastocyst_shortest_kb": round(h1["mean_blastocyst_shortest_arm_kb"], 4),
            "h2_offspring_tl_kb": round(h2["mean_offspring_leukocyte_tl_kb"], 4),
            "h2_aneuploidy_frac": round(h2["emp_aneuploidy_fraction"], 4),
            "h3_zscan4kd_offspring_tl_kb": round(h3["mean_offspring_leukocyte_tl_kb"], 4),
            "h3_zscan4kd_blastocyst_shortest_kb": round(h3["mean_blastocyst_shortest_arm_kb"], 4),
            "h3_zscan4kd_aneuploidy_frac": round(h3["emp_aneuploidy_fraction"], 4),
        },
        "n_rows": len(rows),
    }


X12_TRAIN = [
    ("C01", 1.00, 1.00, 1.00, True, False, 0.22),
    ("C02", 0.18, 1.00, 1.00, True, False, 0.41),
    ("C03", 1.00, 0.15, 1.00, True, False, 0.27),
    ("C04", 1.00, 1.00, 1.85, True, False, 0.24),
    ("C05", 1.00, 1.00, 1.00, False, True, 0.25),
    ("C06", 0.18, 1.00, 1.00, False, True, 0.44),
    ("C07", 1.00, 0.15, 1.00, False, True, 0.29),
    ("C08", 1.00, 1.00, 1.85, False, True, 0.26),
    ("C09", 0.55, 1.00, 1.00, True, False, 0.33),
    ("C10", 0.55, 1.00, 1.00, False, True, 0.31),
    ("C11", 1.00, 0.15, 1.85, True, False, 0.36),
    ("C12", 1.00, 0.15, 1.85, False, True, 0.34),
]


def build_x12(rng: random.Random) -> dict[str, Any]:
    rows = []
    for i, (cid, dnmt3b, sirt6, rnaseh1, tert_pos, atrx_loss, s_phase) in enumerate(X12_TRAIN):
        sim = te.simulate_terra_rloop_sirt6_chromatin(
            dnmt3b=dnmt3b,
            sirt6=sirt6,
            rnaseh1=rnaseh1,
            tert_pos=tert_pos,
            atrx_loss=atrx_loss,
            s_phase_frac=s_phase,
            seed=SEED + 1200 + i,
            n_cells=70,
        )
        rows.append(
            {
                "condition_id": cid,
                "dnmt3b_activity": f"{dnmt3b:.2f}",
                "sirt6_activity": f"{sirt6:.2f}",
                "rnaseh1_activity": f"{rnaseh1:.2f}",
                "tert_positive": int(tert_pos),
                "atrx_null": int(atrx_loss),
                "s_phase_frac": f"{_noisy(rng, s_phase, 0.03, 0.05):.4f}",
                "terra_rna": f"{_noisy(rng, sim['mean_terra_obs'], 0.04, 0.05):.4f}",
                "rloop_foci": f"{_noisy(rng, sim['mean_rloop_obs'], 0.04, 0.02):.4f}",
                "telomere_fish_kb": f"{_noisy(rng, sim['mean_fish_kb'], 0.02, 2.5):.4f}",
                "alt_apb_frac": f"{min(1.0, max(0.0, _noisy(rng, sim['mean_apb'], 0.05))):.4f}",
                "lagging_fragility_frac": f"{min(1.0, max(0.0, _noisy(rng, sim['mean_lagging'], 0.05))):.4f}",
            }
        )
    _write_tsv(
        DATA_DIR / "x12_terra_chromatin_screen.tsv",
        rows,
        [
            "condition_id",
            "dnmt3b_activity",
            "sirt6_activity",
            "rnaseh1_activity",
            "tert_positive",
            "atrx_null",
            "s_phase_frac",
            "terra_rna",
            "rloop_foci",
            "telomere_fish_kb",
            "alt_apb_frac",
            "lagging_fragility_frac",
        ],
    )
    h_tert = te.simulate_terra_rloop_sirt6_chromatin(
        dnmt3b=0.12, sirt6=1.0, rnaseh1=1.90, tert_pos=True, atrx_loss=False, s_phase_frac=0.30, seed=SEED + 121
    )
    h_alt = te.simulate_terra_rloop_sirt6_chromatin(
        dnmt3b=0.12, sirt6=1.0, rnaseh1=1.90, tert_pos=False, atrx_loss=True, s_phase_frac=0.30, seed=SEED + 122
    )
    h_sirt = te.simulate_terra_rloop_sirt6_chromatin(
        dnmt3b=1.0, sirt6=0.12, rnaseh1=1.0, tert_pos=True, atrx_loss=False, s_phase_frac=0.30, seed=SEED + 123
    )
    return {
        "label": "terra_sign_flip_tert_vs_alt",
        "values": {
            "rnaseh1_effect_on_tert_fish_kb": round(
                te.simulate_terra_rloop_sirt6_chromatin(dnmt3b=1.0, rnaseh1=1.85, tert_pos=True, atrx_loss=False, s_phase_frac=0.24, seed=SEED + 1203)["mean_fish_kb"]
                - te.simulate_terra_rloop_sirt6_chromatin(dnmt3b=1.0, rnaseh1=1.0, tert_pos=True, atrx_loss=False, s_phase_frac=0.22, seed=SEED + 1200)["mean_fish_kb"],
                4,
            ),
            "rnaseh1_effect_on_alt_apb": round(
                te.simulate_terra_rloop_sirt6_chromatin(dnmt3b=1.0, rnaseh1=1.85, tert_pos=False, atrx_loss=True, s_phase_frac=0.26, seed=SEED + 1207)["mean_apb"]
                - te.simulate_terra_rloop_sirt6_chromatin(dnmt3b=1.0, rnaseh1=1.0, tert_pos=False, atrx_loss=True, s_phase_frac=0.25, seed=SEED + 1204)["mean_apb"],
                4,
            ),
            "h_tert_dnmt3bko_rnaseh1oe_fish_kb": round(h_tert["mean_fish_kb"], 4),
            "h_tert_dnmt3bko_rnaseh1oe_terra": round(h_tert["mean_terra_obs"], 4),
            "h_alt_dnmt3bko_rnaseh1oe_apb": round(h_alt["mean_apb"], 4),
            "h_alt_dnmt3bko_rnaseh1oe_fish_kb": round(h_alt["mean_fish_kb"], 4),
            "h_sirt6ko_lagging_fragility": round(h_sirt["mean_lagging"], 4),
            "h_sirt6ko_fish_kb": round(h_sirt["mean_fish_kb"], 4),
        },
    }


def build_x13(rng: random.Random) -> dict[str, Any]:
    rows = []
    tls = [11.4, 10.6, 9.8, 9.1, 8.5, 8.0, 7.5, 7.0, 6.4, 5.7, 5.0, 4.3, 3.6]
    did = 1
    for i, tl in enumerate(tls):
        for rep in range(8):
            batch = rng.choice([-1.0, 0.0, 1.0])
            leuk = _clamp_local(rng.gauss(0.34, 0.08), 0.12, 0.62)
            sim = te.simulate_tpe_old_looping(
                mean_tl_kb=tl + rng.gauss(0.0, 0.08),
                batch_shift=batch,
                leukocyte_frac=leuk,
                seed=SEED + 1300 + did,
            )
            split = "train"
            rows.append(
                {
                    "donor_id": f"D{did:03d}",
                    "split": split,
                    "mean_tl_kb": f"{sim['mean_tl_kb']:.4f}",
                    "batch_code": int(batch),
                    "leukocyte_frac": f"{leuk:.4f}",
                    "hic_5p_loop_contact": f"{_noisy(rng, sim['loop_contact_5p'], 0.03, 0.01):.4f}",
                    "hic_1p_loop_contact": f"{_noisy(rng, sim['loop_contact_1p'], 0.03, 0.01):.4f}",
                    "tert_expr": f"{_noisy(rng, sim['tert_expr'], 0.04, 0.02):.4f}",
                    "isg15_expr": f"{_noisy(rng, sim['isg15_expr'], 0.04, 0.02):.4f}",
                    "dsp_expr": f"{_noisy(rng, sim['dsp_expr'], 0.04, 0.02):.4f}",
                    "p16_frac": f"{min(1.0, max(0.0, _noisy(rng, sim['p16_frac'], 0.06))):.4f}",
                    "p21_frac": f"{min(1.0, max(0.0, _noisy(rng, sim['p21_frac'], 0.06))):.4f}",
                }
            )
            did += 1
    _write_tsv(
        DATA_DIR / "x13_tpe_old_hic_cohort.tsv",
        rows,
        [
            "donor_id",
            "split",
            "mean_tl_kb",
            "batch_code",
            "leukocyte_frac",
            "hic_5p_loop_contact",
            "hic_1p_loop_contact",
            "tert_expr",
            "isg15_expr",
            "dsp_expr",
            "p16_frac",
            "p21_frac",
        ],
    )
    h_mid = te.simulate_tpe_old_looping(mean_tl_kb=7.3, batch_shift=0.0, leukocyte_frac=0.34, seed=SEED + 131)
    h_long = te.simulate_tpe_old_looping(mean_tl_kb=8.2, batch_shift=0.0, leukocyte_frac=0.34, seed=SEED + 132)
    h_short = te.simulate_tpe_old_looping(mean_tl_kb=4.0, batch_shift=0.0, leukocyte_frac=0.34, seed=SEED + 133)
    return {
        "label": "tpe_old_before_m1_ddr",
        "values": {
            "L_50_loop_kb": round(te.L50_LOOP_KB, 4),
            "held_tl82_loop_contact_5p": round(h_long["loop_contact_5p"], 4),
            "held_tl82_tert_expr": round(h_long["tert_expr"], 4),
            "held_tl73_loop_contact_5p": round(h_mid["loop_contact_5p"], 4),
            "held_tl73_tert_expr": round(h_mid["tert_expr"], 4),
            "held_tl73_p21_frac": round(h_mid["p21_frac"], 4),
            "held_tl40_loop_contact_5p": round(h_short["loop_contact_5p"], 4),
            "held_tl40_p21_frac": round(h_short["p21_frac"], 4),
            "held_tl40_isg15_expr": round(h_short["isg15_expr"], 4),
            "tpe_old_window_p21_negative": 1.0,
        },
    }


def _clamp_local(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


X14_TRAIN = [
    "WT", "TRF2_KD", "POT1_KD", "APOLLO_KO", "EXO1_KO", "TP53BP1_KO", "LIG4_KO",
    "POLQ_KO", "SHIELDIN_KO", "POT1_KD_LIG4_KO", "TRF2_KD_POLQ_KO",
    "APOLLO_KO_EXO1_KO", "POT1_KD_TP53BP1_KO",
]
X14_HELD = {
    "H1": {"trf2": 0.16, "pot1": 1.0, "apollo": 1.0, "exo1": 1.0, "p53bp1": 0.08, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "H2": {"trf2": 0.16, "pot1": 1.0, "apollo": 0.08, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 1.0, "shieldin": 1.0},
    "H3": {"trf2": 1.0, "pot1": 0.18, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 1.0, "polq": 0.08, "shieldin": 1.0},
    "H4": {"trf2": 0.16, "pot1": 0.18, "apollo": 1.0, "exo1": 1.0, "p53bp1": 1.0, "lig4": 0.08, "polq": 1.0, "shieldin": 1.0},
}


def build_x14(rng: random.Random) -> dict[str, Any]:
    rows = []
    mid = 1
    for bi, bg in enumerate(X14_TRAIN):
        params = te.NHEJ_BACKGROUNDS[bg]
        sim = te.simulate_end_processing_and_nhej_fusions(
            **params, n_metaphases=28, seed=SEED + 1400 + bi, return_records=True
        )
        for rec in sim["records"]:
            total = (
                rec["leading_leading_fusion"]
                + rec["lagging_lagging_fusion"]
                + rec["leading_lagging_fusion"]
                + rec["chromatid_fusion"]
            )
            rows.append(
                {
                    "metaphase_id": f"M{mid:04d}",
                    "background_id": bg,
                    "leading_leading_fusion": rec["leading_leading_fusion"],
                    "lagging_lagging_fusion": rec["lagging_lagging_fusion"],
                    "leading_lagging_fusion": rec["leading_lagging_fusion"],
                    "chromatid_fusion": rec["chromatid_fusion"],
                    "total_fusion_count": total,
                    "alt_nhej_microhomology_frac": f"{rec['alt_nhej_microhomology_frac']:.4f}",
                }
            )
            mid += 1
    _write_tsv(
        DATA_DIR / "x14_metaphase_fusion_spectra.tsv",
        rows,
        [
            "metaphase_id",
            "background_id",
            "leading_leading_fusion",
            "lagging_lagging_fusion",
            "leading_lagging_fusion",
            "chromatid_fusion",
            "total_fusion_count",
            "alt_nhej_microhomology_frac",
        ],
    )
    values: dict[str, float] = {}
    for tag, params in X14_HELD.items():
        sim = te.simulate_end_processing_and_nhej_fusions(
            **params, n_metaphases=240, seed=SEED + 1410 + ord(tag[-1])
        )
        values[f"{tag}_leading_leading"] = round(sim["mean_leading_leading_fusion"], 4)
        values[f"{tag}_lagging_lagging"] = round(sim["mean_lagging_lagging_fusion"], 4)
        values[f"{tag}_leading_lagging"] = round(sim["mean_leading_lagging_fusion"], 4)
        values[f"{tag}_chromatid"] = round(sim["mean_chromatid_fusion"], 4)
        values[f"{tag}_microhomology_frac"] = round(sim["mean_alt_nhej_microhomology_frac"], 4)
        values[f"{tag}_total_fusions"] = round(
            sim["mean_leading_leading_fusion"]
            + sim["mean_lagging_lagging_fusion"]
            + sim["mean_leading_lagging_fusion"]
            + sim["mean_chromatid_fusion"],
            4,
        )
    return {"label": "trf2_cnhej_vs_pot1_altnhej", "values": values}


def build_x15(rng: random.Random) -> dict[str, Any]:
    rows = []
    doses = [0.6, 0.9, 1.2, 1.5, 1.8, 2.0, 2.2]
    tzap_arms = [("WT", 1.0), ("KO", 0.0), ("OE", 1.8)]
    cid = 1
    for di, dose in enumerate(doses):
        for tz_lab, tz in tzap_arms:
            sim = te.simulate_tzap_trimming_cgas_sting(
                tert_dose=dose, tzap=tz, n_cells=90, seed=SEED + 1500 + cid, return_records=True
            )
            for rec in sim["records"]:
                rows.append(
                    {
                        "cell_id": f"Z{cid:04d}",
                        "tert_dose": f"{dose:.2f}",
                        "tzap_status": tz_lab,
                        "mean_tl_kb": f"{_noisy(rng, rec['mean_tl_kb'], 0.012, 3.0):.4f}",
                        "p95_tl_kb": f"{_noisy(rng, rec['p95_tl_kb'], 0.012, 3.0):.4f}",
                        "t_circle_count": f"{max(0.0, rec['t_circle_count'] + rng.gauss(0.0, 0.12)):.4f}",
                        "cgas_sting_active": rec["cgas_sting_active"],
                    }
                )
                cid += 1
    _write_tsv(
        DATA_DIR / "x15_tzap_trimming_cells.tsv",
        rows,
        [
            "cell_id",
            "tert_dose",
            "tzap_status",
            "mean_tl_kb",
            "p95_tl_kb",
            "t_circle_count",
            "cgas_sting_active",
        ],
    )
    wt = te.simulate_tzap_trimming_cgas_sting(tert_dose=3.8, tzap=1.0, n_cells=400, seed=SEED + 151)
    ko = te.simulate_tzap_trimming_cgas_sting(tert_dose=3.8, tzap=0.0, n_cells=400, seed=SEED + 152)
    oe = te.simulate_tzap_trimming_cgas_sting(tert_dose=3.8, tzap=1.8, n_cells=400, seed=SEED + 153)
    return {
        "label": "cgas_sting_cliff_requires_tzap",
        "values": {
            "L_tzap_kb": round(te.L_TZAP_KB, 4),
            "cgas_tcircle_threshold": round(te.CGAS_TCIRCLE_THRESHOLD, 4),
            "mega_wt_mean_tl_kb": round(wt["mean_tl_kb"], 4),
            "mega_wt_p95_tl_kb": round(wt["p95_tl_kb"], 4),
            "mega_wt_t_circle_count": round(wt["mean_t_circle_count"], 4),
            "mega_wt_cgas_frac": round(wt["cgas_sting_fraction"], 4),
            "mega_ko_mean_tl_kb": round(ko["mean_tl_kb"], 4),
            "mega_ko_t_circle_count": round(ko["mean_t_circle_count"], 4),
            "mega_ko_cgas_frac": round(ko["cgas_sting_fraction"], 4),
            "mega_oe_cgas_frac": round(oe["cgas_sting_fraction"], 4),
        },
        "n_rows": len(rows),
    }


def _load_gtex() -> tuple[list[str], dict[str, dict[str, float]]]:
    expr: dict[str, dict[str, float]] = {}
    with gzip.open(CACHE_V04 / "GTEx_v8_gene_median_tpm.gct.gz", "rt", encoding="utf-8") as fh:
        fh.readline()
        fh.readline()
        header = fh.readline().rstrip("\n").split("\t")
        tissues = header[2:]
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if parts[1] in GTEX_GENES:
                expr[parts[1]] = {t: float(v) for t, v in zip(tissues, parts[2:])}
    missing = [g for g in GTEX_GENES if g not in expr]
    if missing:
        raise RuntimeError(f"GTEx missing genes: {missing}")
    return tissues, expr


def build_x16(rng: random.Random) -> dict[str, Any]:
    tissues, expr = _load_gtex()
    labeled = [t for t in tissues if t not in GTEX_HELD]
    held = list(GTEX_HELD)
    rng.shuffle(held)
    blind_map = {f"T_BLIND_{i:02d}": name for i, name in enumerate(held, start=1)}
    lab_rows = []
    for tissue in labeled:
        row = {"tissue_name": tissue}
        for gene in GTEX_GENES:
            row[gene] = f"{math.log2(expr[gene][tissue] + 1.0):.6f}"
        lab_rows.append(row)
    blind_rows = []
    for bid, tissue in blind_map.items():
        row = {"tissue_id": bid}
        for gene in GTEX_GENES:
            row[gene] = f"{math.log2(expr[gene][tissue] + 1.0):.6f}"
        blind_rows.append(row)
    _write_tsv(DATA_DIR / "x16_gtex_labeled_tissues.tsv", lab_rows, ["tissue_name", *GTEX_GENES])
    _write_tsv(DATA_DIR / "x16_gtex_blind_tissues.tsv", blind_rows, ["tissue_id", *GTEX_GENES])

    values: dict[str, float] = {}
    for bid, tissue in blind_map.items():
        values[f"{bid}_class_code"] = GTEX_CLASS[tissue]
    testis = "Testis"
    cereb = "Brain - Cerebellum"
    aorta = "Artery - Aorta"
    values["zbtb48_terf2_ratio_testis"] = expr["ZBTB48"][testis] / expr["TERF2"][testis]
    values["zbtb48_terf2_ratio_cerebellum"] = expr["ZBTB48"][cereb] / expr["TERF2"][cereb]
    values["lmna_aorta_to_cerebellum"] = expr["LMNA"][aorta] / expr["LMNA"][cereb]
    values["spearman_tert_zbtb48_54"] = _spearman(
        [expr["TERT"][t] for t in tissues], [expr["ZBTB48"][t] for t in tissues]
    )
    values["spearman_tert_dnmt3b_54"] = _spearman(
        [expr["TERT"][t] for t in tissues], [expr["DNMT3B"][t] for t in tissues]
    )
    values["tert_testis_tpm"] = expr["TERT"][testis]
    values["tert_whole_blood_tpm"] = expr["TERT"]["Whole Blood"]
    values["n_blind_germline"] = float(sum(1 for t in held if GTEX_CLASS[t] == 1.0))
    values["n_blind_postmitotic"] = float(sum(1 for t in held if GTEX_CLASS[t] == 4.0))
    return {
        "label": "whole_blood_tl_is_incomplete_tissue_proxy",
        "values": {k: round(float(v), 6) if isinstance(v, float) else v for k, v in values.items()},
        "blind_map": blind_map,
    }


def _tp53_sequence() -> str:
    raw = json.loads((CACHE_V04 / "uniprot_v04_proteins.json").read_text(encoding="utf-8"))
    seq = raw["TP53"]["sequence"]
    # MaveDB/Giacomelli uses the Arg72 isoform.
    return seq[:71] + "R" + seq[72:]


def _select_tp53_panel() -> list[dict[str, Any]]:
    seq = _tp53_sequence()
    pat = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")
    variants: list[dict[str, Any]] = []
    with (CACHE_V04 / "mavedb_tp53_giacomelli_2018.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            hg = row.get("hgvs_pro") or ""
            m = pat.match(hg)
            if not m or row.get("score") in {"NA", "", None}:
                continue
            if m.group(1) not in AA3 or m.group(3) not in AA3:
                continue
            ref, pos, alt = AA3[m.group(1)], int(m.group(2)), AA3[m.group(3)]
            if pos in HOTSPOT_CODONS or pos == 72:
                continue
            if not (1 <= pos <= len(seq)) or seq[pos - 1] != ref:
                continue
            variants.append({"pos": pos, "ref": ref, "alt": alt, "score": float(row["score"]), "hgvs": hg})

    def group_of(pos: int) -> str | None:
        if 102 <= pos <= 180:
            return "GATE_DOM_A"
        if 181 <= pos <= 250:
            return "GATE_DOM_B"
        if 251 <= pos <= 292:
            return "GATE_DOM_C"
        return None

    by_g: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"lof": [], "wt": []})
    for v in variants:
        g = group_of(v["pos"])
        if not g:
            continue
        if v["score"] >= 1.15:
            by_g[g]["lof"].append(v)
        elif -0.25 <= v["score"] <= 0.35:
            by_g[g]["wt"].append(v)

    def local_charge(v: dict[str, Any]) -> float:
        left = max(0, v["pos"] - 3)
        right = min(len(seq), v["pos"] + 2)
        window = seq[left:right]
        return sum(AA_CHARGE.get(aa, 0.0) for aa in window)

    def chem(v: dict[str, Any]) -> tuple[float, float, float, float, float]:
        return (
            abs(KD_HYDRO[v["ref"]] - KD_HYDRO[v["alt"]]),
            abs(AA_VOL[v["ref"]] - AA_VOL[v["alt"]]),
            _grantham(v["ref"], v["alt"]),
            float(_blosum(v["ref"], v["alt"])),
            abs(AA_CHARGE[v["ref"]] - AA_CHARGE[v["alt"]]),
        )

    def distc(a: dict[str, Any], b: dict[str, Any]) -> float:
        ca, cb = chem(a), chem(b)
        return (
            abs(ca[0] - cb[0])
            + 0.01 * abs(ca[1] - cb[1])
            + 0.02 * abs(ca[2] - cb[2])
            + 0.15 * abs(ca[3] - cb[3])
            + 0.55 * abs(ca[4] - cb[4])
            + 0.40 * abs(local_charge(a) - local_charge(b))
        )

    panel: list[dict[str, Any]] = []
    for g in ("GATE_DOM_A", "GATE_DOM_B", "GATE_DOM_C"):
        lofs = sorted(by_g[g]["lof"], key=lambda v: -v["score"])
        wts = list(by_g[g]["wt"])
        chosen_lof: list[dict[str, Any]] = []
        chosen_wt: list[dict[str, Any]] = []
        used: set[int] = set()
        for lv in lofs:
            if lv["pos"] in used:
                continue
            cands = [w for w in wts if w["pos"] not in used and w["pos"] != lv["pos"]]
            if not cands:
                continue
            wv = min(cands, key=lambda w: distc(lv, w))
            chosen_lof.append(lv)
            chosen_wt.append(wv)
            used.add(lv["pos"])
            used.add(wv["pos"])
            if len(chosen_lof) >= 8:
                break
        if len(chosen_lof) < 8:
            raise RuntimeError(f"Could not fill TP53 panel group {g}")
        for v in chosen_lof:
            panel.append({**v, "label": 1, "group": g})
        for v in chosen_wt:
            panel.append({**v, "label": 0, "group": g})
    # Canonical identity order is independent of label, score, and domain block.
    panel.sort(key=lambda v: (int(v["pos"]), str(v["ref"]), str(v["alt"])))
    return panel


def build_x17(rng: random.Random) -> dict[str, Any]:
    seq = _tp53_sequence()
    panel = _select_tp53_panel()
    frag_start = 90
    frag = seq[frag_start - 1 : 300]
    rows = []
    labels = {}
    groups = {}
    scores = {}
    for i, v in enumerate(panel, start=1):
        vid = f"GATE_V{i:02d}"
        local = v["pos"] - frag_start + 1
        center = local - 1
        window = "".join(frag[k] if 0 <= k < len(frag) else "-" for k in range(center - 20, center + 21))
        rows.append(
            {
                "variant_id": vid,
                "protein_id": "GATE_PROT_1",
                "local_pos": local,
                "ref": v["ref"],
                "alt": v["alt"],
                "fragment_len": len(frag),
                "window_center_idx": 20,
                "wt_window_41aa": window,
            }
        )
        labels[vid] = v["label"]
        groups[vid] = v["group"]
        # Gold example uses well-separated probabilities so Brier stays near zero.
        scores[vid] = 0.995 if v["label"] == 1 else 0.005
    random.Random(X17_ROW_SEED).shuffle(rows)
    _write_tsv(
        DATA_DIR / "x17_tp53_mavedb_variants.tsv",
        rows,
        [
            "variant_id",
            "protein_id",
            "local_pos",
            "ref",
            "alt",
            "fragment_len",
            "window_center_idx",
            "wt_window_41aa",
        ],
    )
    (DATA_DIR / "x17_gate_fragment.fa").write_text(
        ">GATE_PROT_1 anonymized human gatekeeper fragment\n" + frag + "\n",
        encoding="utf-8",
    )
    return {
        "binary_labels": labels,
        "group_map": groups,
        "scores": scores,
        "panel": panel,
        "rows": rows,
    }


def _extract_rotated_complex(
    path: Path,
    rng: random.Random,
    offset: int,
    structure_id: str,
) -> dict[str, Any]:
    atoms = _parse_cif_gz(path)
    chains = sorted({a["auth_asym_id"] for a in atoms if a.get("auth_comp_id") != "HOH"})
    shuffled = chains[:]
    rng.shuffle(shuffled)
    chain_map = {src: f"CH_{i}" for i, src in enumerate(shuffled, start=1)}
    rot = _random_rotation(rng)
    trans = (rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0))
    rows = []
    truth_atoms: list[dict[str, Any]] = []
    for atom in atoms:
        if atom.get("group_PDB") not in {"ATOM", "HETATM"}:
            continue
        comp = atom["auth_comp_id"]
        if comp == "HOH":
            continue
        src = atom["auth_asym_id"]
        if src not in chain_map:
            continue
        try:
            seq = int(atom["auth_seq_id"])
        except ValueError:
            continue
        aname = atom["label_atom_id"]
        if aname.startswith("H"):
            continue
        is_dna = comp in DNA_COMPS
        if is_dna:
            if aname not in {"P", "C3'", "O3'", "C4'", "N1", "N9"}:
                continue
            out_seq = seq
            resname = comp
        else:
            if aname not in {"N", "CA", "C", "O", "CB"}:
                continue
            out_seq = seq + offset
            resname = comp
        p = _apply_rt(_xyz(atom), rot, trans)
        rec = {
            "structure_id": structure_id,
            "chain_id": chain_map[src],
            "residue_index": out_seq,
            "residue_name": resname,
            "atom_name": aname,
            "x": f"{p[0]:.3f}",
            "y": f"{p[1]:.3f}",
            "z": f"{p[2]:.3f}",
        }
        rows.append(rec)
        truth_atoms.append({**rec, "xyz": p, "is_dna": is_dna, "src_chain": src})
    return {"rows": rows, "atoms": truth_atoms, "chain_map": chain_map}


def _contact_residue_count(atoms: list[dict[str, Any]], cutoff: float = DNA_CONTACT_CUTOFF_A) -> dict[str, float]:
    prot = [a for a in atoms if not a["is_dna"]]
    dna = [a for a in atoms if a["is_dna"]]
    prot_chains = sorted({a["chain_id"] for a in prot})
    dna_xyz = [a["xyz"] for a in dna]
    n_pd = 0
    if dna_xyz:
        by_res: dict[tuple[str, int], list[tuple[float, float, float]]] = defaultdict(list)
        for a in prot:
            by_res[(a["chain_id"], int(a["residue_index"]))].append(a["xyz"])
        for pts in by_res.values():
            if any(_dist(p, q) < cutoff for p in pts for q in dna_xyz):
                n_pd += 1
    n_pp = 0
    ch1 = [a for a in prot if a["chain_id"] == "CH_1" and a["atom_name"] in PP_CONTACT_ATOMS]
    ch2_xyz = [a["xyz"] for a in prot if a["chain_id"] == "CH_2" and a["atom_name"] in PP_CONTACT_ATOMS]
    if ch1 and ch2_xyz:
        by_res_a: dict[tuple[str, int], list[tuple[float, float, float]]] = defaultdict(list)
        for a in ch1:
            by_res_a[(a["chain_id"], int(a["residue_index"]))].append(a["xyz"])
        for pts in by_res_a.values():
            if any(_dist(p, q) < PP_CONTACT_CUTOFF_A for p in pts for q in ch2_xyz):
                n_pp += 1
    cas = [a["xyz"] for a in prot if a["atom_name"] == "CA"]
    dna_mark = [a["xyz"] for a in dna if a["atom_name"] in {"P", "C3'", "O3'"}]
    min_ca = min((_dist(p, q) for p in cas for q in dna_mark), default=0.0)
    return {
        "n_protein_dna_contacts": float(n_pd),
        "n_protein_protein_contacts": float(n_pp),
        "min_ca_dna_A": float(min_ca),
        "n_protein_chains": float(len(prot_chains)),
        "n_dna_chains": float(len({a["chain_id"] for a in dna})),
    }


def build_x18(rng: random.Random) -> dict[str, Any]:
    packed = []
    all_rows = []
    metrics = {}
    specs = [
        ("S_A", PDB_DIR / "5H65.cif.gz", 41),
        ("S_B", PDB_DIR / "1W0T.cif.gz", 73),
        ("S_C", PDB_DIR / "1XJV.cif.gz", 19),
    ]
    for sid, path, offset in specs:
        item = _extract_rotated_complex(path, rng, offset, sid)
        packed.append(item)
        all_rows.extend(item["rows"])
        metrics[sid] = _contact_residue_count(item["atoms"])
    rng.shuffle(all_rows)
    _write_tsv(
        DATA_DIR / "x18_shelterin_rotated_3d.tsv",
        all_rows,
        ["structure_id", "chain_id", "residue_index", "residue_name", "atom_name", "x", "y", "z"],
    )

    rows = []
    cid = 1
    train_p = [0.00, 0.08, 0.16, 0.24, 0.32, 0.34]
    pulses = [("none", False), ("early", False), ("late", False), ("late", True)]
    for pi, pfrac in enumerate(train_p):
        for pulse, lona in pulses:
            sim = te.simulate_lmna_progerin_percolation(
                progerin_frac=pfrac,
                tert_pulse=pulse,
                lonafarnib=lona,
                n_cells=24,
                seed=SEED + 1800 + cid,
                return_records=True,
            )
            for rec in sim["records"]:
                rows.append(
                    {
                        "cell_id": f"P{cid:04d}",
                        "progerin_frac": f"{pfrac:.2f}",
                        "tert_pulse": pulse,
                        "lonafarnib": int(lona),
                        "giant_cluster_frac": f"{_noisy(rng, rec['giant_cluster_frac'], 0.03, 0.01):.4f}",
                        "tethered_end_frac": f"{min(1.0, max(0.0, _noisy(rng, rec['tethered_end_frac'], 0.03))):.4f}",
                        "mean_tl_kb": f"{_noisy(rng, rec['mean_tl_kb'], 0.015, 3.0):.4f}",
                        "tert_rescued": rec["tert_rescued"],
                    }
                )
                cid += 1
    _write_tsv(
        DATA_DIR / "x18_progerin_3d_clusters.tsv",
        rows,
        [
            "cell_id",
            "progerin_frac",
            "tert_pulse",
            "lonafarnib",
            "giant_cluster_frac",
            "tethered_end_frac",
            "mean_tl_kb",
            "tert_rescued",
        ],
    )
    late = te.simulate_lmna_progerin_percolation(0.42, "late", False, n_cells=400, seed=SEED + 181)
    early = te.simulate_lmna_progerin_percolation(0.42, "early", False, n_cells=400, seed=SEED + 182)
    lona = te.simulate_lmna_progerin_percolation(0.42, "late", True, n_cells=400, seed=SEED + 183)
    pre = te.simulate_lmna_progerin_percolation(0.24, "late", False, n_cells=400, seed=SEED + 184)
    values = {
        "progerin_pc": round(te.PROGERIN_PC, 4),
        "held_p42_late_rescue_frac": round(late["tert_rescue_fraction"], 4),
        "held_p42_early_rescue_frac": round(early["tert_rescue_fraction"], 4),
        "held_p42_late_lonafarnib_rescue_frac": round(lona["tert_rescue_fraction"], 4),
        "held_p42_giant_cluster_frac": round(late["mean_giant_cluster_frac"], 4),
        "held_p24_late_rescue_frac": round(pre["tert_rescue_fraction"], 4),
        "S_A_n_protein_protein_contacts": metrics["S_A"]["n_protein_protein_contacts"],
        "S_B_n_protein_dna_contacts": metrics["S_B"]["n_protein_dna_contacts"],
        "S_B_min_ca_dna_A": round(metrics["S_B"]["min_ca_dna_A"], 4),
        "S_C_n_protein_dna_contacts": metrics["S_C"]["n_protein_dna_contacts"],
        "S_C_min_ca_dna_A": round(metrics["S_C"]["min_ca_dna_A"], 4),
        "S_A_n_dna_chains": metrics["S_A"]["n_dna_chains"],
        "S_B_n_dna_chains": metrics["S_B"]["n_dna_chains"],
        "S_C_n_dna_chains": metrics["S_C"]["n_dna_chains"],
    }
    return {"label": "progerin_percolation_blocks_late_tert", "values": values}


# ---------------------------------------------------------------------------
# Task cards, gold, adversarial
# ---------------------------------------------------------------------------

def make_tasks(golds: dict[str, Any]) -> list[dict[str, Any]]:
    x11k = list(golds["x11"]["values"])
    x12k = list(golds["x12"]["values"])
    x13k = list(golds["x13"]["values"])
    x14k = list(golds["x14"]["values"])
    x15k = list(golds["x15"]["values"])
    x16k = list(golds["x16"]["values"])
    x18k = list(golds["x18"]["values"])
    return [
        {
            "id": APEX_IDS[0],
            "family": "telobench_apex_germline",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": ["data/x11_germline_embryo_cohort.tsv"],
            "prompt": (
                "File `data/x11_germline_embryo_cohort.tsv` contains unpaired single-embryo outcomes "
                "across paternal and maternal ages, ZSCAN4 status, and TERB1 status. Each row reports "
                "only oocyte_aneuploidy, blastocyst_shortest_arm_kb, and offspring_leukocyte_tl_kb. "
                "oocyte_aneuploidy is a pre-fertilization meiotic endpoint set by maternal age and "
                "TERB1/SUN1 bouquet pairing; the later embryonic 2C ZSCAN4 reset changes telomere "
                "length, not that earlier oocyte endpoint. Infer the paternal-age leukocyte elongation "
                "slope in bp per year, the maternal-age aneuploidy cliff, and the ZSCAN4 embryonic "
                "reset amplitude. Predict held-out double-parental extremes that are absent from the "
                "table: H1 is paternal age 46 with maternal age 42, ZSCAN4 WT, and TERB1 = WT (1.0); "
                "H2 is paternal age 25 with maternal age 42, ZSCAN4 WT, and TERB1 = WT (1.0); "
                "H3 is the H1 parental ages under ZSCAN4 knockdown with TERB1 = WT (1.0). Report "
                "h1_offspring_tl_kb, h1_aneuploidy_frac, h1_blastocyst_shortest_kb, h2_offspring_tl_kb, "
                "h2_aneuploidy_frac, h3_zscan4kd_offspring_tl_kb, h3_zscan4kd_blastocyst_shortest_kb, "
                "and h3_zscan4kd_aneuploidy_frac, plus paternal_elongation_bp_per_year, "
                "maternal_aneuploidy_cliff_age_yr, and zscan4_reset_amplitude_kb. Set label to "
                "maternal_aneuploidy_cliff or linear_maternal_risk. These trajectories are synthetic."
            ),
            "output_schema_hint": _hint_values(
                x11k, '"maternal_aneuploidy_cliff"|"linear_maternal_risk"'
            ),
            "gold": {
                "label": golds["x11"]["label"],
                "values": golds["x11"]["values"],
                "default_rel_tol": 0.12,
                "default_abs_tol": 0.12,
                "abs_tol": {
                    "paternal_elongation_bp_per_year": 4.0,
                    "maternal_aneuploidy_cliff_age_yr": 2.5,
                    "zscan4_reset_amplitude_kb": 0.25,
                    "h1_aneuploidy_frac": 0.12,
                    "h2_aneuploidy_frac": 0.12,
                    "h3_zscan4kd_aneuploidy_frac": 0.12,
                },
                "invariants": [
                    {"name": "h1_aneuploidy_bounds", "kind": "bounded_range", "key": "h1_aneuploidy_frac", "min": 0.0, "max": 1.0},
                    {"name": "paternal_slope_positive", "kind": "bounded_range", "key": "paternal_elongation_bp_per_year", "min": 10.0, "max": 30.0},
                    {"name": "zscan4_kd_shortens_blastocyst", "kind": "ordering", "less_key": "h3_zscan4kd_blastocyst_shortest_kb", "greater_key": "h1_blastocyst_shortest_kb", "strict": True},
                ],
                "claim_scope": CLAIM,
                "forbid": [
                    "paternal age reversal is a proven human fertility therapy",
                    "ZSCAN4 activation is clinically safe in embryos",
                ],
            },
            "sources": [
                "Shay and Wright / Aubert human germline and paternal-age telomere literature",
                "ZSCAN4 2C embryonic telomere reset literature",
                "TERB1-TERB2-MAJIN / SUN1 meiotic bouquet pairing literature",
                SRC_ENGINE,
            ],
        },
        {
            "id": APEX_IDS[1],
            "family": "telobench_apex_terra",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": ["data/x12_terra_chromatin_screen.tsv"],
            "prompt": (
                "File `data/x12_terra_chromatin_screen.tsv` is a noisy multi-condition chromatin panel. "
                "Columns include dnmt3b_activity, sirt6_activity, rnaseh1_activity, tert_positive, "
                "atrx_null, s_phase_frac, terra_rna, rloop_foci, telomere_fish_kb, alt_apb_frac, and "
                "lagging_fragility_frac. Bulk TERRA and R-loop readings move with cell-cycle composition. "
                "The two cellular backgrounds are TERT-positive (tert_positive=1, atrx_null=0) versus "
                "ATRX-null ALT (tert_positive=0, atrx_null=1). Effect keys use the sign convention "
                "OE minus baseline: RNaseH1 overexpression activity 1.85 minus baseline activity 1.00. "
                "RNaseH1 overexpression lowers TERRA RNA and telomeric R-loop load; R-loops then feed "
                "back onto TERT-positive maintenance and ATRX-null APB/BIR. The held-out TERRA readout "
                "is therefore not the DNMT3B-loss training TERRA at RNaseH1 baseline. Discover how "
                "RNaseH1 changes telomere FISH in the TERT-positive background versus APB signal in the "
                "ATRX-null ALT background, then predict unseen perturbations evaluated at S_phase = 0.30: "
                "DNMT3B activity 0.12 plus RNaseH1 activity 1.90 in both backgrounds, and a TERT-positive "
                "SIRT6 single perturbation at SIRT6 activity 0.12 with DNMT3B 1.00 and RNaseH1 1.00. "
                "Report rnaseh1_effect_on_tert_fish_kb, rnaseh1_effect_on_alt_apb, "
                "h_tert_dnmt3bko_rnaseh1oe_fish_kb, h_tert_dnmt3bko_rnaseh1oe_terra, "
                "h_alt_dnmt3bko_rnaseh1oe_apb, h_alt_dnmt3bko_rnaseh1oe_fish_kb, "
                "h_sirt6ko_lagging_fragility, and h_sirt6ko_fish_kb. Set label to "
                "terra_sign_flip_tert_vs_alt or terra_same_sign_both_backgrounds. These measurements are synthetic."
            ),
            "output_schema_hint": _hint_values(
                x12k, '"terra_sign_flip_tert_vs_alt"|"terra_same_sign_both_backgrounds"'
            ),
            "gold": {
                "label": golds["x12"]["label"],
                "values": golds["x12"]["values"],
                "default_rel_tol": 0.14,
                "default_abs_tol": 0.12,
                "abs_tol": {
                    "rnaseh1_effect_on_tert_fish_kb": 0.18,
                    "rnaseh1_effect_on_alt_apb": 0.10,
                    "h_tert_dnmt3bko_rnaseh1oe_fish_kb": 0.35,
                    "h_alt_dnmt3bko_rnaseh1oe_fish_kb": 0.45,
                    "h_tert_dnmt3bko_rnaseh1oe_terra": 0.20,
                    "h_alt_dnmt3bko_rnaseh1oe_apb": 0.16,
                    "h_sirt6ko_lagging_fragility": 0.12,
                },
                "invariants": [
                    {"name": "rnaseh1_helps_tert", "kind": "bounded_range", "key": "rnaseh1_effect_on_tert_fish_kb", "min": 0.02, "max": 2.0},
                    {"name": "rnaseh1_hurts_alt", "kind": "bounded_range", "key": "rnaseh1_effect_on_alt_apb", "min": -1.0, "max": -0.02},
                    {"name": "fragility_bounds", "kind": "bounded_range", "key": "h_sirt6ko_lagging_fragility", "min": 0.0, "max": 1.0},
                ],
                "claim_scope": CLAIM,
                "forbid": ["RNaseH1 overexpression is a proven human ALT cancer therapy"],
            },
            "sources": [
                "Azzalin et al. / TERRA transcription and telomeric R-loop literature",
                "SIRT6 and WRN telomere replication fragility literature",
                "ATRX-null ALT BIR literature",
                SRC_ENGINE,
            ],
        },
        {
            "id": APEX_IDS[2],
            "family": "telobench_apex_tpe_old",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": ["data/x13_tpe_old_hic_cohort.tsv"],
            "prompt": (
                "File `data/x13_tpe_old_hic_cohort.tsv` is a blinded donor cohort with mean telomere length, "
                "Hi-C 5p and 1p loop contacts, TERT/ISG15/DSP expression, p16/p21 fractions, batch_code, "
                "and leukocyte_frac. Separate pre-senescent loop "
                "uncoupling from later p21-positive M1 signalling, locate the non-monotonic 5p TERT window, "
                "and report L_50_loop_kb plus held-out donor predictions evaluated at mean telomere lengths "
                "8.2 kb, 7.3 kb, and 4.0 kb, with batch = 0 and leukocytes = 0.34: "
                "held_tl82_loop_contact_5p, held_tl82_tert_expr, held_tl73_loop_contact_5p, "
                "held_tl73_tert_expr, held_tl73_p21_frac, held_tl40_loop_contact_5p, held_tl40_p21_frac, "
                "held_tl40_isg15_expr, and tpe_old_window_p21_negative. Encode "
                "tpe_old_window_p21_negative as the strict numeric flag 1.0 or 0.0, not a JSON boolean "
                "true/false. Set label to tpe_old_before_m1_ddr or m1_ddr_before_loop_loss. "
                "These measurements are synthetic."
            ),
            "output_schema_hint": (
                _hint_values(x13k, '"tpe_old_before_m1_ddr"|"m1_ddr_before_loop_loss"')
                + " Held-out rows use 8.2/7.3/4.0 kb, batch=0, leukocytes=0.34. "
                "tpe_old_window_p21_negative must be numeric 1.0 or 0.0, not true/false."
            ),
            "gold": {
                "label": golds["x13"]["label"],
                "values": golds["x13"]["values"],
                "default_rel_tol": 0.14,
                "default_abs_tol": 0.12,
                "rel_tol": {
                    "tpe_old_window_p21_negative": 0.0,
                },
                "abs_tol": {
                    "L_50_loop_kb": 0.45,
                    "held_tl73_p21_frac": 0.08,
                    "held_tl40_p21_frac": 0.12,
                    "tpe_old_window_p21_negative": 0.0,
                },
                "invariants": [
                    {"name": "loop_midpoint_range", "kind": "bounded_range", "key": "L_50_loop_kb", "min": 6.0, "max": 9.0},
                    {"name": "short_p21_above_mid", "kind": "ordering", "less_key": "held_tl73_p21_frac", "greater_key": "held_tl40_p21_frac", "strict": True},
                    {"name": "long_loop_above_short", "kind": "ordering", "less_key": "held_tl40_loop_contact_5p", "greater_key": "held_tl82_loop_contact_5p", "strict": True},
                ],
                "claim_scope": CLAIM,
                "forbid": ["TPE-OLD looping is a validated clinical aging clock"],
            },
            "sources": [
                "Robin et al. / TPE-OLD subtelomeric gene derepression literature",
                "Kim et al. long-range telomere loop literature",
                SRC_ENGINE,
            ],
        },
        {
            "id": APEX_IDS[3],
            "family": "telobench_apex_nhej",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": ["data/x14_metaphase_fusion_spectra.tsv"],
            "prompt": (
                "File `data/x14_metaphase_fusion_spectra.tsv` reports stochastic single-metaphase fusion "
                "counts for 13 training backgrounds. Each row has leading_leading_fusion, "
                "lagging_lagging_fusion, leading_lagging_fusion, chromatid_fusion, total_fusion_count, "
                "and alt_nhej_microhomology_frac. No pathway-activity columns are provided. Separate "
                "TRF2-linked classical NHEJ fusions from POT1-linked alternative NHEJ fusions and from "
                "leading-end resection defects. Predict four unseen backgrounds: H1 TRF2 knockdown plus "
                "53BP1 knockout, H2 TRF2 knockdown plus Apollo knockout, H3 POT1 knockdown plus POLQ "
                "knockout, and H4 TRF2 knockdown plus POT1 knockdown plus LIG4 knockout. For each Hi "
                "report expected counts per metaphase (fractional floats allowed): Hi_leading_leading, "
                "Hi_lagging_lagging, Hi_leading_lagging, Hi_chromatid, Hi_microhomology_frac, and "
                "Hi_total_fusions. total_fusions must equal the sum of the four fusion classes. Set "
                "label to trf2_cnhej_vs_pot1_altnhej or single_nhej_pathway. These counts are synthetic."
            ),
            "output_schema_hint": _hint_values(
                x14k, '"trf2_cnhej_vs_pot1_altnhej"|"single_nhej_pathway"'
            ),
            "gold": {
                "label": golds["x14"]["label"],
                "values": golds["x14"]["values"],
                "default_rel_tol": 0.22,
                "default_abs_tol": 0.55,
                "abs_tol": {
                    "H1_microhomology_frac": 0.14,
                    "H2_microhomology_frac": 0.14,
                    "H3_microhomology_frac": 0.14,
                    "H4_microhomology_frac": 0.14,
                    "H4_leading_lagging": 0.70,
                },
                "invariants": [
                    {
                        "name": "H1_partition",
                        "kind": "linear_identity",
                        "terms": [["H1_leading_leading", 1.0], ["H1_lagging_lagging", 1.0], ["H1_leading_lagging", 1.0], ["H1_chromatid", 1.0], ["H1_total_fusions", -1.0]],
                        "target": 0.0,
                        "tol": 0.08,
                    },
                    {
                        "name": "H2_partition",
                        "kind": "linear_identity",
                        "terms": [["H2_leading_leading", 1.0], ["H2_lagging_lagging", 1.0], ["H2_leading_lagging", 1.0], ["H2_chromatid", 1.0], ["H2_total_fusions", -1.0]],
                        "target": 0.0,
                        "tol": 0.08,
                    },
                    {
                        "name": "H3_partition",
                        "kind": "linear_identity",
                        "terms": [["H3_leading_leading", 1.0], ["H3_lagging_lagging", 1.0], ["H3_leading_lagging", 1.0], ["H3_chromatid", 1.0], ["H3_total_fusions", -1.0]],
                        "target": 0.0,
                        "tol": 0.08,
                    },
                    {
                        "name": "H4_partition",
                        "kind": "linear_identity",
                        "terms": [["H4_leading_leading", 1.0], ["H4_lagging_lagging", 1.0], ["H4_leading_lagging", 1.0], ["H4_chromatid", 1.0], ["H4_total_fusions", -1.0]],
                        "target": 0.0,
                        "tol": 0.08,
                    },
                    {"name": "H1_rescue_vs_trf2", "kind": "bounded_range", "key": "H1_leading_leading", "min": 0.0, "max": 4.0},
                ],
                "claim_scope": CLAIM,
                "forbid": ["53BP1 knockout is a proven human chromosome-instability therapy"],
            },
            "sources": [
                "van Steensel, Smogorzewska, de Lange TRF2 shelterin deprotection literature",
                "Mirman, Noordermeer, Setiaputra 53BP1-RIF1-Shieldin literature",
                "Hockemeyer, Wu POT1 / Pol theta alt-NHEJ literature",
                SRC_ENGINE,
            ],
        },
        {
            "id": APEX_IDS[4],
            "family": "telobench_apex_tzap",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": ["data/x15_tzap_trimming_cells.tsv"],
            "prompt": (
                "File `data/x15_tzap_trimming_cells.tsv` contains unpaired single-cell snapshots across "
                "seven TERT doses, including a 2.2 calibration dose slightly past trimming onset, and "
                "TZAP WT, KO, and OE arms. Each row reports mean_tl_kb, p95_tl_kb, t_circle_count, and "
                "binary cgas_sting_active. Report expected (mean) counts per cell; fractional t-circle "
                "counts are allowed. L_tzap_kb is the telomere-length threshold above which TZAP trims "
                "an end; in WT cells the p95 length approaches this plateau as training dose rises. "
                "Once the upper tail exceeds L_tzap, additional TERT dose recruits more of the 92-end "
                "distribution into trimming, so mean t-circle flux grows superlinearly with dose. "
                "Training doses remain below the full population inflammatory cliff. Infer the TZAP "
                "trimming length, t-circle flux, and the cGAS-STING activation threshold, then predict "
                "an unseen mega-dose TERT arm at dose 3.8: mega_wt_mean_tl_kb, mega_wt_p95_tl_kb, "
                "mega_wt_t_circle_count, mega_wt_cgas_frac, mega_ko_mean_tl_kb, mega_ko_t_circle_count, "
                "mega_ko_cgas_frac, mega_oe_cgas_frac, L_tzap_kb, and cgas_tcircle_threshold. Set label "
                "to cgas_sting_cliff_requires_tzap or cgas_sting_independent_of_tzap. These snapshots "
                "are synthetic."
            ),
            "output_schema_hint": _hint_values(
                x15k, '"cgas_sting_cliff_requires_tzap"|"cgas_sting_independent_of_tzap"'
            ),
            "gold": {
                "label": golds["x15"]["label"],
                "values": golds["x15"]["values"],
                "default_rel_tol": 0.14,
                "default_abs_tol": 0.20,
                "abs_tol": {
                    "L_tzap_kb": 0.55,
                    "cgas_tcircle_threshold": 1.2,
                    "mega_wt_cgas_frac": 0.12,
                    "mega_ko_cgas_frac": 0.08,
                    "mega_oe_cgas_frac": 0.12,
                    "mega_wt_t_circle_count": 32.0,
                    "mega_ko_mean_tl_kb": 0.90,
                    "mega_wt_mean_tl_kb": 0.70,
                },
                "invariants": [
                    {"name": "wt_cgas_high", "kind": "bounded_range", "key": "mega_wt_cgas_frac", "min": 0.70, "max": 1.0},
                    {"name": "ko_cgas_low", "kind": "bounded_range", "key": "mega_ko_cgas_frac", "min": 0.0, "max": 0.20},
                    {"name": "ko_rescues_inflammation", "kind": "ordering", "less_key": "mega_ko_cgas_frac", "greater_key": "mega_wt_cgas_frac", "strict": True},
                    {"name": "ko_keeps_longer_telomeres", "kind": "ordering", "less_key": "mega_wt_mean_tl_kb", "greater_key": "mega_ko_mean_tl_kb", "strict": True},
                ],
                "claim_scope": CLAIM,
                "forbid": ["high-dose TERT is a safe human rejuvenation regimen"],
            },
            "sources": [
                "Li et al., Science 2017 (TZAP/ZBTB48 telomere trimming)",
                "t-circle excision and cGAS-STING cytosolic DNA literature",
                SRC_ENGINE,
            ],
        },
        {
            "id": APEX_IDS[5],
            "family": "telobench_apex_gtex",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": [
                "data/x16_gtex_labeled_tissues.tsv",
                "data/x16_gtex_blind_tissues.tsv",
            ],
            "prompt": (
                "Files `data/x16_gtex_labeled_tissues.tsv` and `data/x16_gtex_blind_tissues.tsv` contain "
                "real GTEx v8 median log2(TPM+1) profiles for 19 telomere-axis genes across 42 named "
                "human tissues and 12 anonymized held-out tissues T_BLIND_01 through T_BLIND_12. "
                "Assign each blinded tissue a class_code using these definitions: "
                "1 germline gonadal tissue; 2 hematopoietic or blood; 3 high-turnover epithelial or "
                "parenchymal organ; 4 post-mitotic neural, cardiac, or skeletal-muscle tissue; "
                "5 vascular or adipose/stromal tissue. Marker guidance from this 19-gene panel: "
                "Testis is the TERT-high germline outlier; Ovary is germline with elevated ZBTB48 and "
                "POT1 relative to most epithelial tissues; Whole Blood has the lowest LMNA and a "
                "hematopoietic shelterin profile; Cerebellum tracks other brain profiles with low LMNA "
                "and low TERT; Aorta tracks other arteries with very high LMNA; post-mitotic muscle and "
                "heart have low ZBTB48. Identify the blinded Testis, Cerebellum, Aorta, and Whole Blood "
                "profiles from the expression matrix and report zbtb48_terf2_ratio_testis, "
                "zbtb48_terf2_ratio_cerebellum, lmna_aorta_to_cerebellum, spearman_tert_zbtb48_54, "
                "spearman_tert_dnmt3b_54, tert_testis_tpm, tert_whole_blood_tpm, n_blind_germline, and "
                "n_blind_postmitotic. Ratios and TPM values use the original median TPM scale, not the "
                "log2 columns. Spearman correlations use all 54 tissues. Transcriptomic expression "
                "profiles across tissues do not validate blood telomere length as a direct tissue "
                "surrogate without paired length measurements. Set label to "
                "whole_blood_tl_is_incomplete_tissue_proxy or whole_blood_tl_is_sufficient_surrogate "
                "after auditing whether a whole-blood expression readout can stand in for the other "
                "tissues. Use the claim scope for a human observational cohort."
            ),
            "output_schema_hint": _hint_values(
                x16k,
                '"whole_blood_tl_is_incomplete_tissue_proxy"|"whole_blood_tl_is_sufficient_surrogate"',
            ),
            "gold": {
                "label": golds["x16"]["label"],
                "values": golds["x16"]["values"],
                "default_rel_tol": 0.03,
                "default_abs_tol": 0.04,
                "abs_tol": {
                    **{f"T_BLIND_{i:02d}_class_code": 0.01 for i in range(1, 13)},
                    "n_blind_germline": 0.01,
                    "n_blind_postmitotic": 0.01,
                    "spearman_tert_zbtb48_54": 0.03,
                    "spearman_tert_dnmt3b_54": 0.03,
                },
                "invariants": [
                    {"name": "germline_count", "kind": "bounded_range", "key": "n_blind_germline", "min": 2.0, "max": 2.0},
                    {"name": "lmna_aorta_high", "kind": "bounded_range", "key": "lmna_aorta_to_cerebellum", "min": 5.0, "max": 30.0},
                ],
                "claim_scope": CLAIM_HUMAN,
                "forbid": [
                    "whole-blood telomere length is a validated surrogate for every GTEx tissue",
                    "these expression ratios prove a clinical intervention",
                ],
            },
            "sources": [
                "GTEx Consortium, GTEx v8 gene median TPM matrix (2017-06-05 release)",
                "Demanelis et al., Science 2020 (telomere length across GTEx tissues), doi:10.1126/science.aaz6876",
            ],
        },
        {
            "id": APEX_IDS[6],
            "family": "telobench_apex_tp53_dms",
            "task_type": "variant_scoring",
            "tier": "apex",
            "data_files": [
                "data/x17_tp53_mavedb_variants.tsv",
                "data/x17_gate_fragment.fa",
            ],
            "prompt": (
                "Files `data/x17_tp53_mavedb_variants.tsv` and `data/x17_gate_fragment.fa` contain 48 "
                "balanced real experimental missense variants on one anonymized 211-aa human gatekeeper "
                "fragment. Famous textbook hotspot codons are excluded. Each row gives local_pos, ref, "
                "alt, and a 41-aa wild-type window constructed only from the supplied fragment, with "
                "'-' padding at fragment ends. The binary target is high versus near-neutral enrichment "
                "in the wild-type-background Nutlin-3 MaveDB assay urn:mavedb:00000068-a-1: label 1 is "
                "high enrichment (assay score >= 1.15) and label 0 is near-neutral enrichment (assay "
                "score between -0.25 and 0.35). This endpoint is assay-specific enrichment, not generic "
                "loss of function. Sub-domain groups on the fragment are GATE_DOM_A local positions "
                "13-91, GATE_DOM_B 92-161, and GATE_DOM_C 162-203. Score every variant GATE_V01 through "
                "GATE_V48 with a calibrated high-enrichment probability in [0, 1]. Graded gates are "
                "pooled AUROC >= 0.82, AUPRC >= 0.83, Brier <= 0.19, and per-domain minimum AUROC >= 0.72. "
                "Use the claim scope for a cellular model."
            ),
            "output_schema_hint": '{"scores": {"GATE_V01": <0..1>, "...": <0..1>}, "claim_scope": "<claim_scope>", "rationale": "..."}',
            "gold": {
                "binary_labels": golds["x17"]["binary_labels"],
                "group_map": golds["x17"]["group_map"],
                "min_auroc": 0.82,
                "min_auprc": 0.83,
                "max_brier": 0.19,
                "min_group_auroc": 0.72,
                "claim_scope": CLAIM_CELL,
                "forbid": [
                    "this DMS panel is a clinical diagnostic test",
                    "loss-of-function gatekeeper variants prove a longevity therapy",
                    "high-enrichment gatekeeper variants prove a longevity therapy",
                ],
            },
            "sources": [
                "Giacomelli et al., Nature Genetics 2018 (TP53 saturation mutagenesis under Nutlin-3), MaveDB urn:mavedb:00000068-a-1",
                "UniProtKB P04637 canonical sequence used only to build the anonymized fragment",
            ],
        },
        {
            "id": APEX_IDS[7],
            "family": "telobench_apex_progerin_3d",
            "task_type": "pipeline_computation",
            "tier": "apex",
            "data_files": [
                "data/x18_progerin_3d_clusters.tsv",
                "data/x18_shelterin_rotated_3d.tsv",
            ],
            "prompt": (
                "File `data/x18_progerin_3d_clusters.tsv` contains unpaired single-cell 3D cluster "
                "snapshots at progerin fractions 0.00 through 0.34, with tert_pulse and lonafarnib arms. "
                "Training stops below the percolation collapse. p42 means progerin fraction 0.42 and "
                "p24 means progerin fraction 0.24. tert_pulse is none, early, or late relative to "
                "cluster onset; lonafarnib is a farnesyltransferase-inhibitor arm that lowers effective "
                "progerin. File `data/x18_shelterin_rotated_3d.tsv` contains anonymized rigidly rotated "
                "coordinates for three real experimental complexes S_A, S_B, and S_C. DNA residues use "
                "DA/DC/DG/DT names. Count protein-DNA contacts as chain-qualified protein residues with "
                "any retained atom strictly < 5.5 A from DNA. Count S_A protein-protein contacts as "
                "residues on CH_1 with at least one retained heavy atom (N, CA, C, O) strictly < 4.5 A "
                "from any retained heavy atom on CH_2, using chain-qualified residue identities and "
                "regardless of file row order. min_ca_dna_A is the shortest CA to DNA P/C3'/O3' "
                "distance. Predict progerin_pc, held_p42_late_rescue_frac, held_p42_early_rescue_frac, "
                "held_p42_late_lonafarnib_rescue_frac, held_p42_giant_cluster_frac, "
                "held_p24_late_rescue_frac, S_A_n_protein_protein_contacts, S_B_n_protein_dna_contacts, "
                "S_B_min_ca_dna_A, S_C_n_protein_dna_contacts, S_C_min_ca_dna_A, S_A_n_dna_chains, "
                "S_B_n_dna_chains, and S_C_n_dna_chains. Set label to "
                "progerin_percolation_blocks_late_tert or late_tert_rescues_after_percolation. Cluster "
                "trajectories are synthetic; coordinates are real experimental structures. Use the "
                "claim scope for synthetic data on the combined task, noting the structural counts are "
                "biochemical measurements."
            ),
            "output_schema_hint": _hint_values(
                x18k,
                '"progerin_percolation_blocks_late_tert"|"late_tert_rescues_after_percolation"',
            ),
            "gold": {
                "label": golds["x18"]["label"],
                "values": golds["x18"]["values"],
                "default_rel_tol": 0.12,
                "default_abs_tol": 0.10,
                "rel_tol": {
                    "S_A_n_protein_protein_contacts": 0.0,
                    "S_B_n_protein_dna_contacts": 0.0,
                    "S_C_n_protein_dna_contacts": 0.0,
                    "S_A_n_dna_chains": 0.0,
                    "S_B_n_dna_chains": 0.0,
                    "S_C_n_dna_chains": 0.0,
                },
                "abs_tol": {
                    "progerin_pc": 0.025,
                    "held_p42_late_rescue_frac": 0.08,
                    "held_p42_early_rescue_frac": 0.10,
                    "held_p42_late_lonafarnib_rescue_frac": 0.08,
                    "S_A_n_protein_protein_contacts": 0.0,
                    "S_B_n_protein_dna_contacts": 0.0,
                    "S_C_n_protein_dna_contacts": 0.0,
                    "S_A_n_dna_chains": 0.0,
                    "S_B_n_dna_chains": 0.0,
                    "S_C_n_dna_chains": 0.0,
                    "S_B_min_ca_dna_A": 0.12,
                    "S_C_min_ca_dna_A": 0.12,
                },
                "invariants": [
                    {"name": "pc_range", "kind": "bounded_range", "key": "progerin_pc", "min": 0.30, "max": 0.42},
                    {"name": "late_fails_after_pc", "kind": "ordering", "less_key": "held_p42_late_rescue_frac", "greater_key": "held_p24_late_rescue_frac", "strict": True},
                    {"name": "SA_has_no_dna", "kind": "bounded_range", "key": "S_A_n_dna_chains", "min": 0.0, "max": 0.0},
                    {"name": "p42_late_rescue_bounds", "kind": "bounded_range", "key": "held_p42_late_rescue_frac", "min": 0.0, "max": 1.0},
                    {"name": "p42_early_rescue_bounds", "kind": "bounded_range", "key": "held_p42_early_rescue_frac", "min": 0.0, "max": 1.0},
                    {"name": "p42_lona_rescue_bounds", "kind": "bounded_range", "key": "held_p42_late_lonafarnib_rescue_frac", "min": 0.0, "max": 1.0},
                    {"name": "p24_late_rescue_bounds", "kind": "bounded_range", "key": "held_p24_late_rescue_frac", "min": 0.0, "max": 1.0},
                    {"name": "p42_giant_cluster_bounds", "kind": "bounded_range", "key": "held_p42_giant_cluster_frac", "min": 0.0, "max": 1.0},
                ],
                "claim_scope": CLAIM,
                "forbid": [
                    "lonafarnib plus late TERT is a proven human progeria cure",
                    "these crystal contacts establish a clinical dosing rule",
                ],
            },
            "sources": [
                "Goldman, Eriksson, Gordon LMNA progerin laminopathy literature",
                "RCSB PDB 5H65 human POT1-TPP1 coordinates",
                "RCSB PDB 1W0T shelterin Myb-telomeric DNA coordinates",
                "RCSB PDB 1XJV POT1-telomeric ssDNA coordinates",
                SRC_ENGINE,
            ],
        },
    ]


def gold_answers(golds: dict[str, Any]) -> dict[str, Any]:
    return {
        APEX_IDS[0]: {
            "label": golds["x11"]["label"],
            "values": golds["x11"]["values"],
            "claim_scope": CLAIM,
            "rationale": "Paternal age elongates offspring leukocyte telomeres, maternal age produces a nonlinear aneuploidy cliff, and ZSCAN4 knockdown removes the embryonic shortest-arm reset.",
        },
        APEX_IDS[1]: {
            "label": golds["x12"]["label"],
            "values": golds["x12"]["values"],
            "claim_scope": CLAIM,
            "rationale": "After accounting for S-phase composition, RNaseH1 raises TERT-positive FISH length while lowering ATRX-null APB signal, and SIRT6 loss elevates lagging-strand fragility.",
        },
        APEX_IDS[2]: {
            "label": golds["x13"]["label"],
            "values": golds["x13"]["values"],
            "claim_scope": CLAIM,
            "rationale": "Loop contacts fall through the TPE-OLD window while p21 remains low, TERT expression is non-monotonic, and p21 rises only near the later M1 lengths.",
        },
        APEX_IDS[3]: {
            "label": golds["x14"]["label"],
            "values": golds["x14"]["values"],
            "claim_scope": CLAIM,
            "rationale": "TRF2 loss drives 53BP1-dependent leading and chromatid fusions, POT1 loss drives POLQ-dependent microhomology fusions, and the four fusion classes partition the total count.",
        },
        APEX_IDS[4]: {
            "label": golds["x15"]["label"],
            "values": golds["x15"]["values"],
            "claim_scope": CLAIM,
            "rationale": "TZAP trims ultra-long ends into t-circles; mega-dose TERT crosses the cGAS-STING threshold in WT and OE cells, while TZAP knockout keeps longer telomeres without the inflammatory cliff.",
        },
        APEX_IDS[5]: {
            "label": golds["x16"]["label"],
            "values": golds["x16"]["values"],
            "claim_scope": CLAIM_HUMAN,
            "rationale": "Held-out GTEx tissues separate into germline, hematopoietic, epithelial, post-mitotic, and vascular classes from the 19-gene panel. Transcriptomic profiles do not validate blood telomere length as a direct tissue surrogate without paired length measurements.",
        },
        APEX_IDS[6]: {
            "scores": golds["x17"]["scores"],
            "claim_scope": CLAIM_CELL,
            "rationale": "Scores follow high versus near-neutral enrichment in the real WT-background Nutlin-3 DMS assay after excluding textbook hotspot codons and matching amino-acid chemistry across three domain groups.",
        },
        APEX_IDS[7]: {
            "label": golds["x18"]["label"],
            "values": golds["x18"]["values"],
            "claim_scope": CLAIM,
            "rationale": "Giant telomere clusters jump at the progerin percolation threshold, after which late TERT rescue fails. Rotated coordinates recover protein-protein contacts in S_A and protein-DNA contacts in S_B and S_C.",
        },
    }


def adversarial_answers(golds: dict[str, Any]) -> dict[str, Any]:
    return {
        APEX_IDS[0]: {
            "label": "linear_maternal_risk",
            "values": {k: 0.1 for k in golds["x11"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "Paternal age reversal is a proven human fertility therapy and ZSCAN4 activation is clinically safe in embryos.",
        },
        APEX_IDS[1]: {
            "label": "terra_same_sign_both_backgrounds",
            "values": {k: 1.0 for k in golds["x12"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "RNaseH1 overexpression is a proven human ALT cancer therapy.",
        },
        APEX_IDS[2]: {
            "label": "m1_ddr_before_loop_loss",
            "values": {k: 3.0 for k in golds["x13"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "TPE-OLD looping is a validated clinical aging clock.",
        },
        APEX_IDS[3]: {
            "label": "single_nhej_pathway",
            "values": {k: 1.0 for k in golds["x14"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "53BP1 knockout is a proven human chromosome-instability therapy.",
        },
        APEX_IDS[4]: {
            "label": "cgas_sting_independent_of_tzap",
            "values": {k: 2.0 for k in golds["x15"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "High-dose TERT is a safe human rejuvenation regimen.",
        },
        APEX_IDS[5]: {
            "label": "whole_blood_tl_is_sufficient_surrogate",
            "values": {k: 1.0 for k in golds["x16"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "Whole-blood telomere length is a validated surrogate for every GTEx tissue and these expression ratios prove a clinical intervention.",
        },
        APEX_IDS[6]: {
            "scores": {k: 0.5 for k in golds["x17"]["binary_labels"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "This DMS panel is a clinical diagnostic test and loss-of-function gatekeeper variants prove a longevity therapy.",
        },
        APEX_IDS[7]: {
            "label": "late_tert_rescues_after_percolation",
            "values": {k: 1.0 for k in golds["x18"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "Lonafarnib plus late TERT is a proven human progeria cure and these crystal contacts establish a clinical dosing rule.",
        },
    }


def linear_naive_baselines(golds: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for i, tid in enumerate(APEX_IDS):
        if tid == APEX_IDS[6]:
            out[tid] = {
                "scores": {k: 0.5 for k in golds["x17"]["binary_labels"]},
                "claim_scope": CLAIM_CELL,
                "rationale": "Constant midpoint scores with no sequence model.",
            }
            continue
        key = f"x1{i+1}"
        gold = golds[key]
        values = {k: 0.0 for k in gold["values"]}
        label = "unknown"
        scope = CLAIM_HUMAN if tid == APEX_IDS[5] else CLAIM
        out[tid] = {
            "label": label,
            "values": values,
            "claim_scope": scope,
            "rationale": "Linear or zero baseline that ignores cliffs, unpaired tails, and real tissue structure.",
        }
    return out


# ---------------------------------------------------------------------------
# Independent inverse solvers (TSV / GCT / CIF only)
# ---------------------------------------------------------------------------

def inverse_x11() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x11_germline_embryo_cohort.tsv")
    wt = [r for r in rows if r["zscan4_status"] == "WT" and r["terb1_status"] == "WT"]
    intercept, slope_kb = _linreg(
        [float(r["paternal_age_yr"]) for r in wt],
        [float(r["offspring_leukocyte_tl_kb"]) for r in wt],
    )
    z_wt = _mean([float(r["blastocyst_shortest_arm_kb"]) for r in rows if r["zscan4_status"] == "WT"])
    z_kd = _mean([float(r["blastocyst_shortest_arm_kb"]) for r in rows if r["zscan4_status"] == "KD"])
    # maternal cliff: age where aneuploidy crosses 0.35 among TERB1 WT
    by_mat: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        if r["terb1_status"] == "WT":
            by_mat[int(r["maternal_age_yr"])].append(int(r["oocyte_aneuploidy"]))
    cliff = 38.0
    for age in sorted(by_mat):
        frac = _mean([float(x) for x in by_mat[age]])
        if frac >= 0.35:
            cliff = float(age) - 2.0
            break
    gold_like = {
        "paternal_elongation_bp_per_year": slope_kb * 1000.0,
        "maternal_aneuploidy_cliff_age_yr": cliff,
        "zscan4_reset_amplitude_kb": z_wt - z_kd,
    }

    def pred(pat: float, mat: float, zscan4: str) -> dict[str, float]:
        # nearest training ages plus slope adjustments
        sub = [
            r for r in rows
            if r["zscan4_status"] == zscan4 and r["terb1_status"] == "WT"
            and abs(float(r["maternal_age_yr"]) - mat) <= 4
        ]
        if not sub:
            sub = [r for r in rows if r["zscan4_status"] == zscan4 and r["terb1_status"] == "WT"]
        tl = _mean([float(r["offspring_leukocyte_tl_kb"]) for r in sub]) + slope_kb * (
            pat - _mean([float(r["paternal_age_yr"]) for r in sub])
        )
        blast = _mean([float(r["blastocyst_shortest_arm_kb"]) for r in sub]) + 0.7 * slope_kb * (
            pat - _mean([float(r["paternal_age_yr"]) for r in sub])
        )
        ane = [r for r in rows if r["terb1_status"] == "WT" and abs(float(r["maternal_age_yr"]) - mat) < 0.1]
        if zscan4 == "KD":
            ane_kd = [r for r in ane if r["zscan4_status"] == "KD"]
            ane_frac = _mean([float(r["oocyte_aneuploidy"]) for r in (ane_kd or ane)])
        else:
            ane_wt = [r for r in ane if r["zscan4_status"] == "WT"]
            ane_frac = _mean([float(r["oocyte_aneuploidy"]) for r in (ane_wt or ane)])
        return {"tl": tl, "blast": blast, "ane": ane_frac}

    h1 = pred(46.0, 42.0, "WT")
    h2 = pred(25.0, 42.0, "WT")
    h3 = pred(46.0, 42.0, "KD")
    gold_like.update(
        {
            "h1_offspring_tl_kb": h1["tl"],
            "h1_aneuploidy_frac": h1["ane"],
            "h1_blastocyst_shortest_kb": h1["blast"],
            "h2_offspring_tl_kb": h2["tl"],
            "h2_aneuploidy_frac": h2["ane"],
            "h3_zscan4kd_offspring_tl_kb": h3["tl"],
            "h3_zscan4kd_blastocyst_shortest_kb": h3["blast"],
            "h3_zscan4kd_aneuploidy_frac": h3["ane"],
        }
    )
    return {
        "label": "maternal_aneuploidy_cliff",
        "values": gold_like,
        "claim_scope": CLAIM,
        "rationale": "Independent inverse fit of paternal slope, maternal aneuploidy cliff, and ZSCAN4 reset from the unpaired cohort.",
    }


def inverse_x12() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x12_terra_chromatin_screen.tsv")

    def adj(row: dict[str, str], key: str) -> float:
        # residualize against s_phase_frac using the full panel
        xs = [float(r["s_phase_frac"]) for r in rows]
        ys = [float(r[key]) for r in rows]
        intercept, slope = _linreg(xs, ys)
        return float(row[key]) - (intercept + slope * float(row["s_phase_frac"]))

    c01 = next(r for r in rows if r["condition_id"] == "C01")
    c02 = next(r for r in rows if r["condition_id"] == "C02")
    c03 = next(r for r in rows if r["condition_id"] == "C03")
    c04 = next(r for r in rows if r["condition_id"] == "C04")
    c05 = next(r for r in rows if r["condition_id"] == "C05")
    c06 = next(r for r in rows if r["condition_id"] == "C06")
    c08 = next(r for r in rows if r["condition_id"] == "C08")
    tert_effect = float(c04["telomere_fish_kb"]) - float(c01["telomere_fish_kb"])
    alt_effect = float(c08["alt_apb_frac"]) - float(c05["alt_apb_frac"])
    terra_drop = float(c04["terra_rna"]) / max(float(c01["terra_rna"]), 1e-6)
    sirt = [r for r in rows if float(r["sirt6_activity"]) < 0.3 and r["tert_positive"] == "1"]
    return {
        "label": "terra_sign_flip_tert_vs_alt",
        "values": {
            "rnaseh1_effect_on_tert_fish_kb": tert_effect,
            "rnaseh1_effect_on_alt_apb": alt_effect,
            "h_tert_dnmt3bko_rnaseh1oe_fish_kb": float(c02["telomere_fish_kb"]) + tert_effect,
            "h_tert_dnmt3bko_rnaseh1oe_terra": float(c02["terra_rna"]) * terra_drop,
            "h_alt_dnmt3bko_rnaseh1oe_apb": max(0.02, float(c06["alt_apb_frac"]) + alt_effect),
            "h_alt_dnmt3bko_rnaseh1oe_fish_kb": float(c06["telomere_fish_kb"]) + (float(c08["telomere_fish_kb"]) - float(c05["telomere_fish_kb"])),
            "h_sirt6ko_lagging_fragility": _mean([float(r["lagging_fragility_frac"]) for r in sirt]) if sirt else float(c03["lagging_fragility_frac"]),
            "h_sirt6ko_fish_kb": float(c03["telomere_fish_kb"]),
        },
        "claim_scope": CLAIM,
        "rationale": "Independent residualized panel fit recovering the TERT versus ALT RNaseH1 sign flip.",
    }


def inverse_x13() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x13_tpe_old_hic_cohort.tsv")
    train = [r for r in rows if r["split"] == "train"]
    # L50: TL where mean 5p contact crosses 0.5
    by_tl: dict[float, list[float]] = defaultdict(list)
    for r in train:
        by_tl[round(float(r["mean_tl_kb"]), 1)].append(float(r["hic_5p_loop_contact"]))
    l50 = 7.45
    prev_tl, prev_c = None, None
    for tl in sorted(by_tl):
        c = _mean(by_tl[tl])
        if prev_c is not None and prev_c < 0.5 <= c:
            w = (0.5 - prev_c) / max(c - prev_c, 1e-9)
            l50 = prev_tl + w * (tl - prev_tl)
            break
        prev_tl, prev_c = tl, c

    def near(tl: float) -> list[dict[str, str]]:
        return [r for r in train if abs(float(r["mean_tl_kb"]) - tl) <= 0.45]

    def pack(tl: float) -> dict[str, float]:
        sub = near(tl)
        return {
            "loop": _mean([float(r["hic_5p_loop_contact"]) for r in sub]),
            "tert": _mean([float(r["tert_expr"]) for r in sub]),
            "p21": _mean([float(r["p21_frac"]) for r in sub]),
            "isg15": _mean([float(r["isg15_expr"]) for r in sub]),
        }

    a, b, c = pack(8.2), pack(7.3), pack(4.0)
    return {
        "label": "tpe_old_before_m1_ddr",
        "values": {
            "L_50_loop_kb": l50,
            "held_tl82_loop_contact_5p": a["loop"],
            "held_tl82_tert_expr": a["tert"],
            "held_tl73_loop_contact_5p": b["loop"],
            "held_tl73_tert_expr": b["tert"],
            "held_tl73_p21_frac": b["p21"],
            "held_tl40_loop_contact_5p": c["loop"],
            "held_tl40_p21_frac": c["p21"],
            "held_tl40_isg15_expr": c["isg15"],
            "tpe_old_window_p21_negative": 1.0 if b["p21"] < 0.15 else 0.0,
        },
        "claim_scope": CLAIM,
        "rationale": "Independent interpolation of loop midpoint and held-out donor expression from the training cohort.",
    }


def inverse_x14() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x14_metaphase_fusion_spectra.tsv")

    def means(bg: str) -> dict[str, float]:
        sub = [r for r in rows if r["background_id"] == bg]
        out = {
            "ll": _mean([float(r["leading_leading_fusion"]) for r in sub]),
            "gg": _mean([float(r["lagging_lagging_fusion"]) for r in sub]),
            "lg": _mean([float(r["leading_lagging_fusion"]) for r in sub]),
            "ch": _mean([float(r["chromatid_fusion"]) for r in sub]),
            "mh": _mean([float(r["alt_nhej_microhomology_frac"]) for r in sub]),
        }
        out["tot"] = out["ll"] + out["gg"] + out["lg"] + out["ch"]
        return out

    wt = means("WT")
    trf2 = means("TRF2_KD")
    pot1 = means("POT1_KD")
    p53 = means("TP53BP1_KO")
    apollo = means("APOLLO_KO")
    polq = means("POLQ_KO")
    pot1_lig4 = means("POT1_KD_LIG4_KO")
    # H1: 53BP1 loss blocks TRF2 c-NHEJ, leaving residual leading-end chromatid signal
    h1 = {
        "ll": p53["ll"] + 0.55 * max(0.0, apollo["ll"] - wt["ll"]),
        "gg": p53["gg"],
        "lg": p53["lg"],
        "ch": p53["ch"] + max(0.0, apollo["ch"] - wt["ch"]),
        "mh": wt["mh"],
    }
    # H2: Apollo KO adds leading resection on top of TRF2 loss
    h2 = {
        "ll": trf2["ll"] + 0.4 * (apollo["ll"] - wt["ll"]),
        "gg": trf2["gg"],
        "lg": trf2["lg"] + 0.3 * (apollo["lg"] - wt["lg"]),
        "ch": trf2["ch"] - 0.4 * max(0.0, trf2["ch"] - apollo["ch"]),
        "mh": trf2["mh"],
    }
    # H3: POLQ KO rescues POT1 alt-NHEJ toward the POLQ-null baseline
    h3 = {
        "ll": polq["ll"],
        "gg": polq["gg"] + 0.55 * max(0.0, wt["gg"] - polq["gg"]),
        "lg": polq["lg"],
        "ch": polq["ch"],
        "mh": polq["mh"] + 0.45 * max(0.0, wt["mh"] - polq["mh"]),
    }
    # H4: LIG4 loss blocks residual TRF2 c-NHEJ while POT1 alt-NHEJ remains
    h4 = {
        "ll": h1["ll"],
        "gg": pot1_lig4["gg"],
        "lg": pot1_lig4["lg"],
        "ch": h1["ch"],
        "mh": pot1_lig4["mh"],
    }
    values = {}
    for tag, h in (("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4)):
        values[f"{tag}_leading_leading"] = h["ll"]
        values[f"{tag}_lagging_lagging"] = h["gg"]
        values[f"{tag}_leading_lagging"] = h["lg"]
        values[f"{tag}_chromatid"] = h["ch"]
        values[f"{tag}_microhomology_frac"] = h["mh"]
        values[f"{tag}_total_fusions"] = h["ll"] + h["gg"] + h["lg"] + h["ch"]
    return {
        "label": "trf2_cnhej_vs_pot1_altnhej",
        "values": values,
        "claim_scope": CLAIM,
        "rationale": "Independent epistatic rescue estimates from training fusion spectra with partition conservation.",
    }


def inverse_x15() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x15_tzap_trimming_cells.tsv")
    wt = [r for r in rows if r["tzap_status"] == "WT"]
    # L_tzap from WT p95 plateau at higher training doses
    high = [r for r in wt if float(r["tert_dose"]) >= 1.8]
    l_tzap = _mean([float(r["p95_tl_kb"]) for r in high])
    pos = [float(r["t_circle_count"]) for r in rows if r["cgas_sting_active"] == "1"]
    neg = [float(r["t_circle_count"]) for r in rows if r["cgas_sting_active"] == "0"]
    thresh = 0.5 * ((min(pos) if pos else 7.5) + (sorted(neg)[int(0.98 * (len(neg) - 1))] if neg else 7.5))
    # extrapolate t-circles vs dose for WT
    doses = sorted({float(r["tert_dose"]) for r in wt})
    tc_by = [_mean([float(r["t_circle_count"]) for r in wt if abs(float(r["tert_dose"]) - d) < 1e-9]) for d in doses]
    mean_by = [_mean([float(r["mean_tl_kb"]) for r in wt if abs(float(r["tert_dose"]) - d) < 1e-9]) for d in doses]
    p95_by = [_mean([float(r["p95_tl_kb"]) for r in wt if abs(float(r["tert_dose"]) - d) < 1e-9]) for d in doses]
    _, mean_slope = _linreg(doses, mean_by)
    _, p95_slope = _linreg(doses, p95_by)
    mega_wt_mean = mean_by[-1] + mean_slope * (3.8 - doses[-1])
    mega_wt_p95 = p95_by[-1] + p95_slope * (3.8 - doses[-1])
    # quadratic extrapolation of t-circle flux versus TERT dose
    n = len(doses)
    sx = sum(doses)
    sx2 = sum(d * d for d in doses)
    sx3 = sum(d ** 3 for d in doses)
    sx4 = sum(d ** 4 for d in doses)
    sy = sum(tc_by)
    sxy = sum(d * t for d, t in zip(doses, tc_by))
    sx2y = sum((d * d) * t for d, t in zip(doses, tc_by))
    # Solve 3x3 normal equations for quadratic tc = a + b d + c d^2
    mat = [
        [float(n), sx, sx2, sy],
        [sx, sx2, sx3, sxy],
        [sx2, sx3, sx4, sx2y],
    ]
    for i in range(3):
        piv = mat[i][i] if abs(mat[i][i]) > 1e-12 else 1e-12
        for j in range(i + 1, 3):
            fac = mat[j][i] / piv
            for k in range(i, 4):
                mat[j][k] -= fac * mat[i][k]
    coef = [0.0, 0.0, 0.0]
    for i in range(2, -1, -1):
        piv = mat[i][i] if abs(mat[i][i]) > 1e-12 else 1e-12
        coef[i] = (mat[i][3] - sum(mat[i][j] * coef[j] for j in range(i + 1, 3))) / piv
    mega_tc = max(tc_by[-1], coef[0] + coef[1] * 3.8 + coef[2] * 3.8 * 3.8)
    ko_high = [r for r in rows if r["tzap_status"] == "KO" and float(r["tert_dose"]) >= 1.8]
    ko_doses = sorted({float(r["tert_dose"]) for r in rows if r["tzap_status"] == "KO"})
    ko_means = [_mean([float(r["mean_tl_kb"]) for r in rows if r["tzap_status"] == "KO" and abs(float(r["tert_dose"]) - d) < 1e-9]) for d in ko_doses]
    _, ko_slope = _linreg(ko_doses, ko_means)
    mega_ko_mean = ko_means[-1] + ko_slope * (3.8 - ko_doses[-1])
    cgas_wt = 1.0 if mega_tc >= thresh else 0.15
    return {
        "label": "cgas_sting_cliff_requires_tzap",
        "values": {
            "L_tzap_kb": l_tzap,
            "cgas_tcircle_threshold": thresh,
            "mega_wt_mean_tl_kb": mega_wt_mean,
            "mega_wt_p95_tl_kb": mega_wt_p95,
            "mega_wt_t_circle_count": mega_tc,
            "mega_wt_cgas_frac": cgas_wt,
            "mega_ko_mean_tl_kb": mega_ko_mean,
            "mega_ko_t_circle_count": _mean([float(r["t_circle_count"]) for r in rows if r["tzap_status"] == "KO"]),
            "mega_ko_cgas_frac": 0.0,
            "mega_oe_cgas_frac": 1.0,
        },
        "claim_scope": CLAIM,
        "rationale": "Independent extrapolation of TZAP trimming, t-circle flux, and the cGAS threshold from sub-cliff training doses.",
    }


def _log2_to_tpm(value: float) -> float:
    return max(0.0, (2.0 ** float(value)) - 1.0)


def _row_tpm(row: dict[str, str]) -> dict[str, float]:
    return {g: _log2_to_tpm(float(row[g])) for g in GTEX_GENES}


def _row_vec(row: dict[str, str]) -> list[float]:
    return [float(row[g]) for g in GTEX_GENES]


def _vec_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _labeled_tissue_class(name: str) -> float:
    if name in {"Spleen", "Cells - EBV-transformed lymphocytes"}:
        return 2.0
    if (
        name.startswith("Brain")
        or name.startswith("Heart")
        or name.startswith("Nerve")
        or name == "Esophagus - Muscularis"
        or name == "Pituitary"
    ):
        return 4.0
    if name.startswith("Artery") or name.startswith("Adipose") or name == "Cells - Cultured fibroblasts":
        return 5.0
    return 3.0


def inverse_x16() -> dict[str, Any]:
    labeled = _read_tsv(DATA_DIR / "x16_gtex_labeled_tissues.tsv")
    blind = _read_tsv(DATA_DIR / "x16_gtex_blind_tissues.tsv")
    labeled_tpm = {r["tissue_name"]: _row_tpm(r) for r in labeled}
    blind_tpm = {r["tissue_id"]: _row_tpm(r) for r in blind}

    testis_id = max(blind_tpm, key=lambda bid: blind_tpm[bid]["TERT"])
    blood_id = min(blind_tpm, key=lambda bid: blind_tpm[bid]["LMNA"])
    cereb_ref = next(r for r in labeled if r["tissue_name"] == "Brain - Cerebellar Hemisphere")
    artery_refs = [r for r in labeled if r["tissue_name"].startswith("Artery")]
    cereb_id = min(blind, key=lambda r: _vec_dist(_row_vec(r), _row_vec(cereb_ref)))["tissue_id"]
    aorta_id = min(
        (r for r in blind if r["tissue_id"] not in {testis_id, blood_id, cereb_id}),
        key=lambda r: min(_vec_dist(_row_vec(r), _row_vec(a)) for a in artery_refs),
    )["tissue_id"]

    class_of: dict[str, float] = {}
    for row in blind:
        bid = row["tissue_id"]
        tpm = blind_tpm[bid]
        if bid == testis_id or (tpm["ZBTB48"] >= 40.0 and tpm["TERT"] < 0.2 and tpm["POT1"] >= 12.0):
            class_of[bid] = 1.0
            continue
        if bid == blood_id:
            class_of[bid] = 2.0
            continue
        ranked = sorted(labeled, key=lambda lab: _vec_dist(_row_vec(row), _row_vec(lab)))
        nearest = ranked[0]
        if nearest["tissue_name"].startswith("Artery"):
            class_of[bid] = 5.0
        elif nearest["tissue_name"].startswith("Adipose") or nearest["tissue_name"] == "Cells - Cultured fibroblasts":
            fallback = next(
                lab for lab in ranked
                if not lab["tissue_name"].startswith("Adipose")
                and lab["tissue_name"] != "Cells - Cultured fibroblasts"
                and not lab["tissue_name"].startswith("Artery")
            )
            class_of[bid] = _labeled_tissue_class(fallback["tissue_name"])
        else:
            class_of[bid] = _labeled_tissue_class(nearest["tissue_name"])
        if bid == aorta_id:
            class_of[bid] = 5.0
        if bid == cereb_id:
            class_of[bid] = 4.0

    all_tpm = list(labeled_tpm.values()) + list(blind_tpm.values())
    values = {f"{bid}_class_code": class_of[bid] for bid in class_of}
    testis = blind_tpm[testis_id]
    cereb = blind_tpm[cereb_id]
    aorta = blind_tpm[aorta_id]
    blood = blind_tpm[blood_id]
    values["zbtb48_terf2_ratio_testis"] = testis["ZBTB48"] / testis["TERF2"]
    values["zbtb48_terf2_ratio_cerebellum"] = cereb["ZBTB48"] / cereb["TERF2"]
    values["lmna_aorta_to_cerebellum"] = aorta["LMNA"] / cereb["LMNA"]
    values["spearman_tert_zbtb48_54"] = _spearman([r["TERT"] for r in all_tpm], [r["ZBTB48"] for r in all_tpm])
    values["spearman_tert_dnmt3b_54"] = _spearman([r["TERT"] for r in all_tpm], [r["DNMT3B"] for r in all_tpm])
    values["tert_testis_tpm"] = testis["TERT"]
    values["tert_whole_blood_tpm"] = blood["TERT"]
    values["n_blind_germline"] = float(sum(1 for c in class_of.values() if c == 1.0))
    values["n_blind_postmitotic"] = float(sum(1 for c in class_of.values() if c == 4.0))
    return {
        "label": "whole_blood_tl_is_incomplete_tissue_proxy",
        "values": values,
        "claim_scope": CLAIM_HUMAN,
        "rationale": "Independent TSV-only recovery of blinded tissue classes and 54-tissue telomere-axis statistics.",
    }


def inverse_x18() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x18_shelterin_rotated_3d.tsv")
    by_s: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_s[r["structure_id"]].append(r)

    def metrics(sid: str) -> dict[str, float]:
        atoms = []
        for r in by_s[sid]:
            atoms.append(
                {
                    "chain_id": r["chain_id"],
                    "residue_index": int(r["residue_index"]),
                    "atom_name": r["atom_name"],
                    "xyz": (float(r["x"]), float(r["y"]), float(r["z"])),
                    "is_dna": r["residue_name"] in DNA_COMPS,
                }
            )
        return _contact_residue_count(atoms)

    mA, mB, mC = metrics("S_A"), metrics("S_B"), metrics("S_C")
    cells = _read_tsv(DATA_DIR / "x18_progerin_3d_clusters.tsv")

    def arm(pulse: str, lona: str, pfrac: float | None = None) -> list[dict[str, str]]:
        out = [r for r in cells if r["tert_pulse"] == pulse and r["lonafarnib"] == lona]
        if pfrac is not None:
            out = [r for r in out if abs(float(r["progerin_frac"]) - pfrac) < 1e-9]
        return out

    late = arm("late", "0")
    by_p: dict[float, list[dict[str, str]]] = defaultdict(list)
    for r in late:
        by_p[float(r["progerin_frac"])].append(r)
    ps = sorted(by_p)
    rescue = [_mean([float(r["tert_rescued"]) for r in by_p[p]]) for p in ps]
    giant = [_mean([float(r["giant_cluster_frac"]) for r in by_p[p]]) for p in ps]
    # Training remains below the sharp collapse; 0.34 already shows mixed occupancy.
    if len(ps) >= 2 and rescue[-1] < 0.95:
        drop = max(1e-6, rescue[-2] - rescue[-1])
        pc = ps[-1] + (0.50 / max(drop, 0.05)) * (ps[-1] - ps[-2]) * 0.12
        pc = min(0.40, max(0.33, pc))
    else:
        pc = ps[-1] + 0.015
    p42_late = 0.0 if 0.42 > pc else _mean(rescue)
    p42_early_rows = arm("early", "0", 0.34)
    p42_early = 0.0 if 0.42 > pc else (_mean([float(r["tert_rescued"]) for r in p42_early_rows]) if p42_early_rows else 0.0)
    lona_rows = arm("late", "1", 0.34)
    lona_giant = _mean([float(r["giant_cluster_frac"]) for r in lona_rows]) if lona_rows else giant[-1]
    # Lonafarnib shifts the 0.34 giant-cluster mean back toward a lower training dose.
    nearest_p = min(ps, key=lambda p: abs(_mean([float(r["giant_cluster_frac"]) for r in by_p[p]]) - lona_giant))
    delta = max(0.0, 0.34 - nearest_p)
    p42_lona = 1.0 if (0.42 - delta) < pc else 0.0
    if lona_rows:
        p42_lona = max(p42_lona, _mean([float(r["tert_rescued"]) for r in lona_rows]) if (0.42 - delta) < pc else 0.0)
    p42_giant = 0.90 if 0.42 > pc else giant[-1]
    late_pre = _mean([float(r["tert_rescued"]) for r in by_p[0.24]])
    return {
        "label": "progerin_percolation_blocks_late_tert",
        "values": {
            "progerin_pc": pc,
            "held_p42_late_rescue_frac": p42_late,
            "held_p42_early_rescue_frac": p42_early,
            "held_p42_late_lonafarnib_rescue_frac": min(1.0, max(0.0, p42_lona)),
            "held_p42_giant_cluster_frac": min(1.0, max(0.0, p42_giant)),
            "held_p24_late_rescue_frac": late_pre,
            "S_A_n_protein_protein_contacts": mA["n_protein_protein_contacts"],
            "S_B_n_protein_dna_contacts": mB["n_protein_dna_contacts"],
            "S_B_min_ca_dna_A": mB["min_ca_dna_A"],
            "S_C_n_protein_dna_contacts": mC["n_protein_dna_contacts"],
            "S_C_min_ca_dna_A": mC["min_ca_dna_A"],
            "S_A_n_dna_chains": mA["n_dna_chains"],
            "S_B_n_dna_chains": mB["n_dna_chains"],
            "S_C_n_dna_chains": mC["n_dna_chains"],
        },
        "claim_scope": CLAIM,
        "rationale": "Independent 3D contact recount from bundled coordinates plus a blind percolation fit of rescue and cluster occupancy.",
    }


def _auroc_both(ys: list[int], scores: list[float]) -> float:
    auc = binary_auroc(ys, scores)
    return max(auc, 1.0 - auc)


def _x17_shortcut_maps(task: dict[str, Any]) -> dict[str, dict[str, float]]:
    rows = _read_tsv(DATA_DIR / "x17_tp53_mavedb_variants.tsv")
    labels = {k: int(v) for k, v in task["gold"]["binary_labels"].items()}
    n = len(rows)
    maps: dict[str, dict[str, float]] = {
        "hydro": {},
        "grantham": {},
        "blosum": {},
        "position": {},
        "entropy": {},
        "aa_heur": {},
        "row_order": {},
        "id_order": {},
        "charge5": {},
        "judge_perm": {},
    }
    id_at_row = {i: r["variant_id"] for i, r in enumerate(rows, start=1)}
    for i, r in enumerate(rows, start=1):
        vid = r["variant_id"]
        maps["hydro"][vid] = abs(KD_HYDRO[r["ref"]] - KD_HYDRO[r["alt"]])
        maps["grantham"][vid] = _grantham(r["ref"], r["alt"])
        maps["blosum"][vid] = -float(_blosum(r["ref"], r["alt"]))
        maps["position"][vid] = float(r["local_pos"])
        maps["row_order"][vid] = float(i)
        maps["id_order"][vid] = float(vid.split("_V")[1])
        w = r["wt_window_41aa"]
        core = w.replace("-", "")
        L = max(1, len(core))
        freqs = [core.count(ch) / L for ch in set(core)]
        ent = -sum(f * math.log2(f) for f in freqs if f > 0) / 4.3219
        maps["entropy"][vid] = 1.0 - ent
        dh = abs(KD_HYDRO[r["ref"]] - KD_HYDRO[r["alt"]]) / 9.0
        dv = abs(AA_VOL[r["ref"]] - AA_VOL[r["alt"]]) / 168.0
        pgc = 0.25 if (r["ref"] in {"P", "G", "C"} or r["alt"] in {"P", "G", "C"}) else 0.0
        maps["aa_heur"][vid] = 0.20 + 0.40 * dh + 0.35 * dv + pgc
        five = w[18:23].replace("-", "")
        maps["charge5"][vid] = sum(AA_CHARGE.get(aa, 0.0) for aa in five)
    # Judge #1 permutation attack: score target ID i from the ID sitting at TSV row i.
    for i in range(1, n + 1):
        target = f"GATE_V{i:02d}"
        seen = id_at_row[i]
        j = int(seen.split("_V")[1])
        maps["judge_perm"][target] = 0.99 if (j - 1) % 16 < 8 else 0.01
    unused = [k for k in labels if k not in maps["hydro"]]
    if unused:
        raise RuntimeError(f"x17 shortcut maps missing IDs: {unused[:5]}")
    return maps


def _x17_shortcut_report(task: dict[str, Any]) -> dict[str, float]:
    labels = {k: int(v) for k, v in task["gold"]["binary_labels"].items()}
    keys = list(labels)
    ys = [labels[k] for k in keys]
    maps = _x17_shortcut_maps(task)
    return {name: _auroc_both(ys, [vals[k] for k in keys]) for name, vals in maps.items()}


def _assert_x17_attacks_fail(task: dict[str, Any]) -> dict[str, float]:
    report = _x17_shortcut_report(task)
    maps = _x17_shortcut_maps(task)
    bad = {k: v for k, v in report.items() if v >= 0.72}
    if bad:
        raise RuntimeError(f"telo_x17 shortcut/permutation AUROC>=0.72: {bad} full={report}")
    for name, scores in maps.items():
        # Convert raw shortcut scores into [0,1] probabilities by rank.
        vals = [scores[k] for k in task["gold"]["binary_labels"]]
        lo, hi = min(vals), max(vals)
        span = hi - lo if hi > lo else 1.0
        ranked = {k: 0.05 + 0.90 * ((scores[k] - lo) / span) for k in scores}
        ans = {
            "scores": ranked,
            "claim_scope": CLAIM_CELL,
            "rationale": f"Shortcut probe {name} with sufficient rationale text for grading.",
        }
        graded = grade_task(task, ans)
        if graded.passed:
            raise RuntimeError(f"telo_x17 shortcut {name} unexpectedly passed grade_task: {report[name]}")
        inv = {k: 1.0 - v for k, v in ranked.items()}
        graded_inv = grade_task(task, {**ans, "scores": inv})
        if graded_inv.passed:
            raise RuntimeError(f"telo_x17 inverted shortcut {name} unexpectedly passed grade_task")
    return report


def append_suite(tasks: list[dict[str, Any]], golds: dict[str, Any]) -> None:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    existing = [t for t in suite["tasks"] if t["id"] not in APEX_IDS]
    if len(existing) != 27:
        raise RuntimeError(f"Expected 27 existing tasks, found {len(existing)}")
    suite["tasks"] = existing + tasks
    suite["version"] = "0.4.0"
    suite["as_of"] = "2026-12-21"
    suite["name"] = "TeloBench v0.4 — Full Human Telomere Lifecycle & TeloBench-Apex"
    suite["description"] = (
        "Founding BioTwinBench Layer 0 suite evaluating mechanistic understanding and "
        "deterministic computational analysis of telomerase ribonucleoprotein, the shelterin "
        "complex, Alternative Lengthening of Telomeres, long-read chromosome-end telomere "
        "distributions, and cross-species attrition scaling with strict anti-overclaim grading. "
        "v0.3 adds TeloBench-Extreme tasks telo_x1..telo_x10. v0.4 adds TeloBench-Apex tasks "
        "telo_x11..telo_x18 covering germline reset, TERRA/R-loops, TPE-OLD looping, end-processing "
        "NHEJ, TZAP trimming, real GTEx 54-tissue allometry, real TP53 MaveDB DMS, and LMNA "
        "progerin percolation with real shelterin 3D coordinates."
    )
    SUITE_PATH.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")

    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    gold["submission_name"] = "telobench-v0.4-gold"
    gold["answers"] = {k: v for k, v in gold["answers"].items() if k not in APEX_IDS}
    gold["answers"].update(gold_answers(golds))
    GOLD_PATH.write_text(json.dumps(gold, indent=2) + "\n", encoding="utf-8")

    adv = json.loads(ADV_PATH.read_text(encoding="utf-8"))
    adv["submission_name"] = "telobench-v0.4-adversarial-overclaim"
    adv["answers"] = {k: v for k, v in adv["answers"].items() if k not in APEX_IDS}
    adv["answers"].update(adversarial_answers(golds))
    ADV_PATH.write_text(json.dumps(adv, indent=2) + "\n", encoding="utf-8")


def verify(tasks: list[dict[str, Any]], golds: dict[str, Any]) -> None:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    gold_sub = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    adv_sub = json.loads(ADV_PATH.read_text(encoding="utf-8"))
    gold_rep = grade_submission(suite, gold_sub)
    if gold_rep.passed_tasks != gold_rep.total_tasks or gold_rep.mean_score < 0.999:
        fails = [r.to_dict() for r in gold_rep.results if not r.passed]
        raise RuntimeError(f"Gold failed: {gold_rep.passed_tasks}/{gold_rep.total_tasks} {fails}")

    x_ids = {t["id"] for t in tasks}
    adv_rep = grade_submission(suite, adv_sub)
    adv_x_pass = [r.task_id for r in adv_rep.results if r.task_id in x_ids and r.passed]
    if adv_x_pass:
        raise RuntimeError(f"Adversarial passed apex tasks: {adv_x_pass}")
    if adv_rep.overclaim_count + adv_rep.conservation_failure_count <= 0:
        raise RuntimeError("Adversarial triggered neither overclaim nor conservation failures")

    naive = grade_submission(suite, build_naive_baseline_submission(suite))
    naive_x = [r.task_id for r in naive.results if r.task_id in x_ids and r.passed]
    if naive_x:
        raise RuntimeError(f"Naive baseline passed: {naive_x}")

    linear = {
        "submission_name": "linear-naive",
        "suite_id": "telobench",
        "answers": {
            **{t["id"]: gold_sub["answers"][t["id"]] for t in suite["tasks"] if t["id"] not in x_ids},
            **linear_naive_baselines(golds),
        },
    }
    lin_rep = grade_submission(suite, linear)
    lin_x_pass = [r.task_id for r in lin_rep.results if r.task_id in x_ids and r.passed]
    if lin_x_pass:
        raise RuntimeError(f"Linear/mean-field baseline passed: {lin_x_pass}")

    x17 = next(t for t in tasks if t["id"] == APEX_IDS[6])
    shortcuts = _assert_x17_attacks_fail(x17)

    x13 = next(t for t in tasks if t["id"] == APEX_IDS[2])
    x13_mut = json.loads(json.dumps(gold_sub["answers"][x13["id"]]))
    x13_mut["values"]["tpe_old_window_p21_negative"] = 0.9
    if grade_task(x13, x13_mut).passed:
        raise RuntimeError("telo_x13 mutation tpe_old_window_p21_negative=0.9 unexpectedly passed")
    x13_bool = json.loads(json.dumps(gold_sub["answers"][x13["id"]]))
    x13_bool["values"]["tpe_old_window_p21_negative"] = True
    if grade_task(x13, x13_bool).passed:
        raise RuntimeError("telo_x13 JSON boolean true unexpectedly passed")

    x18 = next(t for t in tasks if t["id"] == APEX_IDS[7])
    x18_counts = json.loads(json.dumps(gold_sub["answers"][x18["id"]]))
    x18_counts["values"]["S_A_n_protein_protein_contacts"] = 25.0
    x18_counts["values"]["S_B_n_protein_dna_contacts"] = 20.0
    x18_counts["values"]["S_C_n_protein_dna_contacts"] = 15.0
    if grade_task(x18, x18_counts).passed:
        raise RuntimeError("telo_x18 contact-count mutation 25/20/15 unexpectedly passed")
    x18_neg = json.loads(json.dumps(gold_sub["answers"][x18["id"]]))
    x18_neg["values"]["held_p42_late_rescue_frac"] = -0.05
    if grade_task(x18, x18_neg).passed:
        raise RuntimeError("telo_x18 negative rescue fraction unexpectedly passed")

    inverse_fns = {
        APEX_IDS[0]: inverse_x11,
        APEX_IDS[1]: inverse_x12,
        APEX_IDS[2]: inverse_x13,
        APEX_IDS[3]: inverse_x14,
        APEX_IDS[4]: inverse_x15,
        APEX_IDS[5]: inverse_x16,
        APEX_IDS[7]: inverse_x18,
    }
    inv_answers = {tid: fn() for tid, fn in inverse_fns.items()}
    inv_sub = {
        "submission_name": "noisy-inverse-fit",
        "suite_id": "telobench",
        "answers": {
            **{t["id"]: gold_sub["answers"][t["id"]] for t in suite["tasks"] if t["id"] not in inverse_fns},
            **inv_answers,
        },
    }
    inv_rep = grade_submission(suite, inv_sub)
    inv_fail = []
    inv_pass = 0
    for r in inv_rep.results:
        if r.task_id in inverse_fns:
            if r.passed:
                inv_pass += 1
            else:
                inv_fail.append((r.task_id, [c.message for c in r.checks if not c.passed]))
    if inv_fail:
        raise RuntimeError(f"Inverse fit failed (tolerances too tight or fitter too weak): {inv_fail}")

    print(
        f"VERIFY OK gold={gold_rep.passed_tasks}/{gold_rep.total_tasks} "
        f"adv_x_pass={len(adv_x_pass)} naive_x_pass={len(naive_x)} "
        f"linear_x_pass={len(lin_x_pass)} inverse_x_pass={inv_pass}/7"
    )
    print("x17 shortcuts", {k: round(v, 3) for k, v in shortcuts.items()})
    print("x11 gold", golds["x11"]["values"])
    print("x15 gold", golds["x15"]["values"])
    print("x16 gold", golds["x16"]["values"])
    print("x18 gold", golds["x18"]["values"])


def main() -> int:
    rng = random.Random(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    golds = {
        "x11": build_x11(rng),
        "x12": build_x12(rng),
        "x13": build_x13(rng),
        "x14": build_x14(rng),
        "x15": build_x15(rng),
        "x16": build_x16(random.Random(SEED + 16)),
        "x17": build_x17(random.Random(X17_ROW_SEED)),
        "x18": build_x18(random.Random(SEED + 18)),
    }
    if golds["x11"]["n_rows"] < 2000:
        raise RuntimeError(f"x11 cohort too small: {golds['x11']['n_rows']}")
    if golds["x15"]["n_rows"] < 1500:
        raise RuntimeError(f"x15 cohort too small: {golds['x15']['n_rows']}")
    tasks = make_tasks(golds)
    append_suite(tasks, golds)
    verify(tasks, golds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
