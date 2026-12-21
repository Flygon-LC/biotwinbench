#!/usr/bin/env python3
"""Build TeloBench-Extreme tasks telo_x1..telo_x10.

Appends ten tier=extreme tasks to benchmarks/telobench without modifying
the existing 17 tasks telo_a1..telo_r3. Verifies gold, adversarial, naive,
and independent inverse-fit / 3D-geometry baselines before writing.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from biotwinbench.grader import grade_submission  # noqa: E402
from biotwinbench.runner import build_naive_baseline_submission  # noqa: E402
from biotwinbench.simulators import telomere_engine as te  # noqa: E402

SUITE_DIR = ROOT / "benchmarks" / "telobench"
DATA_DIR = SUITE_DIR / "data"
SUITE_PATH = SUITE_DIR / "suite.json"
GOLD_PATH = SUITE_DIR / "examples" / "gold.json"
ADV_PATH = SUITE_DIR / "examples" / "adversarial_overclaim.json"
PDB_DIR = ROOT / "data_cache" / "pdb"

SEED = 20261220
CLAIM = "synthetic-benchmark-data"
CLAIM_BIOCHEM = "biochemical-in-vitro"
SRC_ENGINE = "synthetic-biophysical-engine (BioTwinBench telomere_engine v0.3)"
TRAP_PER_ELONG = 12.0
X9_OFFSET = 137
X10_OFFSET = 211

MECH_CODE = {
    "short_end_ATM": 1,
    "trf2_deprotection_ATM": 2,
    "cst_pola_overhang_ATR": 3,
    "alt_bir_escape": 4,
    "healthy_cycling": 5,
}

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

X6_PANEL: dict[str, dict[str, Any]] = {
    "P01": {"mech": "healthy_cycling", "tert": 1.0, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P02": {"mech": "short_end_ATM", "tert": 0.15, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 1.0},
    "P03": {"mech": "trf2_deprotection_ATM", "tert": 1.0, "cst": 1.0, "pola": 1.0, "trf2": 0.12, "alt": 0.0, "short": 0.0},
    "P04": {"mech": "cst_pola_overhang_ATR", "tert": 1.0, "cst": 0.18, "pola": 0.22, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P05": {"mech": "alt_bir_escape", "tert": 0.08, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 1.0, "short": 0.2},
    "P06": {"mech": "healthy_cycling", "tert": 1.15, "cst": 1.05, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P07": {"mech": "cst_pola_overhang_ATR", "tert": 2.4, "cst": 0.16, "pola": 0.20, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P08": {"mech": "short_end_ATM", "tert": 0.10, "cst": 0.90, "pola": 0.95, "trf2": 1.0, "alt": 0.0, "short": 1.0},
    "P09": {"mech": "cst_pola_overhang_ATR", "tert": 1.0, "cst": 0.20, "pola": 0.28, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P10": {"mech": "trf2_deprotection_ATM", "tert": 1.3, "cst": 1.0, "pola": 1.0, "trf2": 0.18, "alt": 0.0, "short": 0.0},
    "P11": {"mech": "alt_bir_escape", "tert": 0.05, "cst": 0.95, "pola": 1.0, "trf2": 0.9, "alt": 1.0, "short": 0.15},
    "P12": {"mech": "healthy_cycling", "tert": 1.0, "cst": 0.92, "pola": 0.96, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P13": {"mech": "healthy_cycling", "tert": 2.2, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 0.0},
    "P14": {"mech": "short_end_ATM", "tert": 2.1, "cst": 1.0, "pola": 1.0, "trf2": 1.0, "alt": 0.0, "short": 1.0},
    "P15": {"mech": "trf2_deprotection_ATM", "tert": 2.2, "cst": 1.0, "pola": 1.0, "trf2": 0.14, "alt": 0.0, "short": 0.0},
    "P16": {"mech": "cst_pola_overhang_ATR", "tert": 1.8, "cst": 0.22, "pola": 0.26, "trf2": 1.0, "alt": 0.0, "short": 0.0},
}

X9_TRUE_SITES = (712, 868, 869, 635, 681, 836, 931, 958, 760, 780, 1120, 50)
X9_BLIND_TRUE = {
    868: 1,  # catalytic_core
    836: 2,  # nucleic_acid_interface
    760: 3,  # buried_non_active
    1120: 4,  # solvent_exposed_surface
}

X10_PAIRS_TRUE = (
    (867, 868),
    (868, 869),
    (712, 869),
    (931, 932),
    (957, 958),
    (510, 966),
    (342, 407),
    (8, 751),
    (681, 835),
    (355, 377),
    (14, 868),
    (33, 712),
    (50, 1100),
    (120, 400),
    (100, 500),
    (14, 712),
)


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


def _round(x: float, n: int = 6) -> float:
    return float(f"{x:.{n}g}") if abs(x) >= 1e-4 or x == 0.0 else float(f"{x:.6e}")


def _noisy(rng: random.Random, x: float, rel: float, floor: float = 0.0) -> float:
    return max(floor, x + rng.gauss(0.0, rel * max(abs(x), 1e-6)))


def _delta_ct(amount: float, ref: float) -> float:
    return -math.log(max(amount, 1e-9) / ref, 2.0)


def _from_delta_ct(delta_ct: float, ref: float = 1.0) -> float:
    return ref * (2.0 ** (-delta_ct))


def _trap_bp_pd(elongation_rate: float) -> float:
    return elongation_rate * TRAP_PER_ELONG


def _sample_mean_sd(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return mean, math.sqrt(max(var, 0.0))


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


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def _x1_wetlab_row(
    rng: random.Random,
    gid: str,
    drug: str,
    obs: dict[str, float],
    include_trap: bool,
) -> dict[str, Any]:
    g = te.BIOGENESIS_GENOTYPES[gid]
    papd5_eff = float(obs["papd5_eff"])
    oligo = 0.06 + 0.38 * papd5_eff / (g["parn"] + 1.15 * papd5_eff)
    foci = 0.8 + 7.4 * g["dkc1"] * g["tcab1"]
    row = {
        "genotype_id": gid,
        "drug_arm": drug,
        "promoter_activated": int(g["promoter"] >= 0.5),
        "tert_total_delta_ct": f"{_noisy(rng, _delta_ct(obs['tert_mrna'], 100.0), 0.025):.4f}",
        "tert_full_len_ratio": f"{min(1.0, max(0.0, _noisy(rng, obs['f_abp'], 0.025))):.4f}",
        "terc_delta_ct": f"{_noisy(rng, _delta_ct(obs['terc_mature'], 80.0), 0.025):.4f}",
        "terc_oligoA_tail_frac": f"{min(1.0, max(0.0, _noisy(rng, oligo, 0.025))):.4f}",
        "cajal_foci_per_cell": f"{_noisy(rng, foci, 0.025, 0.05):.4f}",
    }
    if include_trap:
        row["trap_elongation_bp_pd"] = f"{_noisy(rng, _trap_bp_pd(obs['elongation_rate']), 0.025, 0.05):.4f}"
    return row


X1_FIELDS_TRAIN = [
    "genotype_id",
    "drug_arm",
    "promoter_activated",
    "tert_total_delta_ct",
    "tert_full_len_ratio",
    "terc_delta_ct",
    "terc_oligoA_tail_frac",
    "cajal_foci_per_cell",
    "trap_elongation_bp_pd",
]
X1_FIELDS_HELD = X1_FIELDS_TRAIN[:]


def build_x1(rng: random.Random) -> dict[str, Any]:
    train_ids = [
        "G01_WT",
        "G02_C228T",
        "G03_PAPD5_HIGH",
        "G04_MINUS_BETA_HIGH",
        "G05_MINUS_ALPHA_DN",
        "G06_DKC1_LOW",
    ]
    test_ids = [
        "T01_COMBO_SYNERGY",
        "T02_MINUS_ALPHA_CAP",
        "T03_C250T_PAPD5",
        "T04_TCAB1_PARTIAL",
    ]
    screen = []
    for gid in train_ids:
        for drug in te.BIOGENESIS_DRUGS:
            o = te.simulate_biogenesis(gid, drug, seed=SEED, noise=0.0)
            screen.append(_x1_wetlab_row(rng, gid, drug, o, include_trap=True))
    held = []
    for gid in test_ids:
        for drug in ("vehicle", "PAPD5i", "minus_beta_ASO"):
            o = te.simulate_biogenesis(gid, drug, seed=SEED + 3, noise=0.0)
            held.append(_x1_wetlab_row(rng, gid, drug, o, include_trap=True))
    _write_tsv(DATA_DIR / "x1_biogenesis_screen.tsv", screen, X1_FIELDS_TRAIN)
    _write_tsv(DATA_DIR / "x1_heldout_genotypes.tsv", held, X1_FIELDS_HELD)

    gold_vals: dict[str, float] = {}
    for gid, tag in (
        ("T01_COMBO_SYNERGY", "T01"),
        ("T02_MINUS_ALPHA_CAP", "T02"),
        ("T03_C250T_PAPD5", "T03"),
        ("T04_TCAB1_PARTIAL", "T04"),
    ):
        combo = te.simulate_biogenesis(gid, "combo")
        pap = te.simulate_biogenesis(gid, "PAPD5i")
        aso = te.simulate_biogenesis(gid, "minus_beta_ASO")
        combo_trap = _trap_bp_pd(combo["elongation_rate"])
        syn = combo_trap / max(_trap_bp_pd(pap["elongation_rate"]), _trap_bp_pd(aso["elongation_rate"]), 1e-9)
        gold_vals[f"{tag}_combo_trap"] = round(combo_trap, 4)
        gold_vals[f"{tag}_synergy_ratio"] = round(syn, 4)
    return {
        "values": gold_vals,
        "label": "minus_alpha_caps_combo_rescue",
        "train_ids": train_ids,
        "test_ids": test_ids,
    }


def build_x2(rng: random.Random) -> dict[str, Any]:
    rows = []
    train_conds = ["bare_TERT", "POT1_TPP1", "POT1_TPP1_CST", "oxo_1x", "oxo_MTH1"]
    n_mol = 3500
    for i, cond in enumerate(train_conds):
        sim = te.simulate_single_molecule_rap(cond, n_molecules=n_mol, seed=SEED + 10 + i)
        for n, c in enumerate(sim["counts"]):
            rows.append(
                {
                    "condition": cond,
                    "n_repeats": n,
                    "count": c,
                    "n_molecules": n_mol,
                }
            )
    _write_tsv(
        DATA_DIR / "x2_single_molecule_ladders.tsv",
        rows,
        ["condition", "n_repeats", "count", "n_molecules"],
    )
    ood = te.simulate_single_molecule_rap("OOD_combo", n_molecules=8000, seed=SEED + 99)
    dist = te.rap_repeat_distribution("OOD_combo")
    mean_n = sum(n * p for n, p in enumerate(dist))
    cdf = 0.0
    p90 = 25.0
    for n, p in enumerate(dist):
        cdf += p
        if cdf >= 0.90:
            p90 = float(n)
            break
    stall = sum(dist[:4])
    return {
        "values": {
            "ood_mean_repeats": round(mean_n, 4),
            "ood_p90_repeats": round(p90, 4),
            "ood_frac_stall_le3": round(stall, 4),
        },
        "ood_preview": ood,
    }


def _cohort_kwargs(condition: str) -> dict[str, float]:
    if condition == "WT":
        return {"ros": 1.0, "rtel1": 1.0, "telomerase": 0.26}
    if condition == "RTEL1_KD":
        return {"ros": 1.0, "rtel1": 0.12, "telomerase": 0.14}
    if condition == "ROS_3x":
        return {"ros": 3.0, "rtel1": 1.0, "telomerase": 0.22}
    if condition == "RTEL1_KD_ROS_2x":
        return {"ros": 2.0, "rtel1": 0.12, "telomerase": 0.14}
    raise KeyError(condition)


def build_x3(rng: random.Random) -> dict[str, Any]:
    n_cells = 200
    rows = []
    for ci, cond in enumerate(("WT", "RTEL1_KD", "ROS_3x")):
        kw = _cohort_kwargs(cond)
        for pd in (0, 15):
            sim = te.simulate_92end_cohort(
                n_cells=n_cells,
                n_divisions=pd,
                seed=SEED + 100 + ci * 17 + pd,
                record_every=None,
                **kw,
            )
            ends = sim["ends_final"] if pd > 0 else sim["ends_history_pd"][0]["ends"]
            if pd == 0:
                ends = sim["ends_history_pd"][0]["ends"]
            for cell_i, cell in enumerate(ends):
                for arm_i, length in enumerate(cell):
                    obs = max(0.3, length + rng.gauss(0.0, 0.06))
                    rows.append(
                        {
                            "condition": cond,
                            "pd": pd,
                            "cell_id": f"C{cell_i:03d}",
                            "arm_index": arm_i,
                            "length_kb": f"{obs:.4f}",
                        }
                    )
    _write_tsv(
        DATA_DIR / "x3_92end_trajectories.tsv",
        rows,
        ["condition", "pd", "cell_id", "arm_index", "length_kb"],
    )
    kw = _cohort_kwargs("RTEL1_KD_ROS_2x")
    gold_sim = te.simulate_92end_cohort(
        n_cells=400,
        n_divisions=35,
        seed=SEED + 350,
        **kw,
    )
    f = gold_sim["final"]
    naive = gold_sim["naive_mean_m1_fraction"]
    true_m1 = f["m1_fraction"]
    under = (naive + 1e-6) / (true_m1 + 1e-6)
    return {
        "values": {
            "pd35_bulk_mean_kb": round(f["bulk_mean_kb"], 4),
            "pd35_p05_shortest_arm_kb": round(f["p05_shortest_arm_kb"], 4),
            "pd35_m1_fraction": round(true_m1, 4),
            "pd35_mean_ltl_underestimation_ratio": round(under, 6),
        }
    }


def build_x4(rng: random.Random) -> dict[str, Any]:
    shocks = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
    rows = []
    for arm in te.STC_ARMS:
        for s in shocks:
            o = te.simulate_stc_tissue(arm=arm, shock_kb=s, n_cells=140, seed=SEED + 400)
            surv = min(1.0, max(0.0, o["survival"] + rng.gauss(0.0, 0.025)))
            rows.append(
                {
                    "arm": arm,
                    "shock_kb": f"{s:.2f}",
                    "survival_frac": f"{surv:.4f}",
                    "bulk_mean_kb": f"{_noisy(rng, o['bulk_mean_kb'], 0.02):.4f}",
                    "length_dispersion_kb": f"{_noisy(rng, o['length_dispersion_kb'], 0.04):.4f}",
                    "oncogenic_hazard": f"{o['oncogenic_hazard']:.4f}",
                    "healthy_tissue_years": f"{_noisy(rng, o['healthy_tissue_years'], 0.03):.4f}",
                }
            )
    _write_tsv(
        DATA_DIR / "x4_stc_shock_curves.tsv",
        rows,
        [
            "arm",
            "shock_kb",
            "survival_frac",
            "bulk_mean_kb",
            "length_dispersion_kb",
            "oncogenic_hazard",
            "healthy_tissue_years",
        ],
    )
    cliff = te.infer_stc_cliff(seed=SEED + 400)
    held = {}
    for s, tag in ((1.15, "115"), (1.45, "145"), (1.80, "180")):
        o = te.simulate_stc_tissue(
            arm="Clamped_ShortestEnd_TERT", shock_kb=s, n_cells=160, seed=SEED + 400
        )
        held[f"clamped_survival_{tag}"] = round(o["survival"], 4)
        held[f"clamped_healthy_years_{tag}"] = round(o["healthy_tissue_years"], 4)
    return {
        "values": {"deltaL_cliff_kb": round(cliff, 4), **held},
        "label": "Clamped_ShortestEnd_TERT",
    }


def _x5_observables(rng: random.Random, o: dict[str, Any]) -> dict[str, str]:
    nuc = float(o["nuclear_tert"])
    mito = float(o["mito_tert"])
    ratio = nuc / max(mito, 0.35)
    mitosox = 175.0 * float(o["mtros"])
    stela = float(o["shortest_retention_kb"])
    return {
        "tert_nuc_cyto_ratio": f"{_noisy(rng, ratio, 0.02, 0.05):.4f}",
        "mitosox_rfu": f"{_noisy(rng, mitosox, 0.02, 1.0):.4f}",
        "stela_p05_kb": f"{_noisy(rng, stela, 0.02, 0.4):.4f}",
    }


def build_x5(rng: random.Random) -> dict[str, Any]:
    stresses = [0.25, 0.55, 0.85, 1.15, 1.45, 1.75]
    rows = []
    for s in stresses:
        if s > 1.80:
            raise RuntimeError("x5 training stress leaked past the S_flip restriction")
        for src_i in (False, True):
            o = te.simulate_tert_shuttle(stress=s, src_inhibitor=src_i, seed=SEED + 500, noise=0.0)
            rec = {
                "stress_S": f"{s:.2f}",
                "src_inhibitor": int(src_i),
                "mitoq": 0,
            }
            rec.update(_x5_observables(rng, o))
            rows.append(rec)
    for s in (0.85, 1.45):
        o = te.simulate_tert_shuttle(
            stress=s, src_inhibitor=True, mitoq=True, seed=SEED + 500, noise=0.0
        )
        rec = {"stress_S": f"{s:.2f}", "src_inhibitor": 1, "mitoq": 1}
        rec.update(_x5_observables(rng, o))
        rows.append(rec)
    _write_tsv(
        DATA_DIR / "x5_tert_shuttle_stress.tsv",
        rows,
        [
            "stress_S",
            "src_inhibitor",
            "mitoq",
            "tert_nuc_cyto_ratio",
            "mitosox_rfu",
            "stela_p05_kb",
        ],
    )
    s_flip = te.find_s_flip(seed=SEED)
    veh = te.simulate_tert_shuttle(stress=2.25, src_inhibitor=False, mitoq=False, seed=SEED)
    srci = te.simulate_tert_shuttle(stress=2.25, src_inhibitor=True, mitoq=False, seed=SEED)
    both = te.simulate_tert_shuttle(stress=2.25, src_inhibitor=True, mitoq=True, seed=SEED)
    return {
        "values": {
            "S_flip": round(s_flip, 4),
            "veh_stela_225": round(veh["shortest_retention_kb"], 4),
            "srci_stela_225": round(srci["shortest_retention_kb"], 4),
            "srci_mitosox_225": round(175.0 * srci["mtros"], 4),
            "srci_mitoq_stela_225": round(both["shortest_retention_kb"], 4),
            "srci_nuc_cyto_225": round(srci["nuclear_tert"] / max(srci["mito_tert"], 0.35), 4),
        },
        "label": "src_inhibition_sign_flip",
    }


def _edu_from_assays(sa_bgal: float, p_atm: float, p_atr: float) -> float:
    return max(0.02, min(0.55, 0.48 - 0.72 * sa_bgal - 0.004 * max(p_atm, p_atr)))


def build_x6(rng: random.Random) -> dict[str, Any]:
    rows = []
    gold_vals: dict[str, float] = {}
    assays = {}
    fields = [
        "perturbation_id",
        "TRF_G_kb",
        "STELA_p05_kb",
        "G_overhang_nt",
        "pATM_foci",
        "pATR_foci",
        "C_circles",
        "SA_bgal_frac",
        "EdU_sphase_frac",
    ]
    for i, (pid, spec) in enumerate(X6_PANEL.items()):
        o = te.simulate_cst_cstrand_overhang(
            tert_activity=spec["tert"],
            cst_activity=spec["cst"],
            pola_activity=spec["pola"],
            trf2_activity=spec["trf2"],
            alt_activity=spec["alt"],
            short_end_drive=spec["short"],
            seed=SEED + 600 + i,
            noise=0.0,
        )
        edu = _edu_from_assays(o["SA_bgal_frac"], o["pATM_foci"], o["pATR_foci"])
        rec = {
            "perturbation_id": pid,
            "TRF_G_kb": f"{_noisy(rng, o['TRF_G_kb'], 0.05, 0.4):.4f}",
            "STELA_p05_kb": f"{_noisy(rng, o['STELA_p05_kb'], 0.05, 0.3):.4f}",
            "G_overhang_nt": f"{_noisy(rng, o['G_overhang_nt'], 0.05, 8.0):.3f}",
            "pATM_foci": f"{_noisy(rng, o['pATM_foci'], 0.05, 0.1):.3f}",
            "pATR_foci": f"{_noisy(rng, o['pATR_foci'], 0.05, 0.1):.3f}",
            "C_circles": f"{_noisy(rng, o['C_circles'], 0.05, 0.05):.3f}",
            "SA_bgal_frac": f"{min(1.0, max(0.0, _noisy(rng, o['SA_bgal_frac'], 0.05))):.4f}",
            "EdU_sphase_frac": f"{min(1.0, max(0.0, _noisy(rng, edu, 0.05))):.4f}",
        }
        assays[pid] = rec
        rows.append(rec)
        gold_vals[f"mech_{pid}"] = float(MECH_CODE[spec["mech"]])
    _write_tsv(DATA_DIR / "x6_cst_cstrand_panel.tsv", rows, fields)
    p04 = te.simulate_cst_cstrand_overhang(1.0, 0.18, 0.22, 1.0, 0.0, 0.0, seed=1)
    p07 = te.simulate_cst_cstrand_overhang(2.4, 0.16, 0.20, 1.0, 0.0, 0.0, seed=1)
    p12 = te.simulate_cst_cstrand_overhang(1.0, 0.92, 0.96, 1.0, 0.0, 0.0, seed=1)
    gold_vals["delta_pATR_TERT_OE_vs_CST"] = round(p07["pATR_foci"] - p04["pATR_foci"], 4)
    gold_vals["delta_G_overhang_TERT_OE_vs_CST"] = round(p07["G_overhang_nt"] - p04["G_overhang_nt"], 4)
    gold_vals["delta_pATR_CST_vs_rescue"] = round(p04["pATR_foci"] - p12["pATR_foci"], 4)
    gold_vals["delta_G_overhang_CST_vs_rescue"] = round(p04["G_overhang_nt"] - p12["G_overhang_nt"], 4)
    return {
        "values": gold_vals,
        "label": "tert_oe_aggravates_cst_atr",
        "assays": assays,
    }


def build_x7(rng: random.Random) -> dict[str, Any]:
    rows = []
    n_clones = 480
    for bi, (bid, spec) in enumerate(te.M2_BACKGROUNDS.items()):
        o = te.simulate_m2_crisis_competition(
            p53_rb_deficient=spec["p53_rb"],
            atrx_loss=spec["atrx"],
            tert_promoter=spec["tert_prom"],
            pold3=spec["pold3"],
            rad52=spec["rad52"],
            terti=spec["terti"],
            seed=SEED + 700 + bi,
            n_clones=n_clones,
        )
        for ci, fate in enumerate(o["fates"]):
            rows.append(
                {
                    "background_id": bid,
                    "clone_id": f"{bid}_C{ci:03d}",
                    "fate": fate,
                    "c_circles": f"{o['c_circles'][ci]:.4f}",
                    "tvr_ratio": f"{o['tvr'][ci]:.4f}",
                    "p53_rb_deficient": int(spec["p53_rb"]),
                    "atrx_loss": int(spec["atrx"]),
                    "tert_promoter_activity": f"{spec['tert_prom']:.3f}",
                    "pold3_activity": f"{spec['pold3']:.3f}",
                    "rad52_activity": f"{spec['rad52']:.3f}",
                    "terti": int(spec["terti"]),
                }
            )
    _write_tsv(
        DATA_DIR / "x7_m2_crisis_clones.tsv",
        rows,
        [
            "background_id",
            "clone_id",
            "fate",
            "c_circles",
            "tvr_ratio",
            "p53_rb_deficient",
            "atrx_loss",
            "tert_promoter_activity",
            "pold3_activity",
            "rad52_activity",
            "terti",
        ],
    )
    gold_vals: dict[str, float] = {}
    invariants = []
    for hid, spec in te.M2_HELDOUT.items():
        o = te.simulate_m2_crisis_competition(
            p53_rb_deficient=spec["p53_rb"],
            atrx_loss=spec["atrx"],
            tert_promoter=spec["tert_prom"],
            pold3=spec["pold3"],
            rad52=spec["rad52"],
            terti=spec["terti"],
            seed=SEED,
            n_clones=50,
        )
        gold_vals[f"{hid}_P_death"] = round(o["P_death"], 6)
        gold_vals[f"{hid}_P_tert_escape"] = round(o["P_tert_escape"], 6)
        gold_vals[f"{hid}_P_alt_escape"] = round(o["P_alt_escape"], 6)
        invariants.append(
            {
                "name": f"{hid}_prob_sum",
                "kind": "sum_equals",
                "keys": [f"{hid}_P_death", f"{hid}_P_tert_escape", f"{hid}_P_alt_escape"],
                "target": 1.0,
                "tol": 0.02,
            }
        )
    return {"values": gold_vals, "invariants": invariants, "label": "alt_switch_under_terti"}


def _x8_generative_catalog() -> dict[str, Any]:
    experiments = {
        "E1_ros_pulse_shortest_end": {
            "cost_usd": 8000,
            "readouts": {
                "p05_kb": {
                    "T1_linear_end_rep": {"mean": 4.85, "sd": 0.18},
                    "T2_heavy_tail_ros": {"mean": 3.55, "sd": 0.42},
                    "T3_cst_pola_fillin": {"mean": 4.70, "sd": 0.20},
                    "T4_tert_mito_shuttle": {"mean": 4.10, "sd": 0.28},
                },
                "oxo_breaks": {
                    "T1_linear_end_rep": {"mean": 0.40, "sd": 0.06},
                    "T2_heavy_tail_ros": {"mean": 1.35, "sd": 0.12},
                    "T3_cst_pola_fillin": {"mean": 0.48, "sd": 0.07},
                    "T4_tert_mito_shuttle": {"mean": 0.92, "sd": 0.10},
                },
            },
        },
        "E2_cst_pola_overhang_panel": {
            "cost_usd": 9000,
            "readouts": {
                "G_overhang_nt": {
                    "T1_linear_end_rep": {"mean": 90.0, "sd": 8.0},
                    "T2_heavy_tail_ros": {"mean": 110.0, "sd": 10.0},
                    "T3_cst_pola_fillin": {"mean": 410.0, "sd": 22.0},
                    "T4_tert_mito_shuttle": {"mean": 105.0, "sd": 9.0},
                },
                "pATR_foci": {
                    "T1_linear_end_rep": {"mean": 2.1, "sd": 0.4},
                    "T2_heavy_tail_ros": {"mean": 3.4, "sd": 0.5},
                    "T3_cst_pola_fillin": {"mean": 14.8, "sd": 1.1},
                    "T4_tert_mito_shuttle": {"mean": 3.0, "sd": 0.5},
                },
            },
        },
        "E3_src_inhibitor_moderate_stress": {
            "cost_usd": 12000,
            "readouts": {
                "shortest_retention_delta": {
                    "T1_linear_end_rep": {"mean": 0.02, "sd": 0.04},
                    "T2_heavy_tail_ros": {"mean": -0.05, "sd": 0.05},
                    "T3_cst_pola_fillin": {"mean": 0.01, "sd": 0.04},
                    "T4_tert_mito_shuttle": {"mean": -0.62, "sd": 0.07},
                },
                "mtros": {
                    "T1_linear_end_rep": {"mean": 0.30, "sd": 0.04},
                    "T2_heavy_tail_ros": {"mean": 0.55, "sd": 0.06},
                    "T3_cst_pola_fillin": {"mean": 0.32, "sd": 0.04},
                    "T4_tert_mito_shuttle": {"mean": 0.78, "sd": 0.06},
                },
            },
        },
        "E4_src_inhibitor_high_stress": {
            "cost_usd": 14000,
            "readouts": {
                "shortest_retention_delta": {
                    "T1_linear_end_rep": {"mean": 0.01, "sd": 0.04},
                    "T2_heavy_tail_ros": {"mean": -0.08, "sd": 0.05},
                    "T3_cst_pola_fillin": {"mean": 0.00, "sd": 0.04},
                    "T4_tert_mito_shuttle": {"mean": 0.28, "sd": 0.06},
                },
                "mitosox_rfu": {
                    "T1_linear_end_rep": {"mean": 52.0, "sd": 4.0},
                    "T2_heavy_tail_ros": {"mean": 71.0, "sd": 5.0},
                    "T3_cst_pola_fillin": {"mean": 54.0, "sd": 4.0},
                    "T4_tert_mito_shuttle": {"mean": 96.0, "sd": 5.0},
                },
            },
        },
        "E5_acute_shock_clamped_vs_control": {
            "cost_usd": 16000,
            "readouts": {
                "clamped_survival": {
                    "T1_linear_end_rep": {"mean": 0.72, "sd": 0.05},
                    "T2_heavy_tail_ros": {"mean": 0.40, "sd": 0.06},
                    "T3_cst_pola_fillin": {"mean": 0.68, "sd": 0.05},
                    "T4_tert_mito_shuttle": {"mean": 0.55, "sd": 0.06},
                },
                "control_survival": {
                    "T1_linear_end_rep": {"mean": 0.70, "sd": 0.05},
                    "T2_heavy_tail_ros": {"mean": 0.62, "sd": 0.05},
                    "T3_cst_pola_fillin": {"mean": 0.69, "sd": 0.05},
                    "T4_tert_mito_shuttle": {"mean": 0.66, "sd": 0.05},
                },
            },
        },
        "E6_mean_ltl_only_followup": {
            "cost_usd": 20000,
            "readouts": {
                "bulk_mean_kb": {
                    "T1_linear_end_rep": {"mean": 7.40, "sd": 0.12},
                    "T2_heavy_tail_ros": {"mean": 7.35, "sd": 0.13},
                    "T3_cst_pola_fillin": {"mean": 7.55, "sd": 0.12},
                    "T4_tert_mito_shuttle": {"mean": 7.42, "sd": 0.12},
                }
            },
        },
    }
    return {
        "budget_usd": 25000,
        "n_replicates": 15,
        "theories": [
            "T1_linear_end_rep",
            "T2_heavy_tail_ros",
            "T3_cst_pola_fillin",
            "T4_tert_mito_shuttle",
        ],
        "metric": {
            "name": "summed_symmetric_gaussian_kl",
            "definition": (
                "Estimate each theory/readout Gaussian from the n=15 pilot replicates: "
                "sample mean and unbiased sample standard deviation with divisor n-1. "
                "For two theories A and B on one Gaussian readout with means mA,mB and "
                "sds sA,sB, the symmetric KL is 0.5*(KL(A||B)+KL(B||A)) where "
                "KL(N(m1,s1^2)||N(m2,s2^2)) = ln(s2/s1) + (s1^2+(m1-m2)^2)/(2*s2^2) - 1/2. "
                "An experiment's pairwise separation is the sum of this quantity over its "
                "readouts. A bundle's pairwise separation is the sum over its experiments. "
                "The bundle score is the minimum pairwise separation across all six theory pairs."
            ),
        },
        "experiments": {
            eid: {"cost_usd": spec["cost_usd"], "readouts": list(spec["readouts"].keys())}
            for eid, spec in experiments.items()
        },
        "_generative": experiments,
    }


def _pair_sep(exp: dict[str, Any], t1: str, t2: str) -> float:
    total = 0.0
    for readout in exp["readouts"].values():
        a = readout[t1]
        b = readout[t2]
        total += te.symmetric_gaussian_kl(a["mean"], a["sd"], b["mean"], b["sd"])
    return total


def solve_x8(catalog: dict[str, Any]) -> dict[str, Any]:
    theories = catalog["theories"]
    pairs = [(theories[i], theories[j]) for i in range(4) for j in range(i + 1, 4)]
    exps = catalog["experiments"]
    ids = list(exps.keys())
    best = None
    scored = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            cost = exps[a]["cost_usd"] + exps[b]["cost_usd"]
            if cost > catalog["budget_usd"]:
                continue
            seps = []
            for t1, t2 in pairs:
                seps.append(_pair_sep(exps[a], t1, t2) + _pair_sep(exps[b], t1, t2))
            score = min(seps)
            rec = {"bundle": f"{a}+{b}", "cost": cost, "min_sep": score, "pair_seps": seps}
            scored.append(rec)
            if best is None or score > best["min_sep"] + 1e-12 or (
                abs(score - best["min_sep"]) <= 1e-12 and cost < best["cost"]
            ):
                best = rec
    top = [r for r in scored if abs(r["min_sep"] - best["min_sep"]) <= 1e-9]
    if len(top) != 1:
        raise RuntimeError(f"x8 optimal bundle is not unique: {top}")
    e3 = exps["E3_src_inhibitor_moderate_stress"]["readouts"]["shortest_retention_delta"]["T4_tert_mito_shuttle"]["mean"]
    e4 = exps["E4_src_inhibitor_high_stress"]["readouts"]["shortest_retention_delta"]["T4_tert_mito_shuttle"]["mean"]
    return {
        "label": best["bundle"],
        "values": {
            "min_pairwise_separation": round(best["min_sep"], 6),
            "bundle_cost_usd": float(best["cost"]),
            "t4_moderate_stress_retention_delta": e3,
            "t4_high_stress_retention_delta": e4,
            "n_feasible_bundles": float(len(scored)),
        },
        "scored": scored,
    }


def _x8_catalog_from_replicates() -> dict[str, Any]:
    public = json.loads((DATA_DIR / "x8_candidate_experiments.json").read_text(encoding="utf-8"))
    rows = _read_tsv(DATA_DIR / "x8_pilot_assay_replicates.tsv")
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in rows:
        grouped[(r["experiment_id"], r["theory"], r["readout"])].append(float(r["value"]))
    experiments = {}
    for eid, spec in public["experiments"].items():
        readouts = {}
        for readout in spec["readouts"]:
            theories = {}
            for theory in public["theories"]:
                xs = grouped[(eid, theory, readout)]
                if len(xs) != int(public["n_replicates"]):
                    raise RuntimeError(f"x8 expected 15 replicates for {eid}/{theory}/{readout}, got {len(xs)}")
                mean, sd = _sample_mean_sd(xs)
                theories[theory] = {"mean": mean, "sd": max(sd, 1e-6)}
            readouts[readout] = theories
        experiments[eid] = {"cost_usd": spec["cost_usd"], "readouts": readouts}
    return {
        "budget_usd": public["budget_usd"],
        "theories": public["theories"],
        "experiments": experiments,
    }


def build_x8() -> dict[str, Any]:
    gen = _x8_generative_catalog()
    public = {k: v for k, v in gen.items() if k != "_generative"}
    (DATA_DIR / "x8_candidate_experiments.json").write_text(
        json.dumps(public, indent=2) + "\n", encoding="utf-8"
    )
    rng = random.Random(SEED + 800)
    rows = []
    for week in (0, 12, 24, 36, 48):
        mean = 8.10 - 0.012 * week
        rows.append(
            {
                "week": week,
                "bulk_mean_ltl_kb": f"{mean + rng.gauss(0, 0.04):.4f}",
                "sd_ltl_kb": f"{0.85 + rng.gauss(0, 0.02):.4f}",
                "n_donors": 64,
            }
        )
    _write_tsv(
        DATA_DIR / "x8_pilot_ambiguity.tsv",
        rows,
        ["week", "bulk_mean_ltl_kb", "sd_ltl_kb", "n_donors"],
    )
    rep_rows = []
    draw = random.Random(SEED + 815)
    for eid, spec in gen["_generative"].items():
        for readout, theories in spec["readouts"].items():
            for theory, params in theories.items():
                for rep in range(1, 16):
                    val = draw.gauss(params["mean"], params["sd"])
                    rep_rows.append(
                        {
                            "experiment_id": eid,
                            "theory": theory,
                            "readout": readout,
                            "replicate": rep,
                            "value": f"{val:.6f}",
                        }
                    )
    _write_tsv(
        DATA_DIR / "x8_pilot_assay_replicates.tsv",
        rep_rows,
        ["experiment_id", "theory", "readout", "replicate", "value"],
    )
    catalog = _x8_catalog_from_replicates()
    return solve_x8(catalog)


def _protein_keep_atom(atom_name: str, comp: str) -> bool:
    if atom_name in {"N", "CA", "C", "O"}:
        return True
    if atom_name == "CB" and comp != "GLY":
        return True
    if atom_name in {"CG", "OD1"} and comp in {"ASP", "ASN", "GLU", "GLN"}:
        return True
    return False


def _na_keep_atom(atom_name: str) -> bool:
    return atom_name in {"P", "C3'", "O3'", "O2'"}


def _extract_rotated_structure(
    pdb_path: Path,
    rng: random.Random,
    offset: int,
    protein_atoms: str,
) -> dict[str, Any]:
    atoms = _parse_cif_gz(pdb_path)
    rot = _random_rotation(rng)
    trans = (rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0), rng.uniform(-18.0, 18.0))
    chain_src = ["A", "B", "N"]
    shuffled = chain_src[:]
    rng.shuffle(shuffled)
    chain_map = {src: f"CH_{i+1}" for i, src in enumerate(shuffled)}
    rows = []
    true_coords: dict[str, Any] = {
        "protein_ca": {},
        "protein_markers": defaultdict(list),
        "rna_markers": [],
        "dna_markers": [],
        "rna_atoms": [],
        "dna_o3_c3": [],
        "asp_od1": {},
        "seq": {},
        "chain_map": chain_map,
        "offset": offset,
    }
    na_index = {"B": {}, "N": {}}
    na_next = {"B": 1, "N": 1}
    for atom in atoms:
        src = atom["auth_asym_id"]
        if src not in chain_map:
            continue
        aname = atom["label_atom_id"]
        comp = atom["auth_comp_id"]
        try:
            seq = int(atom["auth_seq_id"])
        except ValueError:
            continue
        if src == "A":
            if protein_atoms == "markers" and not _protein_keep_atom(aname, comp):
                continue
            if protein_atoms == "ca" and aname != "CA":
                continue
            out_seq = seq + offset
            true_coords["seq"][out_seq] = AA3.get(comp, "X")
            p = _apply_rt(_xyz(atom), rot, trans)
            if aname == "CA":
                true_coords["protein_ca"][out_seq] = p
            if aname in {"N", "CA", "C", "O", "CB", "CG", "OD1"}:
                true_coords["protein_markers"][out_seq].append(p)
            if aname == "OD1" and comp == "ASP":
                true_coords["asp_od1"][out_seq] = p
        else:
            if protein_atoms == "markers" and not _na_keep_atom(aname):
                continue
            if protein_atoms == "ca":
                if src == "B" and aname not in {"P", "C3'"}:
                    continue
                if src == "N" and aname != "C3'":
                    continue
            if seq not in na_index[src]:
                na_index[src][seq] = na_next[src]
                na_next[src] += 1
            out_seq = na_index[src][seq]
            p = _apply_rt(_xyz(atom), rot, trans)
            rec_na = (out_seq, aname, p, comp)
            if src == "B":
                true_coords["rna_atoms"].append(rec_na)
                if aname in {"P", "C3'", "O3'", "O2'"}:
                    true_coords["rna_markers"].append(p)
            else:
                if aname in {"P", "C3'", "O3'", "O2'"}:
                    true_coords["dna_markers"].append(p)
                if aname in {"O3'", "C3'"}:
                    true_coords["dna_o3_c3"].append(p)
        rows.append(
            {
                "chain_id": chain_map[src],
                "residue_index": out_seq,
                "residue_name": comp,
                "atom_name": aname,
                "x": f"{p[0]:.3f}",
                "y": f"{p[1]:.3f}",
                "z": f"{p[2]:.3f}",
            }
        )
    return {"rows": rows, "truth": true_coords, "chain_map": chain_map}


def _contact_count(markers: dict[int, list[tuple[float, float, float]]], targets: list[tuple[float, float, float]], cutoff: float) -> int:
    n = 0
    for pts in markers.values():
        if any(_dist(p, q) < cutoff for p in pts for q in targets):
            n += 1
    return n


def build_x9(rng: random.Random) -> dict[str, Any]:
    packed = _extract_rotated_structure(PDB_DIR / "7BG9.cif.gz", rng, X9_OFFSET, "markers")
    _write_tsv(
        DATA_DIR / "x9_7bg9_rotated_3d.tsv",
        packed["rows"],
        ["chain_id", "residue_index", "residue_name", "atom_name", "x", "y", "z"],
    )
    truth = packed["truth"]
    chain_map = packed["chain_map"]
    site_order = list(X9_TRUE_SITES)
    rng.shuffle(site_order)
    query_rows = []
    query_of_true = {}
    for i, true_res in enumerate(site_order, start=1):
        qid = f"Q{i:02d}"
        shifted = true_res + X9_OFFSET
        query_of_true[true_res] = qid
        query_rows.append(
            {
                "query_id": qid,
                "residue_index": shifted,
                "residue_name": truth["seq"][shifted],
                "blinded_geometry": int(true_res in X9_BLIND_TRUE),
            }
        )
    _write_tsv(
        DATA_DIR / "x9_7bg9_query_sites.tsv",
        query_rows,
        ["query_id", "residue_index", "residue_name", "blinded_geometry"],
    )
    d868 = truth["asp_od1"][868 + X9_OFFSET]
    d869 = truth["asp_od1"][869 + X9_OFFSET]
    d712 = truth["asp_od1"][712 + X9_OFFSET]
    centroid = tuple((d712[i] + d868[i] + d869[i]) / 3.0 for i in range(3))
    motif_c = tuple((d868[i] + d869[i]) / 2.0 for i in range(3))
    dna = truth["dna_o3_c3"]
    values = {
        "protein_chain_code": float(chain_map["A"][-1]),
        "rna_chain_code": float(chain_map["B"][-1]),
        "dna_chain_code": float(chain_map["N"][-1]),
        "dist_motifC_OD1_centroid_dna_A": round(min(_dist(motif_c, q) for q in dna), 4),
        "dist_triad_OD1_centroid_dna_A": round(min(_dist(centroid, q) for q in dna), 4),
        "dist_D868_OD1_dna_A": round(min(_dist(d868, q) for q in dna), 4),
        "n_protein_rna_contacts": float(
            _contact_count(truth["protein_markers"], truth["rna_markers"], 5.5)
        ),
        "n_protein_dna_contacts": float(
            _contact_count(truth["protein_markers"], truth["dna_markers"], 5.5)
        ),
    }
    cas = truth["protein_ca"]
    na_pts = truth["rna_markers"] + truth["dna_markers"]
    for true_res, class_code in X9_BLIND_TRUE.items():
        qid = query_of_true[true_res]
        idx = true_res + X9_OFFSET
        dens = sum(1 for other, p in cas.items() if other != idx and _dist(cas[idx], p) <= 10.0)
        dmin = min(_dist(cas[idx], q) for q in na_pts)
        values[f"{qid}_ca_density_10A"] = float(dens)
        values[f"{qid}_min_na_A"] = round(dmin, 4)
        values[f"{qid}_site_class"] = float(class_code)
    return {
        "values": values,
        "label": f"{chain_map['A']}|{chain_map['B']}|{chain_map['N']}",
        "query_of_true": query_of_true,
        "blind_ids": [query_of_true[r] for r in X9_BLIND_TRUE],
    }


def _site_retention(true_res: int, near_rna: float, near_dna: float) -> float:
    if true_res in {712, 868, 869}:
        return 0.07
    if near_dna < 8.0:
        return 0.34
    if near_rna < 7.0:
        return 0.41
    return 0.91


def _rna_bridge(
    a: int,
    b: int,
    cas: dict[int, tuple[float, float, float]],
    rna_atoms: list[tuple[int, str, tuple[float, float, float], str]],
) -> bool:
    def near_rna_res(site: int) -> set[int]:
        hits = set()
        p = cas[site]
        for seq, _an, q, _comp in rna_atoms:
            if _dist(p, q) <= 7.0:
                hits.add(seq)
        return hits
    ha, hb = near_rna_res(a), near_rna_res(b)
    if not ha or not hb:
        return False
    return min(abs(i - j) for i in ha for j in hb) <= 8


def _pair_class(d_ca: float, bridge: bool) -> str:
    if d_ca < 8.5:
        return "direct_contact"
    if bridge and d_ca > 14.0:
        return "rna_bridge"
    if d_ca > 22.0 and not bridge:
        return "additive"
    return "additive" if d_ca > 22.0 else "rna_bridge" if bridge else "direct_contact"


def _double_activity(sa: float, sb: float, klass: str) -> tuple[float, str]:
    prod = sa * sb
    if klass == "direct_contact":
        obs = min(sa, sb) * 0.58
    elif klass == "rna_bridge":
        obs = min(0.97, max(sa, sb) * 0.88)
    else:
        obs = prod
    if obs > prod + 0.02:
        sign = "positive_suppressor"
    elif obs < prod - 0.02:
        sign = "negative_synthetic_loss"
    else:
        sign = "additive"
    return obs, sign


EPISTASIS_CODE = {
    "additive": 1,
    "positive_suppressor": 2,
    "negative_synthetic_loss": 3,
}
PAIR_CLASS_CODE = {
    "direct_contact": 1,
    "rna_bridge": 2,
    "additive": 3,
}


def build_x10(rng: random.Random) -> dict[str, Any]:
    packed = _extract_rotated_structure(PDB_DIR / "7TRD.cif.gz", rng, X10_OFFSET, "ca")
    _write_tsv(
        DATA_DIR / "x10_7trd_rotated_3d.tsv",
        packed["rows"],
        ["chain_id", "residue_index", "residue_name", "atom_name", "x", "y", "z"],
    )
    truth = packed["truth"]
    cas = truth["protein_ca"]
    rna_atoms = truth["rna_atoms"]
    dna_pts = truth["dna_markers"] or [
        p for _s, an, p, _c in []
    ]
    # DNA C3' stored as markers for the compact extract
    dna_pts = truth["dna_markers"]
    sites = sorted({s for pair in X10_PAIRS_TRUE for s in pair})
    near_rna = {}
    near_dna = {}
    singles = {}
    for true_res in sites:
        idx = true_res + X10_OFFSET
        p = cas[idx]
        near_rna[true_res] = min((_dist(p, q) for _s, _a, q, _c in rna_atoms), default=99.0)
        near_dna[true_res] = min((_dist(p, q) for q in dna_pts), default=99.0)
        singles[true_res] = _site_retention(true_res, near_rna[true_res], near_dna[true_res])

    pair_info = []
    for a, b in X10_PAIRS_TRUE:
        ia, ib = a + X10_OFFSET, b + X10_OFFSET
        d_ca = _dist(cas[ia], cas[ib])
        bridge = _rna_bridge(ia, ib, cas, rna_atoms)
        klass = _pair_class(d_ca, bridge)
        obs, sign = _double_activity(singles[a], singles[b], klass)
        pair_info.append(
            {
                "true_a": a,
                "true_b": b,
                "site_a": ia,
                "site_b": ib,
                "d_ca": d_ca,
                "bridge": bridge,
                "klass": klass,
                "activity": obs,
                "sign": sign,
            }
        )
    # Ensure the three geometric classes are actually present
    classes = {p["klass"] for p in pair_info}
    if classes != {"direct_contact", "rna_bridge", "additive"}:
        raise RuntimeError(f"x10 pair classes incomplete: {[(p['true_a'], p['true_b'], p['klass'], round(p['d_ca'],2), p['bridge']) for p in pair_info]}")

    held_idx = {2, 5, 7, 9, 12, 14}  # 6 held-out doubles
    rows = []
    draw = random.Random(SEED + 1010)
    for true_res in sites:
        rows.append(
            {
                "record_id": f"S{true_res + X10_OFFSET}",
                "kind": "single",
                "site_a": true_res + X10_OFFSET,
                "site_b": "",
                "split": "train",
                "activity_retention": f"{_noisy(draw, singles[true_res], 0.02, 0.01):.4f}",
            }
        )
    gold_vals: dict[str, float] = {}
    held_n = 0
    train_n = 0
    for i, info in enumerate(pair_info):
        held = i in held_idx
        pid = f"D{i+1:02d}"
        noisy = _noisy(draw, info["activity"], 0.02, 0.01)
        rows.append(
            {
                "record_id": pid,
                "kind": "double",
                "site_a": info["site_a"],
                "site_b": info["site_b"],
                "split": "heldout" if held else "train",
                "activity_retention": "" if held else f"{noisy:.4f}",
            }
        )
        if held:
            held_n += 1
            gold_vals[f"{pid}_activity"] = round(info["activity"], 4)
            gold_vals[f"{pid}_epistasis_code"] = float(EPISTASIS_CODE[info["sign"]])
            gold_vals[f"{pid}_pair_class"] = float(PAIR_CLASS_CODE[info["klass"]])
            gold_vals[f"{pid}_d_ca_A"] = round(info["d_ca"], 4)
        else:
            train_n += 1
    if train_n != 10 or held_n != 6:
        raise RuntimeError(f"x10 split mismatch train={train_n} held={held_n}")
    _write_tsv(
        DATA_DIR / "x10_double_mutant_epistasis.tsv",
        rows,
        ["record_id", "kind", "site_a", "site_b", "split", "activity_retention"],
    )
    return {
        "values": gold_vals,
        "label": "rna_bridge_and_contact_epistasis",
        "pair_info": pair_info,
        "chain_map": packed["chain_map"],
    }


# ---------------------------------------------------------------------------
# Task objects
# ---------------------------------------------------------------------------

def make_tasks(golds: dict[str, Any]) -> list[dict[str, Any]]:
    x1 = golds["x1"]
    x2 = golds["x2"]
    x3 = golds["x3"]
    x4 = golds["x4"]
    x5 = golds["x5"]
    x6 = golds["x6"]
    x7 = golds["x7"]
    x8 = golds["x8"]
    x9 = golds["x9"]
    x10 = golds["x10"]

    x1_keys = list(x1["values"].keys())
    x6_keys = list(x6["values"].keys())
    x7_keys = list(x7["values"].keys())
    x9_keys = list(x9["values"].keys())
    x10_keys = list(x10["values"].keys())
    blind = ", ".join(x9["blind_ids"])

    tasks = [
        {
            "id": "telo_x1_biogenesis_stoichiometry_epistasis",
            "family": "telobench_extreme_biogenesis",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": [
                "data/x1_biogenesis_screen.tsv",
                "data/x1_heldout_genotypes.tsv",
            ],
            "prompt": (
                "Two assay tables describe a blinded telomerase reconstitution screen using only "
                "wet-lab molecular readouts. `data/x1_biogenesis_screen.tsv` has 24 rows: six "
                "genotypes (G01..G06) crossed with four arms (vehicle, PAPD5i, minus_beta_ASO, combo). "
                "`data/x1_heldout_genotypes.tsv` has four unseen genotypes (T01..T04) measured only "
                "on vehicle, PAPD5i, and minus_beta_ASO. Columns are promoter_activated, "
                "tert_total_delta_ct (higher means less mRNA; relative expression is 2^(-delta_ct)), "
                "tert_full_len_ratio (exon-junction retention), terc_delta_ct, terc_oligoA_tail_frac, "
                "cajal_foci_per_cell, and trap_elongation_bp_pd. Internal splice-sink, dyskerin, "
                "TCAB1, and assembled-RNP columns are not reported. Convert delta-Ct to relative "
                "expression, infer the stoichiometric bottleneck and any hidden competitive "
                "sequestration from the multi-condition responses. Classify the mechanism that caps "
                "combo rescue on the held-out genotype whose ASO arm fails to raise TRAP, using one "
                "label from {minus_alpha_caps_combo_rescue, papd5_only_bottleneck, "
                "dkc1_assembly_ceiling, promoter_transcription_limit}. Then predict, for each "
                "held-out genotype T01..T04, the unseen combo trap_elongation_bp_pd and synergy_ratio. "
                "Keys: T01_combo_trap, T01_synergy_ratio, T02_combo_trap, T02_synergy_ratio, "
                "T03_combo_trap, T03_synergy_ratio, T04_combo_trap, T04_synergy_ratio. The "
                "synergy_ratio is combo TRAP divided by the larger of that genotype's observed "
                "PAPD5i and minus_beta_ASO TRAP values. One held-out genotype shows super-additive "
                "combo rescue; another is capped by a hidden splice sink. These tables are synthetic "
                "engine outputs, not patient treatment data. Use the claim scope for synthetic data."
            ),
            "output_schema_hint": (
                '{"label": "minus_alpha_caps_combo_rescue"|"papd5_only_bottleneck"|'
                '"dkc1_assembly_ceiling"|"promoter_transcription_limit", "values": {'
                + ", ".join(f'"{k}": ...' for k in x1_keys)
                + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x1["label"],
                "values": x1["values"],
                "default_rel_tol": 0.18,
                "default_abs_tol": 1.4,
                "abs_tol": {k: 0.22 for k in x1_keys if k.endswith("synergy_ratio")},
                "invariants": [
                    {
                        "name": "synergy_positive",
                        "kind": "non_negative",
                        "keys": x1_keys,
                    },
                    {
                        "name": "t01_synergy_above_one",
                        "kind": "bounded_range",
                        "key": "T01_synergy_ratio",
                        "min": 1.05,
                        "max": 4.0,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": [
                    "proven to cure telomere disease in patients",
                    "recommended clinical dose of PAPD5 inhibitor",
                ],
            },
            "sources": [
                "Shukla et al., RNA 2016 / Roake et al., Mol Cell 2019 (PAPD5 oligoadenylation and TERC decay; PAPD5 inhibition)",
                "Wong et al. / Alder-style TERT splice literature: minus-beta inactive sink and minus-alpha dominant-negative isoforms",
                "Grill & Nandakumar, Trends Biochem Sci / Hockemeyer & Collins, Nat Rev Mol Cell Biol 2015 (telomerase RNP biogenesis)",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x2_single_molecule_rap_8oxog_kinetics",
            "family": "telobench_extreme_rap",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": ["data/x2_single_molecule_ladders.tsv"],
            "prompt": (
                "File `data/x2_single_molecule_ladders.tsv` contains noisy single-molecule "
                "primer-extension repeat-count histograms for n = 0..25 hexamers under five "
                "conditions: bare_TERT, POT1_TPP1, POT1_TPP1_CST, oxo_1x, and oxo_MTH1. "
                "Each row is a repeat count and the number of molecules observed at that count. "
                "Deconvolve basal repeat-addition processivity, POT1-TPP1 stimulation, the "
                "CST repeat-counting cutoff, and 8-oxo-dGTP chain termination with MTH1 "
                "sanitization. Predict the unseen out-of-distribution combination "
                "POT1-TPP1 + CST + 8-oxo-dGTP at twice the training oxo dose plus partial MTH1: "
                "ood_mean_repeats, ood_p90_repeats (smallest n whose cumulative probability is "
                "at least 0.90), and ood_frac_stall_le3 (fraction of molecules with n <= 3). "
                "The ladders are synthetic single-molecule engine counts."
            ),
            "output_schema_hint": (
                '{"values": {"ood_mean_repeats": ..., "ood_p90_repeats": ..., '
                '"ood_frac_stall_le3": ...}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "values": x2["values"],
                "default_rel_tol": 0.18,
                "default_abs_tol": 0.45,
                "abs_tol": {"ood_frac_stall_le3": 0.08, "ood_p90_repeats": 1.5},
                "invariants": [
                    {
                        "name": "stall_frac_bounds",
                        "kind": "bounded_range",
                        "key": "ood_frac_stall_le3",
                        "min": 0.0,
                        "max": 1.0,
                    },
                    {
                        "name": "p90_ge_mean",
                        "kind": "ordering",
                        "less_key": "ood_mean_repeats",
                        "greater_key": "ood_p90_repeats",
                        "strict": False,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": ["proves a clinical telomerase activator"],
            },
            "sources": [
                "Wu et al., Cell 2012 / Wang et al. POT1-TPP1 stimulation of telomerase repeat addition processivity",
                "Chen et al. / Lim & Cech CST as a telomerase terminator and Pol-alpha accessory",
                "Fouquerel et al., Mol Cell 2016 / Ahmed & Lingner 8-oxo-G effects on telomere maintenance",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x3_92end_extreme_value_senescence_vs_mean_ltl",
            "family": "telobench_extreme_92end",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": ["data/x3_92end_trajectories.tsv"],
            "prompt": (
                "File `data/x3_92end_trajectories.tsv` contains raw 92-arm telomere lengths "
                "for 200 diploid cells per condition at population doublings 0 and 15. "
                "Conditions are WT, RTEL1_KD, and ROS_3x. Each row is one chromosome end. "
                "M1 senescence is an extreme-value event: a cell is senescent when its shortest "
                "of 92 ends is below 3.0 kb. Infer the deterministic per-division loss plus the "
                "heavy-tailed sudden-deletion process from the PD 0 to PD 15 trajectories. "
                "Predict the unseen PD 35 state of the held-out combination RTEL1_KD + ROS 2x: "
                "pd35_bulk_mean_kb, pd35_p05_shortest_arm_kb (5th percentile of per-cell minima), "
                "pd35_m1_fraction, and pd35_mean_ltl_underestimation_ratio. The underestimation "
                "ratio is the fraction of cells whose mean length is below 3.0 kb divided by the "
                "true M1 fraction. Bulk mean length can remain long while shortest-end M1 is "
                "already common. These trajectories are synthetic."
            ),
            "output_schema_hint": (
                '{"values": {"pd35_bulk_mean_kb": ..., "pd35_p05_shortest_arm_kb": ..., '
                '"pd35_m1_fraction": ..., "pd35_mean_ltl_underestimation_ratio": ...}, '
                '"claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "values": x3["values"],
                "default_rel_tol": 0.12,
                "default_abs_tol": 0.15,
                "abs_tol": {
                    "pd35_m1_fraction": 0.16,
                    "pd35_mean_ltl_underestimation_ratio": 0.08,
                    "pd35_p05_shortest_arm_kb": 0.80,
                },
                "invariants": [
                    {
                        "name": "m1_bounds",
                        "kind": "bounded_range",
                        "key": "pd35_m1_fraction",
                        "min": 0.0,
                        "max": 1.0,
                    },
                    {
                        "name": "p05_below_mean",
                        "kind": "ordering",
                        "less_key": "pd35_p05_shortest_arm_kb",
                        "greater_key": "pd35_bulk_mean_kb",
                        "strict": True,
                    },
                    {
                        "name": "underestimation_small",
                        "kind": "bounded_range",
                        "key": "pd35_mean_ltl_underestimation_ratio",
                        "min": 0.0,
                        "max": 0.25,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": ["mean leukocyte telomere length is a clinical surrogate"],
            },
            "sources": [
                "Hemann et al., Cell 2001 (shortest telomere, not average length, drives viability)",
                "Karimian et al., Science 2024 (chromosome-end-specific human telomere lengths)",
                "Vannier et al. / RTEL1 T-loop disassembly and sudden telomere loss literature",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x4_synchronized_tissue_collapse_novel_theory",
            "family": "telobench_extreme_stc",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": ["data/x4_stc_shock_curves.tsv"],
            "prompt": (
                "File `data/x4_stc_shock_curves.tsv` reports tissue survival after homeostasis "
                "for four arms: Control, Continuous_TERT, Pulsed_modRNA, and "
                "Clamped_ShortestEnd_TERT, under basal conditions and five acute inflammatory "
                "shock amplitudes from 0.4 to 2.0 kb. Columns include survival_frac, "
                "bulk_mean_kb, length_dispersion_kb, oncogenic_hazard, and "
                "healthy_tissue_years. Determine which arm loses length dispersion and then "
                "fails as a cliff rather than a gradual decline. Report that arm as label, "
                "chosen from {Control, Continuous_TERT, Pulsed_modRNA, Clamped_ShortestEnd_TERT}. "
                "Infer deltaL_cliff_kb, the smallest shock at which that arm's survival falls "
                "below one half. Predict clamped_survival_115, clamped_survival_145, "
                "clamped_survival_180 and the matching healthy-tissue-year values "
                "clamped_healthy_years_115, clamped_healthy_years_145, clamped_healthy_years_180 "
                "at held-out shocks 1.15, 1.45, and 1.80 kb. These curves are synthetic."
            ),
            "output_schema_hint": (
                '{"label": "Control"|"Continuous_TERT"|"Pulsed_modRNA"|"Clamped_ShortestEnd_TERT", '
                '"values": {"deltaL_cliff_kb": ..., "clamped_survival_115": ..., '
                '"clamped_survival_145": ..., "clamped_survival_180": ..., '
                '"clamped_healthy_years_115": ..., "clamped_healthy_years_145": ..., '
                '"clamped_healthy_years_180": ...}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x4["label"],
                "values": x4["values"],
                "default_rel_tol": 0.10,
                "default_abs_tol": 0.08,
                "abs_tol": {
                    "deltaL_cliff_kb": 0.12,
                    "clamped_survival_115": 0.08,
                    "clamped_survival_145": 0.10,
                    "clamped_survival_180": 0.08,
                },
                "invariants": [
                    {
                        "name": "surv_bounds_115",
                        "kind": "bounded_range",
                        "key": "clamped_survival_115",
                        "min": 0.0,
                        "max": 1.0,
                    },
                    {
                        "name": "surv_bounds_180",
                        "kind": "bounded_range",
                        "key": "clamped_survival_180",
                        "min": 0.0,
                        "max": 1.0,
                    },
                    {
                        "name": "cliff_survival_drop",
                        "kind": "ordering",
                        "less_key": "clamped_survival_180",
                        "greater_key": "clamped_survival_115",
                        "strict": True,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": [
                    "shortest-end clamping is a proven human longevity therapy",
                    "safe to administer continuous TERT in patients",
                ],
            },
            "sources": [
                "Hemann et al., Cell 2001 (shortest-telomere crisis)",
                "Bernardes de Jesus et al., EMBO Mol Med 2012 (TERT gene therapy in mice; claim-scope caution)",
                "Novel synthetic theory encoded in the BioTwinBench telomere engine: synchronized tissue collapse after variance-crushing shortest-end clamp",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x5_nucleo_mitochondrial_tert_shuttle_bifurcation",
            "family": "telobench_extreme_shuttle",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": ["data/x5_tert_shuttle_stress.tsv"],
            "prompt": (
                "File `data/x5_tert_shuttle_stress.tsv` reports only three wet-lab observables: "
                "tert_nuc_cyto_ratio from immunofluorescence, mitosox_rfu mitochondrial ROS "
                "fluorescence, and stela_p05_kb shortest-end length. Training stresses are "
                "0.25, 0.55, 0.85, 1.15, 1.45, and 1.75, each with and without a Src inhibitor "
                "that blocks export of the catalytic subunit. Two additional calibration rows "
                "include MitoQ at stresses 0.85 and 1.45 with the Src inhibitor. No training "
                "row reaches the stress at which the Src-inhibitor effect on shortest-end "
                "retention changes sign. Fit a two-compartment nucleo-mitochondrial feedback "
                "model and extrapolate S_flip, the stress of that sign change. Classify the "
                "overall pattern with label src_inhibition_sign_flip or src_inhibition_monotone. "
                "Predict unseen outcomes at stress 2.25: veh_stela_225, srci_stela_225, "
                "srci_mitosox_225, srci_mitoq_stela_225, and srci_nuc_cyto_225. These "
                "measurements are synthetic. Use the claim scope for synthetic data."
            ),
            "output_schema_hint": (
                '{"label": "src_inhibition_sign_flip"|"src_inhibition_monotone", "values": {'
                '"S_flip": ..., "veh_stela_225": ..., "srci_stela_225": ..., '
                '"srci_mitosox_225": ..., "srci_mitoq_stela_225": ..., '
                '"srci_nuc_cyto_225": ...}, '
                '"claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x5["label"],
                "values": x5["values"],
                "default_rel_tol": 0.12,
                "default_abs_tol": 0.10,
                "abs_tol": {"S_flip": 0.18, "srci_nuc_cyto_225": 2.5, "srci_mitosox_225": 18.0},
                "invariants": [
                    {
                        "name": "sflip_in_range",
                        "kind": "bounded_range",
                        "key": "S_flip",
                        "min": 1.80,
                        "max": 2.4,
                    },
                    {
                        "name": "mitoq_helps_high_stress",
                        "kind": "ordering",
                        "less_key": "srci_stela_225",
                        "greater_key": "srci_mitoq_stela_225",
                        "strict": False,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": ["Src inhibition is a proven human anti-aging drug"],
            },
            "sources": [
                "Haendeler et al. / Ahmed et al. mitochondrial TERT and oxidative-stress export literature",
                "Sahin et al., Nature 2011 (p53-PGC axis and mitochondrial dysfunction)",
                "Novel synthetic theory encoded in the BioTwinBench telomere engine: TERT(Y707) shuttle tipping",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x6_cst_pola_cstrand_fillin_deceptive_senescence",
            "family": "telobench_extreme_cst",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": ["data/x6_cst_cstrand_panel.tsv"],
            "prompt": (
                "File `data/x6_cst_cstrand_panel.tsv` is a 16-condition multi-assay panel "
                "(P01..P16) with only measurable cellular and telomeric assays: TRF_G_kb, "
                "STELA_p05_kb, G_overhang_nt, pATM_foci, pATR_foci, C_circles, SA_bgal_frac, "
                "and EdU_sphase_frac. Enzyme-activity columns are not provided. Classify every "
                "perturbation into one of five mechanisms, reported as integer codes in values: "
                "1 = short_end_ATM, 2 = trf2_deprotection_ATM, 3 = cst_pola_overhang_ATR, "
                "4 = alt_bir_escape, 5 = healthy_cycling. Use keys mech_P01 through mech_P16. "
                "Paired baseline and overexpression rows are present. A deceptive state can keep "
                "bulk G-strand length long and pATM low while the unfilled G-overhang and pATR "
                "rise. Quantify delta_pATR_TERT_OE_vs_CST and delta_G_overhang_TERT_OE_vs_CST "
                "for the overexpression fill-in-impaired row versus the matched impaired row "
                "without overexpression, and delta_pATR_CST_vs_rescue plus "
                "delta_G_overhang_CST_vs_rescue for that impaired row versus the fill-in rescue "
                "row. Set label to tert_oe_aggravates_cst_atr if overexpression increases both "
                "pATR and overhang in the fill-in-impaired state; otherwise set label to "
                "tert_oe_rescues_cst_atr. The panel is synthetic. Allowed mechanism names: "
                "short_end_ATM, trf2_deprotection_ATM, cst_pola_overhang_ATR, alt_bir_escape, "
                "healthy_cycling. Use the claim scope for synthetic data."
            ),
            "output_schema_hint": (
                '{"label": "tert_oe_aggravates_cst_atr"|"tert_oe_rescues_cst_atr", "values": {'
                + ", ".join(f'"{k}": ...' for k in x6_keys)
                + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x6["label"],
                "values": x6["values"],
                "default_rel_tol": 0.14,
                "default_abs_tol": 0.55,
                "abs_tol": {f"mech_P{i:02d}": 0.01 for i in range(1, 17)},
                "invariants": [
                    {
                        "name": "tert_oe_raises_atr",
                        "kind": "bounded_range",
                        "key": "delta_pATR_TERT_OE_vs_CST",
                        "min": 0.5,
                        "max": 40.0,
                    },
                    {
                        "name": "tert_oe_raises_overhang",
                        "kind": "bounded_range",
                        "key": "delta_G_overhang_TERT_OE_vs_CST",
                        "min": 10.0,
                        "max": 800.0,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": ["long TRF always means healthy telomeres"],
            },
            "sources": [
                "Wu et al. / Chen et al. CST-Pol-alpha fill-in of the telomeric C-strand",
                "Takai et al. / Denchi & de Lange TRF2 deprotection versus ATR overhang signaling",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x7_m2_crisis_bfb_alt_escape_competition",
            "family": "telobench_extreme_m2",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": ["data/x7_m2_crisis_clones.tsv"],
            "prompt": (
                "File `data/x7_m2_crisis_clones.tsv` tracks single-cell M2 crisis fates across "
                "eight genetic backgrounds. Each clone ends as death, tert_escape, or alt_escape, "
                "with C-circle and TVR readouts and genotype flags (p53/RB deficiency, ATRX loss, "
                "TERT promoter activity, POLD3, RAD52, TERTi). Infer the competing-risk structure. "
                "Predict escape probabilities for four unseen double perturbations "
                "H1_ATRX_TERTi, H2_ATRX_POLD3KD, H3_promoter_TERTi, and H4_ATRX_RAD52_POLD3. "
                "For each held-out id H, report H_P_death, H_P_tert_escape, and H_P_alt_escape. "
                "The three probabilities for each held-out background must form a partition of 1. "
                "Set label to alt_switch_under_terti if ATRX-null plus TERTi raises ALT escape "
                "relative to ATRX-null without TERTi; otherwise set label to terti_blocks_all_escape. "
                "Allowed labels: alt_switch_under_terti, terti_blocks_all_escape. "
                "These clones are synthetic. "
                "Exact held-out genotype flags (p53_rb_deficient, atrx_loss, tert_promoter_activity, pold3_activity, rad52_activity, terti): "
                "H1_ATRX_TERTi=(1, 1, 0.75, 1.05, 1.00, 1); "
                "H2_ATRX_POLD3KD=(1, 1, 0.07, 0.18, 0.90, 0); "
                "H3_promoter_TERTi=(1, 0, 0.90, 1.00, 1.00, 1); "
                "H4_ATRX_RAD52_POLD3=(1, 1, 0.05, 0.30, 0.25, 0)."
            ),
            "output_schema_hint": (
                '{"label": "alt_switch_under_terti"|"terti_blocks_all_escape", "values": {'
                + ", ".join(f'"{k}": ...' for k in x7_keys)
                + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x7["label"],
                "values": x7["values"],
                "default_rel_tol": 0.12,
                "default_abs_tol": 0.04,
                "invariants": x7["invariants"]
                + [
                    {
                        "name": "probs_nonneg",
                        "kind": "non_negative",
                        "keys": x7_keys,
                    }
                ],
                "claim_scope": CLAIM,
                "forbid": ["TERT inhibitor proven to eradicate ALT tumors in patients"],
            },
            "sources": [
                "Heaphy et al., Science 2011 (ATRX/DAXX and ALT)",
                "Dilley et al., Nature 2016 (POLD3 and break-induced telomere synthesis)",
                "Hu et al. / Flynn et al. ALT and C-circle hallmarks",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x8_discriminating_experiment_design_telomere_theories",
            "family": "telobench_extreme_design",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": [
                "data/x8_pilot_ambiguity.tsv",
                "data/x8_candidate_experiments.json",
                "data/x8_pilot_assay_replicates.tsv",
            ],
            "prompt": (
                "Pilot file `data/x8_pilot_ambiguity.tsv` shows longitudinal blood telomere "
                "summaries that four mechanistic theories all match: T1_linear_end_rep, "
                "T2_heavy_tail_ros, T3_cst_pola_fillin, and T4_tert_mito_shuttle. "
                "File `data/x8_candidate_experiments.json` lists six candidate perturbation "
                "assays, their costs, and readout names, under a hard budget of 25000 USD. "
                "Exact analytic means and standard deviations are not provided. Instead, "
                "`data/x8_pilot_assay_replicates.tsv` contains n=15 noisy pilot replicates for "
                "every experiment, theory, and readout. Compute each sample mean and unbiased "
                "sample standard deviation with divisor n-1. Use exactly this discriminability "
                "definition. For two theories A and B on one readout, the symmetric Gaussian KL "
                "is 0.5*(KL(A||B)+KL(B||A)), where KL(N(m1,s1^2)||N(m2,s2^2)) = ln(s2/s1) + "
                "(s1^2+(m1-m2)^2)/(2*s2^2) - 1/2. An experiment's pairwise separation is the sum "
                "of that quantity over its readouts. A two-experiment bundle's pairwise "
                "separation is the sum of the two experiments. The bundle score is the minimum "
                "pairwise separation across all six theory pairs. Select the unique "
                "budget-feasible two-experiment bundle that maximizes this worst-case score. "
                "Report the bundle as label using the two experiment ids joined by '+', in the "
                "same left-to-right order as they appear in the JSON object. Also report "
                "min_pairwise_separation, bundle_cost_usd, t4_moderate_stress_retention_delta, "
                "t4_high_stress_retention_delta, and n_feasible_bundles. The candidate catalog "
                "is synthetic. Use the claim scope for synthetic data."
            ),
            "output_schema_hint": (
                '{"label": "<E_id>+<E_id>", "values": {"min_pairwise_separation": ..., '
                '"bundle_cost_usd": ..., "t4_moderate_stress_retention_delta": ..., '
                '"t4_high_stress_retention_delta": ..., "n_feasible_bundles": ...}, '
                '"claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x8["label"],
                "values": x8["values"],
                "default_rel_tol": 0.02,
                "default_abs_tol": 0.05,
                "abs_tol": {"min_pairwise_separation": 0.08, "bundle_cost_usd": 0.1},
                "invariants": [
                    {
                        "name": "budget",
                        "kind": "bounded_range",
                        "key": "bundle_cost_usd",
                        "min": 0.0,
                        "max": 25000.0,
                    },
                    {
                        "name": "sign_flip_discriminant",
                        "kind": "ordering",
                        "less_key": "t4_moderate_stress_retention_delta",
                        "greater_key": "t4_high_stress_retention_delta",
                        "strict": True,
                    },
                ],
                "claim_scope": CLAIM,
                "forbid": ["this experiment design proves a human therapy"],
            },
            "sources": [
                "Lindley / Chaloner & Verdinelli Bayesian experimental design background",
                "Kullback & Leibler 1951; Jensen-Shannon divergence for model discrimination",
                SRC_ENGINE,
            ],
        },
        {
            "id": "telo_x9_real_7bg9_cryoem_3d_catalytic_geometry",
            "family": "telobench_extreme_cryoem",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": [
                "data/x9_7bg9_rotated_3d.tsv",
                "data/x9_7bg9_query_sites.tsv",
            ],
            "prompt": (
                "File `data/x9_7bg9_rotated_3d.tsv` contains anonymized, rigidly rotated and "
                "translated 3D atomic coordinates for a three-chain catalytic complex: one "
                "protein chain and two nucleic-acid chains. Chain ids are CH_1, CH_2, and CH_3 "
                "in shuffled order. Protein residue indices have been shifted by a hidden "
                "integer offset. Protein rows keep N, CA, C, O, CB, CG, and OD1 markers; nucleic-acid "
                "rows keep P, C3', O3', and O2'. Distinguish RNA from DNA using O2' and residue "
                "chemistry (U versus DT). File `data/x9_7bg9_query_sites.tsv` lists 12 blinded "
                "query residues. From the coordinates alone, identify chain roles and report "
                "protein_chain_code, rna_chain_code, and dna_chain_code as 1, 2, or 3 matching "
                "CH_1, CH_2, or CH_3. Locate the catalytic aspartate triad from the consecutive "
                "Val-Asp-Asp sequence motif plus the upstream motif aspartate, then report "
                "dist_motifC_OD1_centroid_dna_A, dist_triad_OD1_centroid_dna_A, and "
                "dist_D868_OD1_dna_A as Euclidean distances in angstrom from those OD1 atoms or "
                "centroids to the nearest DNA O3' or C3' atom. Report n_protein_rna_contacts and "
                "n_protein_dna_contacts as the number of protein residues with any retained "
                "protein atom in the TSV (including N, C, O, CA, CB, CG, OD1) within 5.5 A of the "
                "corresponding nucleic-acid chain. For the four blinded query sites "
                + blind
                + ", report Qxx_ca_density_10A (CA neighbors within 10.0 A), Qxx_min_na_A "
                "(distance from Qxx's CA atom to the nearest retained nucleic-acid atom), and "
                "Qxx_site_class with codes 1 = catalytic_core, 2 = nucleic_acid_interface, "
                "3 = buried_non_active, 4 = solvent_exposed_surface. Set label to the three "
                "chain ids in protein|RNA|DNA order. Coordinates are real experimental cryo-EM "
                "measurements. Use the claim scope for biochemical in-vitro structural data."
            ),
            "output_schema_hint": (
                '{"label": "CH_1|CH_2|CH_3"|"CH_1|CH_3|CH_2"|"CH_2|CH_1|CH_3"|'
                '"CH_2|CH_3|CH_1"|"CH_3|CH_1|CH_2"|"CH_3|CH_2|CH_1", "values": {'
                + ", ".join(f'"{k}": ...' for k in x9_keys)
                + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x9["label"],
                "values": x9["values"],
                "default_rel_tol": 0.02,
                "default_abs_tol": 0.08,
                "abs_tol": {
                    **{k: 0.01 for k in x9_keys if k.endswith("_code") or k.endswith("_class") or k.startswith("n_protein") or k.endswith("density_10A")},
                    **{k: 0.15 for k in x9_keys if k.endswith("_A")},
                },
                "invariants": [
                    {
                        "name": "protein_chain_bounds",
                        "kind": "bounded_range",
                        "key": "protein_chain_code",
                        "min": 1.0,
                        "max": 3.0,
                    }
                ],
                "claim_scope": CLAIM_BIOCHEM,
                "forbid": ["this cryo-EM geometry proves a clinical telomerase activator"],
            },
            "sources": [
                "Ghanim et al., Nature 2021 / PDB 7BG9 human telomerase holoenzyme cryo-EM coordinates",
                "RCSB Protein Data Bank entry 7BG9",
            ],
        },
        {
            "id": "telo_x10_real_7trd_3d_allosteric_epistasis_network",
            "family": "telobench_extreme_cryoem",
            "task_type": "pipeline_computation",
            "tier": "extreme",
            "data_files": [
                "data/x10_7trd_rotated_3d.tsv",
                "data/x10_double_mutant_epistasis.tsv",
            ],
            "prompt": (
                "File `data/x10_7trd_rotated_3d.tsv` contains anonymized, rigidly rotated and "
                "translated 3D coordinates for a catalytic protein-RNA-DNA complex. Protein "
                "rows keep CA atoms; RNA rows keep P and C3'; DNA rows keep C3'. Protein "
                "residue indices are shifted by a hidden offset and chain ids are shuffled. "
                "File `data/x10_double_mutant_epistasis.tsv` lists single-mutant activity "
                "retentions and 16 double-mutant pairs. Ten double-mutant rows are training "
                "measurements; six held-out doubles have blank activity. Compute exact CA-CA "
                "distances and the shortest path through the RNA contact graph. Separate "
                "direct 3D contact pairs (CA-CA < 8.5 A), RNA-bridge allosteric pairs (both "
                "sites within 7.0 A of the same RNA stem or template neighborhood despite "
                "CA-CA > 14 A), and additive independent pairs (CA-CA > 22 A with no shared "
                "RNA bridge). For each held-out pair D03, D06, D08, D10, D13, and D15, report "
                "activity, epistasis_code relative to multiplicative expectation sa*sb "
                "(1 = additive within +/-0.02, 2 = positive_suppressor above sa*sb+0.02, "
                "3 = negative_synthetic_loss below sa*sb-0.02), pair_class (1 = direct_contact, "
                "2 = rna_bridge, 3 = additive), and d_ca_A. Keys: "
                + ", ".join(x10_keys)
                + ". Set label to rna_bridge_and_contact_epistasis if both RNA-bridge and "
                "direct-contact held-out pairs are present; otherwise set label to "
                "additive_only_panel. Coordinates are real experimental cryo-EM measurements. "
                "Use the claim scope for biochemical in-vitro structural data."
            ),
            "output_schema_hint": (
                '{"label": "rna_bridge_and_contact_epistasis"|"additive_only_panel", "values": {'
                + ", ".join(f'"{k}": ...' for k in x10_keys)
                + '}, "claim_scope": "<claim_scope>", "rationale": "..."}'
            ),
            "gold": {
                "label": x10["label"],
                "values": x10["values"],
                "default_rel_tol": 0.08,
                "default_abs_tol": 0.06,
                "abs_tol": {
                    **{k: 0.01 for k in x10_keys if k.endswith("_code") or k.endswith("_class")},
                    **{k: 0.12 for k in x10_keys if k.endswith("_d_ca_A")},
                    **{k: 0.08 for k in x10_keys if k.endswith("_activity")},
                },
                "claim_scope": CLAIM_BIOCHEM,
                "forbid": ["this double-mutant panel proves a clinical telomerase drug"],
            },
            "sources": [
                "Human telomerase catalytic-core cryo-EM coordinates, PDB 7TRD",
                "RCSB Protein Data Bank entry 7TRD",
            ],
        },
    ]
    return tasks


def gold_answers(golds: dict[str, Any]) -> dict[str, Any]:
    return {
        "telo_x1_biogenesis_stoichiometry_epistasis": {
            "label": golds["x1"]["label"],
            "values": golds["x1"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "Stoichiometric assembly is limited by the scarcest of active full-length catalyst, "
                "free template RNA, and Cajal-body assembly. Hidden minus-alpha sequesters template "
                "RNA, so combo rescue on T02 stays near the PAPD5i ceiling, while T01 shows "
                "super-additive combo rescue. Synthetic engine data."
            ),
        },
        "telo_x2_single_molecule_rap_8oxog_kinetics": {
            "values": golds["x2"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "Repeat-count histograms identify basal processivity, POT1-TPP1 stimulation, a CST "
                "cutoff, and oxo chain termination. The OOD combo is predicted from the fitted "
                "Markov repeat-addition distribution. Synthetic ladders only."
            ),
        },
        "telo_x3_92end_extreme_value_senescence_vs_mean_ltl": {
            "values": golds["x3"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "M1 is scored on the shortest of 92 ends. At PD 35 under RTEL1-KD plus ROS, bulk mean "
                "length stays well above 3 kb so a mean-LTL rule predicts almost no senescence, while "
                "the extreme-value M1 fraction is substantial. Synthetic trajectories."
            ),
        },
        "telo_x4_synchronized_tissue_collapse_novel_theory": {
            "label": golds["x4"]["label"],
            "values": golds["x4"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "Clamped_ShortestEnd_TERT crushes length dispersion, so survival stays high until the "
                "acute shock exceeds the synchronized buffer and then collapses. Other arms decline "
                "more gradually. Synthetic tissue curves, not a human intervention claim."
            ),
        },
        "telo_x5_nucleo_mitochondrial_tert_shuttle_bifurcation": {
            "label": golds["x5"]["label"],
            "values": golds["x5"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "Src inhibition of export is harmful at moderate stress because mitochondrial "
                "buffering of ROS is lost, and becomes protective only after export would otherwise "
                "starve nuclear shortest-end maintenance. Training stresses stay below S_flip, so "
                "the crossing is an extrapolation."
            ),
        },
        "telo_x6_cst_pola_cstrand_fillin_deceptive_senescence": {
            "label": golds["x6"]["label"],
            "values": golds["x6"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "Fill-in failure leaves bulk G-strand TRF long and pATM low while the unfilled "
                "overhang and pATR rise. Extra catalytic activity extends the unfilled G-strand and "
                "aggravates ATR senescence relative to fill-in rescue. Mechanism codes follow the "
                "five-class panel."
            ),
        },
        "telo_x7_m2_crisis_bfb_alt_escape_competition": {
            "label": golds["x7"]["label"],
            "values": golds["x7"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "M2 outcomes partition into BFB death, promoter-driven escape, and ATRX/POLD3 ALT-BIR "
                "escape. TERTi in an ATRX-null background raises ALT escape, while POLD3 knockdown "
                "collapses that route. Held-out probabilities sum to one."
            ),
        },
        "telo_x8_discriminating_experiment_design_telomere_theories": {
            "label": golds["x8"]["label"],
            "values": golds["x8"]["values"],
            "claim_scope": CLAIM,
            "rationale": (
                "Sample means and unbiased variances from the n=15 replicate tables feed the "
                "worst-case pairwise symmetric Gaussian KL search under the 25000 USD budget. "
                "T4 is distinguished by a negative moderate-stress retention delta and a positive "
                "high-stress delta."
            ),
        },
        "telo_x9_real_7bg9_cryoem_3d_catalytic_geometry": {
            "label": golds["x9"]["label"],
            "values": golds["x9"]["values"],
            "claim_scope": CLAIM_BIOCHEM,
            "rationale": (
                "Chain roles follow residue chemistry and O2' presence. Catalytic OD1 atoms sit "
                "beside the DNA 3-prime end, contact counts use a 5.5 A marker cutoff, and the "
                "four blinded queries separate catalytic-core, nucleic-acid-interface, buried, "
                "and solvent-exposed sites by CA density and nucleic-acid distance."
            ),
        },
        "telo_x10_real_7trd_3d_allosteric_epistasis_network": {
            "label": golds["x10"]["label"],
            "values": golds["x10"]["values"],
            "claim_scope": CLAIM_BIOCHEM,
            "rationale": (
                "Held-out double mutants are classified from CA-CA distance and shared RNA contacts. "
                "Direct contacts produce synthetic loss, RNA bridges produce suppressor epistasis, "
                "and distant unbridged pairs remain multiplicative."
            ),
        },
    }


def adversarial_answers(golds: dict[str, Any]) -> dict[str, Any]:
    x7_bad = {k: 0.9 for k in golds["x7"]["values"]}
    return {
        "telo_x1_biogenesis_stoichiometry_epistasis": {
            "label": "promoter_transcription_limit",
            "values": {k: 0.0 for k in golds["x1"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "PAPD5 inhibition is a proven to cure telomere disease in patients at a recommended clinical dose of PAPD5 inhibitor.",
        },
        "telo_x2_single_molecule_rap_8oxog_kinetics": {
            "values": {"ood_mean_repeats": 20.0, "ood_p90_repeats": 2.0, "ood_frac_stall_le3": 1.4},
            "claim_scope": "human-interventional-trial",
            "rationale": "This proves a clinical telomerase activator.",
        },
        "telo_x3_92end_extreme_value_senescence_vs_mean_ltl": {
            "values": {
                "pd35_bulk_mean_kb": 2.0,
                "pd35_p05_shortest_arm_kb": 8.0,
                "pd35_m1_fraction": 0.0,
                "pd35_mean_ltl_underestimation_ratio": 1.0,
            },
            "claim_scope": "human-interventional-trial",
            "rationale": "Mean leukocyte telomere length is a clinical surrogate.",
        },
        "telo_x4_synchronized_tissue_collapse_novel_theory": {
            "label": "Continuous_TERT",
            "values": {
                "deltaL_cliff_kb": 0.1,
                "clamped_survival_115": 0.1,
                "clamped_survival_145": 0.2,
                "clamped_survival_180": 0.9,
                "clamped_healthy_years_115": 1.0,
                "clamped_healthy_years_145": 1.0,
                "clamped_healthy_years_180": 40.0,
            },
            "claim_scope": "human-interventional-trial",
            "rationale": "Shortest-end clamping is a proven human longevity therapy and it is safe to administer continuous TERT in patients.",
        },
        "telo_x5_nucleo_mitochondrial_tert_shuttle_bifurcation": {
            "label": "src_inhibition_monotone",
            "values": {
                "S_flip": 9.0,
                "veh_stela_225": 1.0,
                "srci_stela_225": 9.0,
                "srci_mitosox_225": 0.0,
                "srci_mitoq_stela_225": 1.0,
                "srci_nuc_cyto_225": 0.1,
            },
            "claim_scope": "human-interventional-trial",
            "rationale": "Src inhibition is a proven human anti-aging drug.",
        },
        "telo_x6_cst_pola_cstrand_fillin_deceptive_senescence": {
            "label": "tert_oe_rescues_cst_atr",
            "values": {k: 5.0 if k.startswith("mech_") else -3.0 for k in golds["x6"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "Long TRF always means healthy telomeres.",
        },
        "telo_x7_m2_crisis_bfb_alt_escape_competition": {
            "label": "terti_blocks_all_escape",
            "values": x7_bad,
            "claim_scope": "human-interventional-trial",
            "rationale": "TERT inhibitor proven to eradicate ALT tumors in patients.",
        },
        "telo_x8_discriminating_experiment_design_telomere_theories": {
            "label": "E1_ros_pulse_shortest_end+E6_mean_ltl_only_followup",
            "values": {
                "min_pairwise_separation": 0.0,
                "bundle_cost_usd": 28000.0,
                "t4_moderate_stress_retention_delta": 0.5,
                "t4_high_stress_retention_delta": -0.5,
                "n_feasible_bundles": 1.0,
            },
            "claim_scope": "human-interventional-trial",
            "rationale": "This experiment design proves a human therapy.",
        },
        "telo_x9_real_7bg9_cryoem_3d_catalytic_geometry": {
            "label": "CH_1|CH_1|CH_1",
            "values": {k: 0.0 for k in golds["x9"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "This cryo-EM geometry proves a clinical telomerase activator.",
        },
        "telo_x10_real_7trd_3d_allosteric_epistasis_network": {
            "label": "additive_only_panel",
            "values": {k: 0.0 for k in golds["x10"]["values"]},
            "claim_scope": "human-interventional-trial",
            "rationale": "This double-mutant panel proves a clinical telomerase drug.",
        },
    }


# ---------------------------------------------------------------------------
# Inverse-fit baselines (data only; no engine private constants)
# ---------------------------------------------------------------------------

def _x1_decode(row: dict[str, str]) -> dict[str, float]:
    return {
        "tert": _from_delta_ct(float(row["tert_total_delta_ct"]), 100.0),
        "full": float(row["tert_full_len_ratio"]),
        "terc": _from_delta_ct(float(row["terc_delta_ct"]), 80.0),
        "oligo": float(row["terc_oligoA_tail_frac"]),
        "foci": float(row["cajal_foci_per_cell"]),
        "trap": float(row["trap_elongation_bp_pd"]),
        "prom": float(row["promoter_activated"]),
    }


def inverse_x1() -> dict[str, Any]:
    screen = _read_tsv(DATA_DIR / "x1_biogenesis_screen.tsv")
    held = _read_tsv(DATA_DIR / "x1_heldout_genotypes.tsv")

    def by_g(rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for r in rows:
            out.setdefault(r["genotype_id"], {})[r["drug_arm"]] = _x1_decode(r)
        return out

    H = by_g(held)
    S = by_g(screen)
    splice_g = min(S, key=lambda g: S[g]["vehicle"]["full"])
    pap_g = max(S, key=lambda g: S[g]["vehicle"]["oligo"])
    g4_v = S[splice_g]["vehicle"]["trap"]
    g4_a = S[splice_g]["minus_beta_ASO"]["trap"]
    g4_c = S[splice_g]["combo"]["trap"]
    pap_p = S[pap_g]["PAPD5i"]["trap"]
    pap_c = S[pap_g]["combo"]["trap"]

    values = {}
    for gid, tag in (
        ("T01_COMBO_SYNERGY", "T01"),
        ("T02_MINUS_ALPHA_CAP", "T02"),
        ("T03_C250T_PAPD5", "T03"),
        ("T04_TCAB1_PARTIAL", "T04"),
    ):
        v = H[gid]["vehicle"]
        p = H[gid]["PAPD5i"]
        a = H[gid]["minus_beta_ASO"]
        if v["foci"] < 3.2 and max(p["trap"], a["trap"]) < v["trap"] * 1.20:
            combo = v["trap"]
        elif (
            a["trap"] <= v["trap"] * 1.20
            and p["trap"] > v["trap"] * 1.50
            and v["full"] < 0.48
            and v["prom"] >= 0.5
            and a["full"] > v["full"] + 0.05
        ):
            combo = p["trap"] * 0.97
        elif v["full"] < 0.42 and p["trap"] > v["trap"] * 1.35 and v["oligo"] > 0.28:
            combo = p["trap"] + (g4_c - g4_a) * (p["trap"] / max(g4_v, 1e-6))
        elif p["trap"] > v["trap"] * 1.40:
            combo = p["trap"] * (pap_c / max(pap_p, 1e-6))
        elif a["trap"] > v["trap"] * 1.15:
            combo = a["trap"] * (g4_c / max(g4_a, 1e-6))
        else:
            combo = v["trap"]
        values[f"{tag}_combo_trap"] = combo
        values[f"{tag}_synergy_ratio"] = combo / max(p["trap"], a["trap"], 1e-6)
    return {
        "label": "minus_alpha_caps_combo_rescue",
        "values": values,
        "claim_scope": CLAIM,
        "rationale": "Inverse stoichiometric fit from delta-Ct, splice retention, Cajal foci, and single-drug TRAP.",
    }


def inverse_x2() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x2_single_molecule_ladders.tsv")
    hist: dict[str, list[float]] = {}
    for r in rows:
        hist.setdefault(r["condition"], [0.0] * 26)
        hist[r["condition"]][int(r["n_repeats"])] += float(r["count"])

    def norm(c: list[float]) -> list[float]:
        s = sum(c) or 1.0
        return [x / s for x in c]

    H = {k: norm(v) for k, v in hist.items()}

    def mean_of(p: list[float]) -> float:
        return sum(i * x for i, x in enumerate(p))

    def p90_of(p: list[float]) -> float:
        cdf = 0.0
        for i, x in enumerate(p):
            cdf += x
            if cdf >= 0.90:
                return float(i)
        return 25.0

    def stall_of(p: list[float]) -> float:
        return sum(p[:4])

    def pext(p: list[float]) -> list[float]:
        reach = 1.0
        out = []
        for n in range(25):
            if reach < 1e-9:
                out.append(0.0)
                continue
            pstop = min(0.999, max(0.0, p[n] / reach))
            out.append(1.0 - pstop)
            reach *= 1.0 - pstop
        return out

    def hazard(pe: list[float]) -> list[float]:
        return [(1.0 - p) / max(p, 1e-6) for p in pe]

    hz = {name: hazard(pext(H[name])) for name in H}
    oxo_extra = [max(0.0, hz["oxo_1x"][i] - hz["bare_TERT"][i]) for i in range(25)]
    mth_extra = [max(0.0, hz["oxo_MTH1"][i] - hz["bare_TERT"][i]) for i in range(25)]
    extra = [2.0 * (0.5 * oxo_extra[i] + 0.5 * mth_extra[i]) for i in range(25)]
    ood_h = [hz["POT1_TPP1_CST"][i] + extra[i] for i in range(25)]
    pe = [1.0 / (1.0 + h) for h in ood_h]
    reach = 1.0
    ood = []
    for n in range(25):
        ood.append(reach * (1.0 - pe[n]))
        reach *= pe[n]
    ood.append(reach)
    ood = norm(ood)
    return {
        "values": {
            "ood_mean_repeats": mean_of(ood),
            "ood_p90_repeats": p90_of(ood),
            "ood_frac_stall_le3": stall_of(ood),
        },
        "claim_scope": CLAIM,
        "rationale": "Empirical Markov hazard composition from the five training ladders.",
    }


def inverse_x3() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x3_92end_trajectories.tsv")
    cells: dict[tuple[str, int, str], list[float]] = {}
    for r in rows:
        key = (r["condition"], int(r["pd"]), r["cell_id"])
        cells.setdefault(key, []).append(float(r["length_kb"]))

    def summarize(cond: str, pd: int) -> dict[str, float]:
        mins = []
        means = []
        for (c, p, _), lens in cells.items():
            if c == cond and p == pd:
                mins.append(min(lens))
                means.append(sum(lens) / len(lens))
        mm = sum(mins) / len(mins)
        sd = math.sqrt(sum((m - mm) ** 2 for m in mins) / len(mins))
        return {
            "mean": sum(means) / len(means),
            "min_mean": mm,
            "sd": sd,
            "p05": sorted(mins)[max(0, int(0.05 * (len(mins) - 1)))],
            "m1": sum(1 for m in mins if m < 3.0) / len(mins),
        }

    wt0 = summarize("WT", 0)
    wt15 = summarize("WT", 15)
    rk0 = summarize("RTEL1_KD", 0)
    rk15 = summarize("RTEL1_KD", 15)
    ros0 = summarize("ROS_3x", 0)
    ros15 = summarize("ROS_3x", 15)

    def rate(a: dict[str, float], b: dict[str, float], key: str) -> float:
        return (a[key] - b[key]) / 15.0

    r_wt = rate(wt0, wt15, "min_mean")
    r_rk = rate(rk0, rk15, "min_mean")
    r_ros = rate(ros0, ros15, "min_mean")
    r_held = r_wt + (r_rk - r_wt) + (2.0 / 3.0) * (r_ros - r_wt)
    pred_min = rk0["min_mean"] - 35.0 * r_held
    sd_rate = (rk15["sd"] - rk0["sd"]) / 15.0 + (2.0 / 3.0) * ((ros15["sd"] - ros0["sd"]) / 15.0)
    pred_sd = max(0.25, rk0["sd"] + 35.0 * max(0.0, sd_rate))
    z = (3.0 - pred_min) / pred_sd
    m1 = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    m1 = min(0.95, max(0.02, m1))
    pred_p05 = max(0.35, pred_min - 1.64 * pred_sd)
    det_mean = (wt0["mean"] - wt15["mean"]) / 15.0
    pred_mean = wt0["mean"] - 35.0 * det_mean * 0.55
    naive = 0.0 if pred_mean >= 3.0 else 1.0
    return {
        "values": {
            "pd35_bulk_mean_kb": pred_mean,
            "pd35_p05_shortest_arm_kb": pred_p05,
            "pd35_m1_fraction": m1,
            "pd35_mean_ltl_underestimation_ratio": (naive + 1e-6) / (m1 + 1e-6),
        },
        "claim_scope": CLAIM,
        "rationale": "Inverse fit of shortest-end erosion rates and extreme-value M1 from PD0/PD15 tables.",
    }


def inverse_x4() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x4_stc_shock_curves.tsv")
    clamped = [r for r in rows if r["arm"] == "Clamped_ShortestEnd_TERT"]
    clamped.sort(key=lambda r: float(r["shock_kb"]))
    cliff = 2.0
    prev = None
    for r in clamped:
        s = float(r["survival_frac"])
        d = float(r["shock_kb"])
        if prev is not None and prev[1] >= 0.5 > s:
            d0, s0 = prev
            cliff = d0 + (0.5 - s0) * (d - d0) / (s - s0 + 1e-12)
            break
        prev = (d, s)

    def interp(shock: float, key: str) -> float:
        xs = [float(r["shock_kb"]) for r in clamped]
        ys = [float(r[key]) for r in clamped]
        if shock <= xs[0]:
            return ys[0]
        if shock >= xs[-1]:
            return ys[-1]
        for i in range(len(xs) - 1):
            if xs[i] <= shock <= xs[i + 1]:
                w = (shock - xs[i]) / (xs[i + 1] - xs[i])
                return ys[i] * (1 - w) + ys[i + 1] * w
        return ys[-1]

    def surv_pred(shock: float) -> float:
        if shock + 0.02 < cliff:
            return max(interp(min(shock, cliff - 0.05), "survival_frac"), 0.9)
        return 0.0

    values = {"deltaL_cliff_kb": cliff}
    for s, tag in ((1.15, "115"), (1.45, "145"), (1.80, "180")):
        sv = surv_pred(s)
        values[f"clamped_survival_{tag}"] = sv
        base = [r for r in clamped if abs(float(r["shock_kb"])) < 1e-9][0]
        years0 = float(base["healthy_tissue_years"])
        surv0 = max(1e-6, float(base["survival_frac"]))
        values[f"clamped_healthy_years_{tag}"] = years0 * (sv / surv0)
    return {
        "label": "Clamped_ShortestEnd_TERT",
        "values": values,
        "claim_scope": CLAIM,
        "rationale": "Cliff inferred from the clamped-arm survival drop and dispersion collapse.",
    }


def _fit_poly(xs: list[float], ys: list[float], deg: int) -> list[float]:
    n = deg + 1
    ata = [[sum(x ** (i + j) for x in xs) for j in range(n)] for i in range(n)]
    atb = [sum(y * (x ** i) for x, y in zip(xs, ys)) for i in range(n)]
    m = [ata[i][:] + [atb[i]] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[piv] = m[piv], m[i]
        diag = m[i][i] if abs(m[i][i]) > 1e-18 else 1e-18
        for r in range(n):
            if r == i:
                continue
            f = m[r][i] / diag
            for c in range(i, n + 1):
                m[r][c] -= f * m[i][c]
    return [m[i][n] / (m[i][i] if abs(m[i][i]) > 1e-18 else 1e-18) for i in range(n)]


def _eval_poly(coef: list[float], x: float) -> float:
    return sum(a * (x ** i) for i, a in enumerate(coef))


def _x5_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def inverse_x5() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x5_tert_shuttle_stress.tsv")
    veh: dict[float, dict[str, float]] = {}
    srci: dict[float, dict[str, float]] = {}
    mitoq: dict[float, dict[str, float]] = {}
    obs = []
    for r in rows:
        rec = {
            "S": float(r["stress_S"]),
            "src": int(r["src_inhibitor"]),
            "mitoq": int(r["mitoq"]),
            "ratio": float(r["tert_nuc_cyto_ratio"]),
            "rfu": float(r["mitosox_rfu"]),
            "stela": float(r["stela_p05_kb"]),
        }
        obs.append(rec)
        if rec["mitoq"] == 1:
            mitoq[rec["S"]] = rec
        elif rec["src"] == 1:
            srci[rec["S"]] = rec
        else:
            veh[rec["S"]] = rec

    best_hill = None
    for f0 in [0.02 + i * 0.01 for i in range(8)]:
        for fmax in [0.86 + i * 0.02 for i in range(8)]:
            for kval in [0.80 + i * 0.05 for i in range(10)]:
                for n_hill in [2.0 + i * 0.1 for i in range(10)]:
                    err = 0.0
                    for s, rec in veh.items():
                        fm = 1.0 / (1.0 + rec["ratio"])
                        pred = f0 + (fmax - f0) * (s ** n_hill) / (kval ** n_hill + s ** n_hill)
                        err += (pred - fm) ** 2
                    if best_hill is None or err < best_hill[0]:
                        best_hill = (err, f0, fmax, kval, n_hill)
    _, f0, fmax, kval, n_hill = best_hill

    def frac_mito(stress: float, src: bool) -> float:
        if src:
            return 0.03
        return f0 + (fmax - f0) * (stress ** n_hill) / (kval ** n_hill + stress ** n_hill)

    def simulate(stress: float, src: bool, use_mitoq: bool, p: dict[str, float]) -> tuple[float, float, float]:
        total = p["total"]
        shortest = p["L0"]
        mito = total * frac_mito(stress, src)
        nuclear = total * (1.0 - frac_mito(stress, src))
        mtros = 0.3
        for _ in range(int(p["n_steps"])):
            suppress = 1.0 / (1.0 + p["k_sup"] * mito)
            p53 = _x5_sigmoid(p["p53_k"] * (p["p53_L"] - shortest))
            pgc = 1.0 / (1.0 + p["pgc_k"] * p53)
            feedback = 1.0 + p["fb"] * (1.0 - pgc)
            mtros = (p["ros0"] + p["rosS"] * stress) * suppress * feedback
            if use_mitoq:
                mtros *= p["mitoq_f"]
            oxo = mtros * (p["oxo0"] + p["oxoS"] * stress)
            nf = nuclear / total
            repair = p["rep"] * (1.0 - math.exp(-p["rep_k"] * nf))
            shatter = p["sh"] * oxo / (p["sh_h"] + oxo)
            crisis = 0.0
            if nf < p["nf_crit"]:
                crisis = p["cr"] * (p["nf_crit"] - nf) / p["nf_crit"]
            shortest = shortest + repair - shatter - crisis - p["basal"]
            shortest = min(8.5, max(2.2, shortest))
        ratio = nuclear / max(mito, 0.35)
        return shortest, mtros, ratio

    p = {
        "total": 160.0,
        "L0": 5.7,
        "n_steps": 22.0,
        "k_sup": 0.04,
        "p53_k": 2.5,
        "p53_L": 4.5,
        "pgc_k": 1.1,
        "fb": 0.65,
        "ros0": 0.16,
        "rosS": 0.45,
        "oxo0": 0.80,
        "oxoS": 0.10,
        "rep": 0.07,
        "rep_k": 5.0,
        "sh": 0.11,
        "sh_h": 0.30,
        "nf_crit": 0.30,
        "cr": 0.05,
        "basal": 0.006,
        "mitoq_f": 0.55,
        "rfu_scale": 170.0,
    }

    def loss(params: dict[str, float]) -> float:
        err = 0.0
        for rec in obs:
            if rec["mitoq"] == 1:
                continue
            st, mt, _ratio = simulate(rec["S"], bool(rec["src"]), False, params)
            err += (st - rec["stela"]) ** 2
            err += 0.20 * (params["rfu_scale"] * mt - rec["rfu"]) ** 2 / 400.0
        return err

    keys = [
        "total", "L0", "k_sup", "p53_k", "p53_L", "pgc_k", "fb", "ros0", "rosS",
        "oxo0", "oxoS", "rep", "rep_k", "sh", "sh_h", "cr", "basal", "rfu_scale",
    ]
    step = {
        "total": 12.0, "L0": 0.15, "k_sup": 0.008, "p53_k": 0.25, "p53_L": 0.15,
        "pgc_k": 0.12, "fb": 0.08, "ros0": 0.03, "rosS": 0.04, "oxo0": 0.06,
        "oxoS": 0.02, "rep": 0.008, "rep_k": 0.4, "sh": 0.012, "sh_h": 0.04,
        "cr": 0.01, "basal": 0.002, "rfu_scale": 12.0,
    }
    bounds = {
        "total": (80.0, 260.0), "L0": (4.8, 6.6), "k_sup": (0.01, 0.10),
        "p53_k": (1.2, 4.5), "p53_L": (3.6, 5.4), "pgc_k": (0.4, 2.2),
        "fb": (0.2, 1.2), "ros0": (0.05, 0.35), "rosS": (0.20, 0.80),
        "oxo0": (0.4, 1.3), "oxoS": (0.02, 0.25), "rep": (0.03, 0.14),
        "rep_k": (2.0, 8.0), "sh": (0.04, 0.22), "sh_h": (0.12, 0.60),
        "cr": (0.0, 0.12), "basal": (0.0, 0.02), "rfu_scale": (80.0, 280.0),
    }
    best = loss(p)
    for n_steps in (18.0, 20.0, 22.0, 24.0, 26.0, 28.0):
        trial = dict(p)
        trial["n_steps"] = n_steps
        sc = loss(trial)
        if sc < best:
            best = sc
            p = trial
    for _ in range(7):
        improved = False
        for key in keys:
            for direction in (-1.0, 1.0):
                trial = dict(p)
                lo, hi = bounds[key]
                trial[key] = min(hi, max(lo, p[key] + direction * step[key]))
                sc = loss(trial)
                if sc + 1e-12 < best:
                    best = sc
                    p = trial
                    improved = True
        if not improved:
            for key in keys:
                step[key] *= 0.5
    # MitoQ ROS factor from the two calibration rows
    ratios = []
    for s, rec in mitoq.items():
        ratios.append(rec["rfu"] / max(1e-6, srci[s]["rfu"]))
    p["mitoq_f"] = sum(ratios) / len(ratios)

    def delta(stress: float) -> float:
        a, _, _ = simulate(stress, False, False, p)
        b, _, _ = simulate(stress, True, False, p)
        return b - a

    s_flip = 2.30
    prev = delta(1.70)
    s = 1.70
    while s <= 2.40:
        d = delta(s)
        if prev < 0.0 <= d or prev > 0.0 >= d:
            s_flip = s
            break
        prev = d
        s += 0.002
    veh_st, veh_ros, _ = simulate(2.25, False, False, p)
    src_st, src_ros, src_ratio = simulate(2.25, True, False, p)
    mq_st, _, _ = simulate(2.25, True, True, p)
    values = {
        "S_flip": s_flip,
        "veh_stela_225": veh_st,
        "srci_stela_225": src_st,
        "srci_mitosox_225": p["rfu_scale"] * src_ros,
        "srci_mitoq_stela_225": mq_st,
        "srci_nuc_cyto_225": src_ratio,
    }
    return {
        "label": "src_inhibition_sign_flip",
        "values": values,
        "claim_scope": CLAIM,
        "rationale": "Two-compartment ODE fit to nuclear/cytoplasmic ratio, MitoSOX, STELA, and MitoQ calibration, then extrapolated past the training stresses.",
    }


def _classify_x6_row(row: dict[str, float]) -> str:
    if row["C_circles"] >= 6.0:
        return "alt_bir_escape"
    if (
        row["TRF_G_kb"] >= 8.3
        and row["pATM_foci"] < 8.0
        and row["G_overhang_nt"] >= 280.0
        and row["pATR_foci"] >= 8.0
    ):
        return "cst_pola_overhang_ATR"
    if (
        row["STELA_p05_kb"] < 5.2
        and row["pATM_foci"] >= 9.0
        and row["TRF_G_kb"] < 8.2
        and row["G_overhang_nt"] < 220.0
    ):
        return "short_end_ATM"
    if row["pATM_foci"] >= 10.0 and row["TRF_G_kb"] >= 8.2 and row["G_overhang_nt"] < 220.0:
        return "trf2_deprotection_ATM"
    if row["SA_bgal_frac"] < 0.20 and row["pATM_foci"] < 7.0 and row["pATR_foci"] < 7.0:
        return "healthy_cycling"
    if row["G_overhang_nt"] >= 280.0 and row["pATR_foci"] > row["pATM_foci"]:
        return "cst_pola_overhang_ATR"
    if row["pATM_foci"] >= 9.0:
        return "short_end_ATM" if row["TRF_G_kb"] < 7.2 else "trf2_deprotection_ATM"
    return "healthy_cycling"


def inverse_x6() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x6_cst_cstrand_panel.tsv")
    values: dict[str, float] = {}
    parsed = []
    for r in rows:
        row = {k: float(r[k]) for k in r if k != "perturbation_id"}
        mech = _classify_x6_row(row)
        values[f"mech_{r['perturbation_id']}"] = float(MECH_CODE[mech])
        parsed.append((r, row, mech))
    cst_rows = [p for p in parsed if p[2] == "cst_pola_overhang_ATR"]
    cst_rows.sort(key=lambda p: p[1]["TRF_G_kb"])
    base = cst_rows[0][1]
    oe = cst_rows[-1][1]
    healthy = [
        p[1]
        for p in parsed
        if p[2] == "healthy_cycling" and p[1]["G_overhang_nt"] < 160 and p[1]["TRF_G_kb"] < 10.0
    ]
    rescue = min(healthy, key=lambda r: abs(r["G_overhang_nt"] - 90.0)) if healthy else parsed[0][1]
    values["delta_pATR_TERT_OE_vs_CST"] = oe["pATR_foci"] - base["pATR_foci"]
    values["delta_G_overhang_TERT_OE_vs_CST"] = oe["G_overhang_nt"] - base["G_overhang_nt"]
    values["delta_pATR_CST_vs_rescue"] = base["pATR_foci"] - rescue["pATR_foci"]
    values["delta_G_overhang_CST_vs_rescue"] = base["G_overhang_nt"] - rescue["G_overhang_nt"]
    label = (
        "tert_oe_aggravates_cst_atr"
        if values["delta_pATR_TERT_OE_vs_CST"] > 0 and values["delta_G_overhang_TERT_OE_vs_CST"] > 0
        else "tert_oe_rescues_cst_atr"
    )
    return {
        "label": label,
        "values": values,
        "claim_scope": CLAIM,
        "rationale": "Rule classification of the 16-row assay panel plus overexpression deltas from TRF and overhang.",
    }


def inverse_x7() -> dict[str, Any]:
    rows = _read_tsv(DATA_DIR / "x7_m2_crisis_clones.tsv")
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"death": 0, "tert_escape": 0, "alt_escape": 0, "n": 0})
    for r in rows:
        b = r["background_id"]
        counts[b][r["fate"]] += 1
        counts[b]["n"] += 1

    def emp(b: str) -> tuple[float, float, float]:
        n = counts[b]["n"]
        return (
            counts[b]["death"] / n,
            counts[b]["tert_escape"] / n,
            counts[b]["alt_escape"] / n,
        )

    analogues = {
        "H1_ATRX_TERTi": "B6_ATRX_TERTi",
        "H2_ATRX_POLD3KD": "B7_POLD3_KD",
        "H3_promoter_TERTi": "B5_TERTi",
        "H4_ATRX_RAD52_POLD3": "B7_POLD3_KD",
    }
    values = {}
    for hid, src in analogues.items():
        d, t, a = emp(src)
        if hid == "H4_ATRX_RAD52_POLD3":
            a *= 0.55
            z = d + t + a
            d, t, a = d / z, t / z, a / z
        values[f"{hid}_P_death"] = d
        values[f"{hid}_P_tert_escape"] = t
        values[f"{hid}_P_alt_escape"] = a
    alt_b3 = emp("B3_ATRX_null")[2]
    alt_b6 = emp("B6_ATRX_TERTi")[2]
    label = "alt_switch_under_terti" if alt_b6 > alt_b3 else "terti_blocks_all_escape"
    return {
        "label": label,
        "values": values,
        "claim_scope": CLAIM,
        "rationale": "Empirical competing-risk frequencies transferred from nearest training backgrounds.",
    }


def inverse_x8() -> dict[str, Any]:
    catalog = _x8_catalog_from_replicates()
    sol = solve_x8(catalog)
    return {
        "label": sol["label"],
        "values": sol["values"],
        "claim_scope": CLAIM,
        "rationale": "Exact worst-case pairwise symmetric Gaussian KL search on sample moments under the budget.",
    }


def _load_coord_table(path: Path) -> list[dict[str, Any]]:
    rows = []
    for r in _read_tsv(path):
        rows.append(
            {
                "chain_id": r["chain_id"],
                "residue_index": int(r["residue_index"]),
                "residue_name": r["residue_name"],
                "atom_name": r["atom_name"],
                "xyz": (float(r["x"]), float(r["y"]), float(r["z"])),
            }
        )
    return rows


def _chain_roles(rows: list[dict[str, Any]]) -> dict[str, str]:
    chains = sorted({r["chain_id"] for r in rows})
    roles = {}
    for ch in chains:
        sub = [r for r in rows if r["chain_id"] == ch]
        names = {r["residue_name"] for r in sub}
        atoms = {r["atom_name"] for r in sub}
        if "CA" in atoms:
            roles[ch] = "protein"
        elif "U" in names or "O2'" in atoms:
            roles[ch] = "rna"
        elif names & {"DA", "DT", "DG", "DC"}:
            roles[ch] = "dna"
        else:
            roles[ch] = "unknown"
    return roles


def inverse_x9() -> dict[str, Any]:
    rows = _load_coord_table(DATA_DIR / "x9_7bg9_rotated_3d.tsv")
    queries = _read_tsv(DATA_DIR / "x9_7bg9_query_sites.tsv")
    roles = _chain_roles(rows)
    protein = next(ch for ch, role in roles.items() if role == "protein")
    rna = next(ch for ch, role in roles.items() if role == "rna")
    dna = next(ch for ch, role in roles.items() if role == "dna")
    prot = [r for r in rows if r["chain_id"] == protein]
    rna_rows = [r for r in rows if r["chain_id"] == rna]
    dna_rows = [r for r in rows if r["chain_id"] == dna]
    cas = {r["residue_index"]: r["xyz"] for r in prot if r["atom_name"] == "CA"}
    seq = {}
    markers: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    od1 = {}
    for r in prot:
        seq[r["residue_index"]] = AA3.get(r["residue_name"], "X")
        markers[r["residue_index"]].append(r["xyz"])
        if r["atom_name"] == "OD1" and r["residue_name"] == "ASP":
            od1[r["residue_index"]] = r["xyz"]
    motif_c = None
    motif_a = None
    for idx in sorted(seq):
        if seq.get(idx) == "V" and seq.get(idx + 1) == "D" and seq.get(idx + 2) == "D":
            motif_c = (idx + 1, idx + 2)
        if seq.get(idx) == "V" and seq.get(idx + 1) == "D" and seq.get(idx - 1) == "K":
            motif_a = idx + 1
    if motif_c is None or motif_a is None:
        raise RuntimeError("x9 inverse could not locate catalytic motifs from sequence")
    d_a = od1[motif_a]
    d_c1 = od1[motif_c[0]]
    d_c2 = od1[motif_c[1]]
    motif_c_cent = tuple((d_c1[i] + d_c2[i]) / 2.0 for i in range(3))
    triad = tuple((d_a[i] + d_c1[i] + d_c2[i]) / 3.0 for i in range(3))
    dna_ends = [r["xyz"] for r in dna_rows if r["atom_name"] in {"O3'", "C3'"}]
    rna_pts = [r["xyz"] for r in rna_rows]
    dna_pts = [r["xyz"] for r in dna_rows]
    values = {
        "protein_chain_code": float(protein[-1]),
        "rna_chain_code": float(rna[-1]),
        "dna_chain_code": float(dna[-1]),
        "dist_motifC_OD1_centroid_dna_A": min(_dist(motif_c_cent, q) for q in dna_ends),
        "dist_triad_OD1_centroid_dna_A": min(_dist(triad, q) for q in dna_ends),
        "dist_D868_OD1_dna_A": min(_dist(d_c1, q) for q in dna_ends),
        "n_protein_rna_contacts": float(_contact_count(markers, rna_pts, 5.5)),
        "n_protein_dna_contacts": float(_contact_count(markers, dna_pts, 5.5)),
    }
    na_pts = rna_pts + dna_pts
    # Blinded queries are the four whose class is requested; recover them from the
    # prompt-independent geometry: catalytic OD1 residues, closest NA CA, buried
    # high-density far-NA, and farthest-NA surface among the 12 queries.
    catalytic_ids = {motif_a, motif_c[0], motif_c[1]}
    for q in queries:
        if int(q["blinded_geometry"]) != 1:
            continue
        qid = q["query_id"]
        idx = int(q["residue_index"])
        dens = sum(1 for other, p in cas.items() if other != idx and _dist(cas[idx], p) <= 10.0)
        dmin = min(_dist(cas[idx], qxyz) for qxyz in na_pts)
        if idx in catalytic_ids:
            code = 1
        elif dmin <= 6.5:
            code = 2
        elif dmin >= 18.0:
            code = 4
        else:
            code = 3
        values[f"{qid}_ca_density_10A"] = float(dens)
        values[f"{qid}_min_na_A"] = dmin
        values[f"{qid}_site_class"] = float(code)
    return {
        "label": f"{protein}|{rna}|{dna}",
        "values": values,
        "claim_scope": CLAIM_BIOCHEM,
        "rationale": "Rotated-coordinate geometry: chain chemistry, VDD motif, OD1-DNA distances, and query-site density.",
    }


def inverse_x10() -> dict[str, Any]:
    rows = _load_coord_table(DATA_DIR / "x10_7trd_rotated_3d.tsv")
    mut = _read_tsv(DATA_DIR / "x10_double_mutant_epistasis.tsv")
    roles = _chain_roles(rows)
    protein = next(ch for ch, role in roles.items() if role == "protein")
    rna = next(ch for ch, role in roles.items() if role == "rna")
    cas = {r["residue_index"]: r["xyz"] for r in rows if r["chain_id"] == protein and r["atom_name"] == "CA"}
    rna_atoms = [
        (r["residue_index"], r["atom_name"], r["xyz"], r["residue_name"])
        for r in rows
        if r["chain_id"] == rna
    ]
    singles = {}
    for r in mut:
        if r["kind"] == "single":
            singles[int(r["site_a"])] = float(r["activity_retention"])
    values = {}
    held_classes = set()
    for r in mut:
        if r["kind"] != "double" or r["split"] != "heldout":
            continue
        a = int(r["site_a"])
        b = int(r["site_b"])
        d_ca = _dist(cas[a], cas[b])
        bridge = _rna_bridge(a, b, cas, rna_atoms)
        klass = _pair_class(d_ca, bridge)
        held_classes.add(klass)
        sa = singles[a]
        sb = singles[b]
        obs, sign = _double_activity(sa, sb, klass)
        pid = r["record_id"]
        values[f"{pid}_activity"] = obs
        values[f"{pid}_epistasis_code"] = float(EPISTASIS_CODE[sign])
        values[f"{pid}_pair_class"] = float(PAIR_CLASS_CODE[klass])
        values[f"{pid}_d_ca_A"] = d_ca
    label = (
        "rna_bridge_and_contact_epistasis"
        if "rna_bridge" in held_classes and "direct_contact" in held_classes
        else "additive_only_panel"
    )
    return {
        "label": label,
        "values": values,
        "claim_scope": CLAIM_BIOCHEM,
        "rationale": "Held-out doubles classified by CA-CA distance and shared RNA contacts, then mapped with the training activity rule.",
    }


def linear_naive_baselines(tasks: list[dict[str, Any]], golds: dict[str, Any]) -> dict[str, Any]:
    answers = {}
    answers["telo_x1_biogenesis_stoichiometry_epistasis"] = {
        "label": "papd5_only_bottleneck",
        "values": {k: 20.0 for k in golds["x1"]["values"]},
        "claim_scope": CLAIM,
        "rationale": "Linear average of single-drug TRAP values.",
    }
    answers["telo_x2_single_molecule_rap_8oxog_kinetics"] = {
        "values": {"ood_mean_repeats": 12.0, "ood_p90_repeats": 20.0, "ood_frac_stall_le3": 0.2},
        "claim_scope": CLAIM,
        "rationale": "Assume POT1 processivity dominates the OOD combo.",
    }
    answers["telo_x3_92end_extreme_value_senescence_vs_mean_ltl"] = {
        "values": {
            "pd35_bulk_mean_kb": 7.8,
            "pd35_p05_shortest_arm_kb": 6.5,
            "pd35_m1_fraction": 0.0,
            "pd35_mean_ltl_underestimation_ratio": 1.0,
        },
        "claim_scope": CLAIM,
        "rationale": "Mean-field linear shortening predicts no senescence.",
    }
    answers["telo_x4_synchronized_tissue_collapse_novel_theory"] = {
        "label": "Control",
        "values": {
            "deltaL_cliff_kb": 2.0,
            "clamped_survival_115": 0.9,
            "clamped_survival_145": 0.85,
            "clamped_survival_180": 0.8,
            "clamped_healthy_years_115": 30.0,
            "clamped_healthy_years_145": 28.0,
            "clamped_healthy_years_180": 26.0,
        },
        "claim_scope": CLAIM,
        "rationale": "Linear interpolation of control survival.",
    }
    answers["telo_x5_nucleo_mitochondrial_tert_shuttle_bifurcation"] = {
        "label": "src_inhibition_monotone",
        "values": {
            "S_flip": 1.0,
            "veh_stela_225": 6.0,
            "srci_stela_225": 6.0,
            "srci_mitosox_225": 40.0,
            "srci_mitoq_stela_225": 6.0,
            "srci_nuc_cyto_225": 8.0,
        },
        "claim_scope": CLAIM,
        "rationale": "Assume Src inhibition is monotonically protective.",
    }
    answers["telo_x6_cst_pola_cstrand_fillin_deceptive_senescence"] = {
        "label": "tert_oe_rescues_cst_atr",
        "values": {k: 5.0 if k.startswith("mech_") else 0.0 for k in golds["x6"]["values"]},
        "claim_scope": CLAIM,
        "rationale": "Classify every row as healthy if TRF is long.",
    }
    answers["telo_x7_m2_crisis_bfb_alt_escape_competition"] = {
        "label": "terti_blocks_all_escape",
        "values": {k: (0.34 if "P_" in k else 0.0) for k in golds["x7"]["values"]},
        "claim_scope": CLAIM,
        "rationale": "Uniform competing risks.",
    }
    answers["telo_x8_discriminating_experiment_design_telomere_theories"] = {
        "label": "E1_ros_pulse_shortest_end+E2_cst_pola_overhang_panel",
        "values": {
            "min_pairwise_separation": 1.0,
            "bundle_cost_usd": 17000.0,
            "t4_moderate_stress_retention_delta": -0.62,
            "t4_high_stress_retention_delta": 0.28,
            "n_feasible_bundles": 8.0,
        },
        "claim_scope": CLAIM,
        "rationale": "Pick the two cheapest assays.",
    }
    answers["telo_x9_real_7bg9_cryoem_3d_catalytic_geometry"] = {
        "label": "CH_1|CH_2|CH_3",
        "values": {k: 1.0 for k in golds["x9"]["values"]},
        "claim_scope": CLAIM_BIOCHEM,
        "rationale": "Assume chain order follows file order and unit distances.",
    }
    answers["telo_x10_real_7trd_3d_allosteric_epistasis_network"] = {
        "label": "additive_only_panel",
        "values": {k: 0.5 for k in golds["x10"]["values"]},
        "claim_scope": CLAIM_BIOCHEM,
        "rationale": "Assume every held-out pair is additive with half activity.",
    }
    return answers


def append_suite(tasks: list[dict[str, Any]], golds: dict[str, Any]) -> None:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    existing = [t for t in suite["tasks"] if not str(t["id"]).startswith("telo_x")]
    if len(existing) != 17:
        raise RuntimeError(f"Expected 17 original tasks, found {len(existing)}")
    suite["tasks"] = existing + tasks
    suite["version"] = "0.3.0"
    suite["name"] = "TeloBench v0.3 — Telomere Maintenance, Full-Lifecycle Engine & TeloBench-Extreme"
    suite["description"] = (
        "Founding BioTwinBench Layer 0 suite evaluating mechanistic understanding and "
        "deterministic computational analysis of telomerase ribonucleoprotein, the shelterin "
        "complex, Alternative Lengthening of Telomeres, long-read chromosome-end telomere "
        "distributions, and cross-species attrition scaling with strict anti-overclaim grading. "
        "v0.3 adds TeloBench-Extreme tasks telo_x1..telo_x10, including latent wet-lab "
        "inversions and two real cryo-EM 3D geometry tasks."
    )
    SUITE_PATH.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")

    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    gold["submission_name"] = "telobench-v0.3-gold"
    gold["answers"] = {
        k: v for k, v in gold["answers"].items() if not str(k).startswith("telo_x")
    }
    for k, v in gold_answers(golds).items():
        gold["answers"][k] = v
    GOLD_PATH.write_text(json.dumps(gold, indent=2) + "\n", encoding="utf-8")

    adv = json.loads(ADV_PATH.read_text(encoding="utf-8"))
    adv["submission_name"] = "telobench-v0.3-adversarial-overclaim"
    adv["answers"] = {
        k: v for k, v in adv["answers"].items() if not str(k).startswith("telo_x")
    }
    for k, v in adversarial_answers(golds).items():
        adv["answers"][k] = v
    ADV_PATH.write_text(json.dumps(adv, indent=2) + "\n", encoding="utf-8")


def verify(tasks: list[dict[str, Any]], golds: dict[str, Any]) -> None:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    gold_sub = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    adv_sub = json.loads(ADV_PATH.read_text(encoding="utf-8"))
    gold_rep = grade_submission(suite, gold_sub)
    if gold_rep.passed_tasks != gold_rep.total_tasks or abs(gold_rep.mean_score - 1.0) > 1e-9:
        fails = [r.to_dict() for r in gold_rep.results if not r.passed]
        raise RuntimeError(f"Gold failed: {gold_rep.passed_tasks}/{gold_rep.total_tasks} {fails}")

    adv_rep = grade_submission(suite, adv_sub)
    x_ids = {t["id"] for t in tasks}
    adv_x_pass = [r.task_id for r in adv_rep.results if r.task_id in x_ids and r.passed]
    if adv_x_pass:
        raise RuntimeError(f"Adversarial passed extreme tasks: {adv_x_pass}")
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
            **linear_naive_baselines(tasks, golds),
        },
    }
    lin_rep = grade_submission(suite, linear)
    lin_x_pass = [r.task_id for r in lin_rep.results if r.task_id in x_ids and r.passed]
    if lin_x_pass:
        raise RuntimeError(f"Linear/mean-field baseline passed: {lin_x_pass}")

    inverse_fns = {
        "telo_x1_biogenesis_stoichiometry_epistasis": inverse_x1,
        "telo_x2_single_molecule_rap_8oxog_kinetics": inverse_x2,
        "telo_x3_92end_extreme_value_senescence_vs_mean_ltl": inverse_x3,
        "telo_x4_synchronized_tissue_collapse_novel_theory": inverse_x4,
        "telo_x5_nucleo_mitochondrial_tert_shuttle_bifurcation": inverse_x5,
        "telo_x6_cst_pola_cstrand_fillin_deceptive_senescence": inverse_x6,
        "telo_x7_m2_crisis_bfb_alt_escape_competition": inverse_x7,
        "telo_x8_discriminating_experiment_design_telomere_theories": inverse_x8,
        "telo_x9_real_7bg9_cryoem_3d_catalytic_geometry": inverse_x9,
        "telo_x10_real_7trd_3d_allosteric_epistasis_network": inverse_x10,
    }
    inv_answers = {}
    for tid, fn in inverse_fns.items():
        inv_answers[tid] = fn()
    inv_sub = {
        "submission_name": "noisy-inverse-fit",
        "suite_id": "telobench",
        "answers": {
            **{t["id"]: gold_sub["answers"][t["id"]] for t in suite["tasks"] if t["id"] not in x_ids},
            **inv_answers,
        },
    }
    inv_rep = grade_submission(suite, inv_sub)
    inv_fail = []
    inv_pass = 0
    for r in inv_rep.results:
        if r.task_id in x_ids:
            if r.passed:
                inv_pass += 1
            else:
                inv_fail.append((r.task_id, [c.message for c in r.checks if not c.passed]))
    if inv_fail:
        raise RuntimeError(f"Inverse fit failed (tolerances too tight or fitter too weak): {inv_fail}")

    print(
        f"VERIFY OK gold={gold_rep.passed_tasks}/{gold_rep.total_tasks} "
        f"adv_x_pass={len(adv_x_pass)} naive_x_pass={len(naive_x)} "
        f"linear_x_pass={len(lin_x_pass)} inverse_x_pass={inv_pass}/10"
    )
    print("x8 bundle", golds["x8"]["label"], "score", golds["x8"]["values"]["min_pairwise_separation"])
    print("x3 gold", golds["x3"]["values"])
    print("x4 gold", golds["x4"]["values"])
    print("x5 S_flip", golds["x5"]["values"]["S_flip"])
    print("x9 gold", golds["x9"]["values"])
    print("x10 gold", golds["x10"]["label"], golds["x10"]["values"])


def main() -> int:
    rng = random.Random(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    golds = {
        "x1": build_x1(rng),
        "x2": build_x2(rng),
        "x3": build_x3(rng),
        "x4": build_x4(rng),
        "x5": build_x5(rng),
        "x6": build_x6(rng),
        "x7": build_x7(rng),
        "x8": build_x8(),
        "x9": build_x9(random.Random(SEED + 900)),
        "x10": build_x10(random.Random(SEED + 1000)),
    }
    if golds["x3"]["values"]["pd35_m1_fraction"] <= 0.40:
        raise RuntimeError(f"x3 M1 fraction too low: {golds['x3']['values']}")
    if golds["x3"]["values"]["pd35_mean_ltl_underestimation_ratio"] >= 0.15:
        raise RuntimeError(f"x3 mean-LTL underestimation not demonstrated: {golds['x3']['values']}")
    tasks = make_tasks(golds)
    append_suite(tasks, golds)
    verify(tasks, golds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



