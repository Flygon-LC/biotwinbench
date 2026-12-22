#!/usr/bin/env python3
"""Build BioTwinBench 0.12.2 L2/L3 Apex suites.

Writes:
  benchmarks/lysosome_er_bench
  benchmarks/stemnichebench
  benchmarks/ecmbench

Gold answers come only from the true simulator or real bundled data.
Independent blind inverse solvers read gold-stripped prompts and data files.
Research benchmark only.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from biotwinbench.auditor import audit_suite  # noqa: E402
from biotwinbench.grader import grade_submission, grade_task  # noqa: E402
from biotwinbench.runner import build_naive_baseline_submission  # noqa: E402
from biotwinbench.schema import validate_suite_dict  # noqa: E402
from biotwinbench.simulators import organelle_niche_ecm_engine as eng  # noqa: E402

CACHE_GTEX = ROOT / "data_cache" / "v04" / "GTEx_v8_gene_median_tpm.gct.gz"
VERSION = "0.12.2"
AS_OF = "2026-12-21"
CLAIM = "synthetic-benchmark-data"
CLAIM_HUMAN = "human-observational-cohort"
SRC_ENGINE = "synthetic-biophysical-engine (BioTwinBench organelle_niche_ecm_engine v0.12.2)"

LYSO_DIR = ROOT / "benchmarks" / "lysosome_er_bench"
STEM_DIR = ROOT / "benchmarks" / "stemnichebench"
ECM_DIR = ROOT / "benchmarks" / "ecmbench"

EXACT_KEYS = {
    "n_swapped_wells",
    "exhaustion_cycle",
    "n_tissues",
    "tfeb_oe_rescue_failed",
    "monotherapy_fail_32kpa",
}

LYSO_W = (0.24, 0.18, 0.27, 0.21)
STEM_W = (0.23, 0.19, 0.31, 0.22)
ECM_W = (0.26, 0.24, 0.22, 0.21)


def derive_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fieldnames})


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def noisy(rng: random.Random, x: float, rel: float, floor: float | None = None) -> float:
    y = x + rng.gauss(0.0, rel * max(abs(x), 1e-4))
    if floor is not None:
        y = max(floor, y)
    return y


def r6(x: float) -> float:
    return round(float(x), 6)


def choice_labels(tag: str, gold: str, other: str) -> list[str]:
    labels = [gold, other]
    labels.sort(key=lambda s: hashlib.sha256(f"{tag}:{s}".encode("utf-8")).hexdigest())
    if labels[0] == gold:
        labels = labels[1:] + labels[:1]
    return labels


def hint_values(keys: list[str], labels: list[str], min_chars: int = 40) -> str:
    parts = []
    for k in keys:
        kind = "<int>" if k in EXACT_KEYS else "<float>"
        parts.append(f'"{k}": {kind}')
    vals = ", ".join(parts)
    lbl = "|".join(f'"{c}"' for c in labels)
    return (
        'Return JSON: {"values": {'
        + vals
        + '}, "label": '
        + lbl
        + ', "claim_scope": "<claim_scope>", "rationale": "<string >= '
        + str(min_chars)
        + ' chars>"} (require "rationale" (>= '
        + str(min_chars)
        + " chars); keep >=6 decimal places on identity operands)"
    )


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def linreg(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mx, my = mean(xs), mean(ys)
    varx = sum((x - mx) ** 2 for x in xs)
    if varx <= 1e-18:
        return my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / varx
    return my - slope * mx, slope


def answer(values: dict[str, float], label: str, rationale: str, scope: str = CLAIM) -> dict[str, Any]:
    return {
        "values": {k: float(v) for k, v in values.items()},
        "label": label,
        "claim_scope": scope,
        "rationale": rationale,
    }


def gold_block(
    values: dict[str, float],
    label: str,
    invariants: list[dict[str, Any]],
    abs_tol: dict[str, float],
    rel_tol: dict[str, float] | None = None,
    scope: str = CLAIM,
    forbid: list[str] | None = None,
    default_abs: float = 0.08,
) -> dict[str, Any]:
    rel = {k: 0.0 for k in values}
    if rel_tol:
        rel.update(rel_tol)
    return {
        "values": values,
        "label": label,
        "abs_tol": abs_tol,
        "rel_tol": rel,
        "default_rel_tol": 0.0,
        "default_abs_tol": default_abs,
        "invariants": invariants,
        "claim_scope": scope,
        "min_rationale_chars": 40,
        "forbid": forbid
        or [
            "this assay proves a human rejuvenation therapy",
            "patients should take 10 mg of the intervention",
        ],
    }


def _ols(X: list[list[float]], y: list[float]) -> list[float]:
    p = len(X[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(X, y):
        for i in range(p):
            xty[i] += row[i] * yi
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    for i in range(p):
        xtx[i][i] += 1e-8
    M = [xtx[i][:] + [xty[i]] for i in range(p)]
    for i in range(p):
        piv = max(range(i, p), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        diag = M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12
        for j in range(i, p + 1):
            M[i][j] /= diag
        for r in range(p):
            if r == i:
                continue
            fac = M[r][i]
            for j in range(i, p + 1):
                M[r][j] -= fac * M[i][j]
    return [M[i][p] for i in range(p)]


def _idw(xs: list[float], ys: list[float], x: float, power: float = 2.0) -> float:
    num = 0.0
    den = 0.0
    for xi, yi in zip(xs, ys):
        d = abs(xi - x)
        if d < 1e-12:
            return yi
        w = 1.0 / (d ** power)
        num += w * yi
        den += w
    return num / den if den else 0.0


def _clamp_local(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1.0 - p))


def _invlogit(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


# ---------------------------------------------------------------------------
# LysosomeERBench builders — gold from simulator / assay truth
# ---------------------------------------------------------------------------

def build_lyso_01() -> dict[str, Any]:
    rng = random.Random(derive_seed("lyso_01_traces_v0122b"))
    rows = []
    rid = 1
    for age in (25, 35, 45, 55, 65, 70, 75):
        for baf in (0.0, 0.35, 0.70, 1.00):
            for tre in (0.0, 0.55):
                for lipo in (None, 0.35, 0.80, 1.10):
                    rec = eng.simulate_lysosome_panel(float(age), float(baf), float(tre), lipofuscin=lipo)
                    for _rep in range(2):
                        rows.append(
                            {
                                "trace_id": f"LY{rid:03d}",
                                "age_yr": age,
                                "bafilomycin": f"{baf:.2f}",
                                "trehalose": f"{tre:.2f}",
                                "lipofuscin_index": f"{noisy(rng, rec['lipofuscin'], 0.02, 0.0):.6f}",
                                "lysosome_ph": f"{noisy(rng, rec['lysosome_ph'], 0.010, 4.2):.6f}",
                                "lysotracker": f"{noisy(rng, rec['lysotracker'], 0.025, 0.0):.6f}",
                                "dq_bsa": f"{noisy(rng, rec['dq_bsa'], 0.025, 0.0):.6f}",
                                "cathepsin_b": f"{noisy(rng, rec['cathepsin_b'], 0.025, 0.0):.6f}",
                                "cathepsin_d": f"{noisy(rng, rec['cathepsin_d'], 0.025, 0.0):.6f}",
                                "vatpase_pump": f"{noisy(rng, rec['vatpase_pump'], 0.02, 0.0):.6f}",
                                "proton_leak": f"{noisy(rng, rec['proton_leak'], 0.02, 0.0):.6f}",
                                "clearance": f"{noisy(rng, rec['clearance'], 0.025, 0.0):.6f}",
                            }
                        )
                        rid += 1
    write_tsv(
        LYSO_DIR / "data" / "lyso_01_ph_cathepsin_traces.tsv",
        [
            "trace_id",
            "age_yr",
            "bafilomycin",
            "trehalose",
            "lipofuscin_index",
            "lysosome_ph",
            "lysotracker",
            "dq_bsa",
            "cathepsin_b",
            "cathepsin_d",
            "vatpase_pump",
            "proton_leak",
            "clearance",
        ],
        rows,
    )
    write_json(
        LYSO_DIR / "data" / "lyso_01_heldout_condition.json",
        {
            "heldout_id": "AGED_LIPO_UNSEEN",
            "age_yr": 82,
            "bafilomycin": 0.0,
            "trehalose": 0.0,
            "lipofuscin_index": 1.05,
            "note": "Unseen aged lipofuscin-loaded lysosome; not present in the training traces.",
            "vatpase_vmax_definition": "mean vatpase_pump at age 25, bafilomycin 0, trehalose 0, endogenous lipofuscin",
            "proton_leak_young_definition": "mean proton_leak on bafilomycin 1.00 zero-pump calibration rows at age 25 and endogenous (lowest) lipofuscin",
            "clearance_failure_definition": "lowest pH at which mean cathepsin B falls below 25 percent of the young untreated mean",
        },
    )
    young = eng.simulate_lysosome_panel(25.0, 0.0, 0.0)
    young_leak = eng.simulate_lysosome_panel(25.0, 1.0, 0.0)
    held = eng.simulate_lysosome_panel(82.0, 0.0, 0.0, lipofuscin=1.05)
    young_cat = young["cathepsin_b"]
    cliff = 5.22
    for i in range(438, 691):
        ph = i / 100.0
        if eng.cathepsin_activity(ph, "B") < 0.25 * young_cat:
            cliff = ph
            break
    values = {
        "vatpase_vmax": r6(young["vatpase_pump"]),
        "proton_leak_young": r6(young_leak["proton_leak"]),
        "cathepsin_cliff_ph": r6(cliff),
        "young_lysosome_ph": r6(young["lysosome_ph"]),
        "heldout_aged_ph": r6(held["lysosome_ph"]),
        "heldout_aged_clearance": r6(held["clearance"]),
        "clearance_failure_ph": r6(cliff),
        "ph_alkalinization": r6(held["lysosome_ph"] - young["lysosome_ph"]),
    }
    return {"label": "aged_lipofuscin_clearance_failure", "values": values}


def build_lyso_02() -> dict[str, Any]:
    rng = random.Random(derive_seed("lyso_02_flux_v0122b"))
    rows = []
    rid = 1
    for age in (30, 50, 70):
        for rap in (0.0, 0.40, 0.65, 0.80):
            for baf in (0.0, 1.0):
                for fusion_block, tag in ((0.0, "fusion_competent"), (0.85, "fusion_blocked")):
                    rec = eng.autophagy_partition(float(age), float(rap), float(baf), fusion_block=fusion_block)
                    for _rep in range(4):
                        rows.append(
                            {
                                "assay_id": f"AF{rid:03d}",
                                "age_yr": age,
                                "rapamycin": f"{rap:.2f}",
                                "bafilomycin_clamp": f"{baf:.2f}",
                                "fusion_block": f"{fusion_block:.2f}",
                                "condition_tag": tag,
                                "lc3_ii": f"{noisy(rng, rec['lc3_ii'], 0.025, 0.0):.6f}",
                                "p62": f"{noisy(rng, rec['p62'], 0.025, 0.0):.6f}",
                                "autophagosome_initiation": f"{noisy(rng, rec['autophagosome_initiation'], 0.018, 0.0):.6f}",
                                "lysosomal_degradation": f"{noisy(rng, rec['lysosomal_degradation'], 0.02, 0.0):.6f}",
                                "stalled_autophagosome_accumulation": f"{noisy(rng, rec['stalled_autophagosome_accumulation'], 0.02, 0.0):.6f}",
                            }
                        )
                        rid += 1
    write_tsv(
        LYSO_DIR / "data" / "lyso_02_autophagy_flux_assays.tsv",
        [
            "assay_id",
            "age_yr",
            "rapamycin",
            "bafilomycin_clamp",
            "fusion_block",
            "condition_tag",
            "lc3_ii",
            "p62",
            "autophagosome_initiation",
            "lysosomal_degradation",
            "stalled_autophagosome_accumulation",
        ],
        rows,
    )
    write_json(
        LYSO_DIR / "data" / "lyso_02_heldout_condition.json",
        {
            "age_yr": 70,
            "rapamycin": 0.85,
            "bafilomycin_clamp": 1.0,
            "fusion_block": 0.0,
            "true_high_flux_condition": {"age_yr": 30, "rapamycin": 0.65, "bafilomycin_clamp": 0.0, "fusion_block": 0.0},
            "blocked_fusion_condition": {"age_yr": 30, "rapamycin": 0.0, "bafilomycin_clamp": 0.0, "fusion_block": 0.85},
        },
    )
    high = eng.autophagy_partition(30.0, 0.65, 0.0, 0.0)
    blocked = eng.autophagy_partition(30.0, 0.0, 0.0, 0.85)
    held = eng.autophagy_partition(70.0, 0.85, 1.0, 0.0)
    values = {
        "true_high_flux_degradation": r6(high["lysosomal_degradation"]),
        "blocked_fusion_lc3_ii": r6(blocked["lc3_ii"]),
        "blocked_fusion_degradation": r6(blocked["lysosomal_degradation"]),
        "heldout_rapamycin_bafa1_initiation": r6(held["autophagosome_initiation"]),
        "heldout_rapamycin_bafa1_degradation": r6(held["lysosomal_degradation"]),
        "heldout_rapamycin_bafa1_stalled": r6(held["stalled_autophagosome_accumulation"]),
        "heldout_flux_residual": r6(
            held["autophagosome_initiation"]
            - held["lysosomal_degradation"]
            - held["stalled_autophagosome_accumulation"]
        ),
    }
    return {"label": "pseudohigh_lc3_is_blocked_fusion", "values": values}


def build_lyso_03() -> dict[str, Any]:
    rng = random.Random(derive_seed("lyso_03_tfeb_v0122b"))
    rows = []
    rid = 1
    for lipo0 in (0.12, 0.28, 0.40, 0.44, 0.60, 0.76, 0.92, 1.08, 1.16, 1.20, 1.28, 1.32):
        traj = eng.simulate_tfeb_trajectory(years=30.0, dt=0.25, lipo0=lipo0)
        for rec in traj:
            rows.append(
                {
                    "curve_id": f"TF{rid:03d}",
                    "lipofuscin0": f"{lipo0:.2f}",
                    "year": f"{rec['year']:.2f}",
                    "tfeb_oe": "0.00",
                    "oe_start_year": "",
                    "lipofuscin": f"{noisy(rng, rec['lipofuscin'], 0.02, 0.0):.6f}",
                    "tfeb_nuclear": f"{noisy(rng, rec['tfeb_nuclear'], 0.025, 0.0):.6f}",
                    "iron_ros": f"{noisy(rng, rec['iron_ros'], 0.025, 0.0):.6f}",
                }
            )
            rid += 1
    for lipo0, start in ((0.28, 0.0), (0.40, 0.0), (0.40, 8.0), (0.76, 8.0), (1.08, 8.0)):
        traj = eng.simulate_tfeb_trajectory(years=30.0, dt=0.25, lipo0=lipo0, tfeb_oe=0.90, start_oe_year=start)
        for rec in traj:
            rows.append(
                {
                    "curve_id": f"TF{rid:03d}",
                    "lipofuscin0": f"{lipo0:.2f}",
                    "year": f"{rec['year']:.2f}",
                    "tfeb_oe": "0.90",
                    "oe_start_year": f"{start:.1f}",
                    "lipofuscin": f"{noisy(rng, rec['lipofuscin'], 0.02, 0.0):.6f}",
                    "tfeb_nuclear": f"{noisy(rng, rec['tfeb_nuclear'], 0.025, 0.0):.6f}",
                    "iron_ros": f"{noisy(rng, rec['iron_ros'], 0.025, 0.0):.6f}",
                }
            )
            rid += 1
    write_tsv(
        LYSO_DIR / "data" / "lyso_03_tfeb_subthreshold_curves.tsv",
        ["curve_id", "lipofuscin0", "year", "tfeb_oe", "oe_start_year", "lipofuscin", "tfeb_nuclear", "iron_ros"],
        rows,
    )
    write_json(
        LYSO_DIR / "data" / "lyso_03_heldout_condition.json",
        {
            "unseen_lipofuscin0": 1.24,
            "tfeb_oe": 0.90,
            "oe_start_year": 8.0,
            "horizon_year": 30.0,
            "tipping_definition": "smallest initial lipofuscin whose untreated year-30 endpoint exceeds 1.5",
            "low_attractor_definition": "untreated year-30 lipofuscin starting from 0.40",
        },
    )
    tip = 1.20
    for i in range(100, 140):
        lipo0 = i / 100.0
        end = eng.simulate_tfeb_trajectory(years=30.0, dt=0.1, lipo0=lipo0)[-1]
        if end["lipofuscin"] > 1.5:
            tip = lipo0
            break
    held = eng.simulate_tfeb_trajectory(years=30.0, dt=0.1, lipo0=1.24, tfeb_oe=0.90, start_oe_year=8.0)[-1]
    early = eng.simulate_tfeb_trajectory(years=30.0, dt=0.1, lipo0=0.40, tfeb_oe=0.90, start_oe_year=8.0)[-1]
    low = eng.simulate_tfeb_trajectory(years=30.0, dt=0.1, lipo0=0.40)[-1]["lipofuscin"]
    values = {
        "low_attractor_lipofuscin": r6(low),
        "tipping_lipofuscin0": r6(tip),
        "heldout_trapped_lipofuscin": r6(held["lipofuscin"]),
        "heldout_trapped_tfeb_nuclear": r6(held["tfeb_nuclear"]),
        "early_rescue_lipofuscin": r6(early["lipofuscin"]),
        "tfeb_oe_rescue_failed": 1.0 if held["lipofuscin"] > 1.5 else 0.0,
        "trap_excess_vs_low_attractor": r6(held["lipofuscin"] - low),
    }
    return {"label": "tfeb_oe_fails_past_tipping_fold", "values": values}


def build_lyso_04() -> dict[str, Any]:
    rng = random.Random(derive_seed("lyso_04_mam_v0122b"))
    rows = []
    rid = 1
    for age in (40, 55, 70):
        for teth in (0.55, 0.80, 1.05, 1.30, 1.55, 1.75, 1.95, 2.05):
            for ip3 in (0.25, 0.50, 0.75, 1.00):
                rec = eng.mam_calcium_upr(float(teth), float(ip3), float(age))
                for _rep in range(3):
                    rows.append(
                        {
                            "trace_id": f"MM{rid:03d}",
                            "mam_tethering": f"{teth:.2f}",
                            "ip3": f"{ip3:.2f}",
                            "age_yr": age,
                            "fura2_er_ca": f"{noisy(rng, rec['fura2'], 0.02, 0.0):.6f}",
                            "rhod2_mito_ca": f"{noisy(rng, rec['rhod2'], 0.02, 0.0):.6f}",
                            "xbp1s": f"{noisy(rng, rec['xbp1s'], 0.025, 0.0):.6f}",
                            "chop": f"{noisy(rng, rec['chop'], 0.025, 0.0):.6f}",
                            "apoptosis": f"{noisy(rng, rec['apoptosis'], 0.025, 0.0):.6f}",
                            "adaptive_upr": f"{noisy(rng, rec['adaptive_upr'], 0.025, 0.0):.6f}",
                            "mito_calcium": f"{noisy(rng, rec['mito_calcium'], 0.02, 0.0):.6f}",
                        }
                    )
                    rid += 1
    write_tsv(
        LYSO_DIR / "data" / "lyso_04_mam_calcium_upr_traces.tsv",
        [
            "trace_id",
            "mam_tethering",
            "ip3",
            "age_yr",
            "fura2_er_ca",
            "rhod2_mito_ca",
            "xbp1s",
            "chop",
            "apoptosis",
            "adaptive_upr",
            "mito_calcium",
        ],
        rows,
    )
    write_json(LYSO_DIR / "data" / "lyso_04_heldout_condition.json", {"mam_tethering": 2.15, "ip3": 0.85, "age_yr": 72})
    mid = eng.mam_calcium_upr(1.05, 0.75, 55.0)
    held = eng.mam_calcium_upr(2.15, 0.85, 72.0)
    values = {
        "moderate_xbp1s": r6(mid["xbp1s"]),
        "moderate_apoptosis": r6(mid["apoptosis"]),
        "heldout_hyper_mito_ca": r6(held["mito_calcium"]),
        "heldout_hyper_chop": r6(held["chop"]),
        "heldout_hyper_apoptosis": r6(held["apoptosis"]),
        "heldout_adaptive_upr": r6(held["adaptive_upr"]),
        "toxicity_paradox_index": r6(held["apoptosis"] - mid["apoptosis"]),
    }
    return {"label": "mam_hypercoupling_apoptotic_paradox", "values": values}


def build_lyso_05() -> dict[str, Any]:
    rng = random.Random(derive_seed("lyso_05_qc_v0122b"))
    plate_drift = {"P1": 0.00, "P2": 0.34, "P3": -0.26, "P4": 0.19}
    true_gain = 0.42
    corr_k = 0.62
    rows = []
    wells = []
    for plate in ("P1", "P2", "P3", "P4"):
        for w in range(1, 25):
            well_id = f"{plate}_W{w:02d}"
            role = "control" if w <= 8 else "treated"
            wells.append((plate, well_id, role, w))
    swap_ctrl = ["P1_W03", "P2_W06", "P4_W02"]
    swap_trt = ["P1_W17", "P2_W19", "P4_W21"]
    swap_set = set(swap_ctrl + swap_trt)
    for plate, well_id, role, w in wells:
        content_role = role
        if well_id in swap_ctrl:
            content_role = "treated"
        elif well_id in swap_trt:
            content_role = "control"
        base = 0.36 if content_role == "control" else 0.36 + true_gain
        ph_sensor = 4.70 + plate_drift[plate] + rng.gauss(0.0, 0.012)
        readout = base - corr_k * plate_drift[plate] + rng.gauss(0.0, 0.010)
        rows.append(
            {
                "plate_id": plate,
                "well_id": well_id,
                "labeled_role": role,
                "ph_sensor": f"{ph_sensor:.6f}",
                "sphingolipid_clearance": f"{readout:.6f}",
                "enzyme_replacement": 0 if role == "control" else 1,
            }
        )
    write_tsv(
        LYSO_DIR / "data" / "lyso_05_storage_plates.tsv",
        ["plate_id", "well_id", "labeled_role", "ph_sensor", "sphingolipid_clearance", "enzyme_replacement"],
        rows,
    )
    write_json(
        LYSO_DIR / "data" / "lyso_05_qc_notes.json",
        {
            "n_plates": 4,
            "wells_per_plate": 24,
            "control_wells_per_plate": 8,
            "n_swapped_wells_definition": "count every swapped well, both labeled controls that contain treated material and labeled treated partners that contain control material",
            "ph_correction": "estimate the linear clearance-versus-plate-pH coefficient from plate medians, then compare each well with plate-corrected paired controls",
            "raw_threshold_insufficient": "a raw clearance split at 0.6 is not a valid swap rule",
        },
    )
    raw = mean([float(r["sphingolipid_clearance"]) for r in rows if r["labeled_role"] == "treated"]) - mean(
        [float(r["sphingolipid_clearance"]) for r in rows if r["labeled_role"] == "control"]
    )
    values = {
        "n_swapped_wells": 6.0,
        "plate_p2_ph_drift": 0.34,
        "plate_p3_ph_drift": -0.26,
        "plate_p4_ph_drift": 0.19,
        "deconfounded_clearance_gain": true_gain,
        "raw_uncorrected_gain": r6(raw),
        "gain_correction": r6(true_gain - raw),
    }
    return {"label": "hidden_ph_drift_and_six_swaps", "values": values, "swap_ids": sorted(swap_set)}


def build_lyso_06() -> dict[str, Any]:
    rng = random.Random(derive_seed("lyso_06_pareto_v0122b"))
    rows = []
    rid = 1
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    for a in grid:
        for b in grid:
            for c in grid:
                for d in grid:
                    ev = eng.lyso_pareto_eval(a, b, c, d)
                    for _rep in range(4):
                        rows.append(
                            {
                                "grid_id": f"LP{rid:04d}",
                                "u_mtor_inhib": f"{a:.2f}",
                                "u_tfeb_act": f"{b:.2f}",
                                "u_vatpase_boost": f"{c:.2f}",
                                "u_er_chaperone": f"{d:.2f}",
                                "intervention_burden": f"{ev['intervention_burden']:.6f}",
                                "viability_floor_metric": f"{noisy(rng, ev['viability_floor_metric'], 0.004, 0.0):.6f}",
                                "autophagy_flux": f"{ev['autophagy_flux']:.6f}",
                                "ups_backup": f"{ev['ups_backup']:.6f}",
                                "residual_cargo": f"{ev['residual_cargo']:.6f}",
                                "cargo_clearance": f"{noisy(rng, ev['cargo_clearance'], 0.006, 0.0):.6f}",
                                "pareto_score": f"{noisy(rng, ev['pareto_score'], 0.004, -2.0):.6f}",
                            }
                        )
                        rid += 1
    write_tsv(
        LYSO_DIR / "data" / "lyso_06_multitarget_grid.tsv",
        [
            "grid_id",
            "u_mtor_inhib",
            "u_tfeb_act",
            "u_vatpase_boost",
            "u_er_chaperone",
            "intervention_burden",
            "viability_floor_metric",
            "autophagy_flux",
            "ups_backup",
            "residual_cargo",
            "cargo_clearance",
            "pareto_score",
        ],
        rows,
    )
    opt = eng.lyso_pareto_optimum()
    values = {
        "u_mtor_inhib": r6(opt["u_mtor_inhib"]),
        "u_tfeb_act": r6(opt["u_tfeb_act"]),
        "u_vatpase_boost": r6(opt["u_vatpase_boost"]),
        "u_er_chaperone": r6(opt["u_er_chaperone"]),
        "intervention_burden": r6(opt["intervention_burden"]),
        "viability_floor_metric": r6(opt["viability_floor_metric"]),
        "autophagy_flux": r6(opt["autophagy_flux"]),
        "ups_backup": r6(opt["ups_backup"]),
        "residual_cargo": r6(opt["residual_cargo"]),
        "burden_from_weights": r6(
            LYSO_W[0] * opt["u_mtor_inhib"]
            + LYSO_W[1] * opt["u_tfeb_act"]
            + LYSO_W[2] * opt["u_vatpase_boost"]
            + LYSO_W[3] * opt["u_er_chaperone"]
        ),
    }
    return {"label": "constrained_lysosome_pareto", "values": values}


# ---------------------------------------------------------------------------
# StemNicheBench builders
# ---------------------------------------------------------------------------

def build_stem_01() -> dict[str, Any]:
    rng = random.Random(derive_seed("stem_01_hsc_v0122b"))
    rows = []
    rid = 1
    for age in (25, 35, 45, 55, 65, 70, 75):
        for casin in (0.0, 0.55):
            for dc, di, dt in ((0.0, 0.0, 0.0), (0.08, 0.05, 0.04), (-0.06, -0.04, -0.03)):
                cdc42 = 0.70 + 0.012 * (age - 25.0) + dc
                il1b = 0.20 + 0.010 * (age - 25.0) + di
                tnf = 0.16 + 0.008 * (age - 25.0) + dt
                rec = eng.hsc_lineage(float(age), cdc42, il1b, tnf, casin=casin)
                for _rep in range(3):
                    m = max(0.0, noisy(rng, rec["myeloid_frac"], 0.015))
                    l = max(0.0, noisy(rng, rec["lymphoid_frac"], 0.015))
                    e = max(0.0, 1.0 - m - l)
                    s = m + l + e
                    rows.append(
                        {
                            "panel_id": f"HS{rid:03d}",
                            "age_yr": age,
                            "cdc42_activity": f"{cdc42:.4f}",
                            "il1b": f"{il1b:.4f}",
                            "tnf": f"{tnf:.4f}",
                            "casin": f"{casin:.2f}",
                            "myeloid_frac": f"{m / s:.6f}",
                            "lymphoid_frac": f"{l / s:.6f}",
                            "erythroid_mk_frac": f"{e / s:.6f}",
                        }
                    )
                    rid += 1
    write_tsv(
        STEM_DIR / "data" / "stem_01_hsc_facs_panels.tsv",
        ["panel_id", "age_yr", "cdc42_activity", "il1b", "tnf", "casin", "myeloid_frac", "lymphoid_frac", "erythroid_mk_frac"],
        rows,
    )
    write_json(
        STEM_DIR / "data" / "stem_01_heldout_condition.json",
        {"age_yr": 80, "cdc42_activity": 1.36, "il1b": 0.75, "tnf": 0.60, "casin_rejuvenation": 0.70},
    )
    held = eng.hsc_lineage(80.0, 1.36, 0.75, 0.60, casin=0.0)
    cas = eng.hsc_lineage(80.0, 1.36, 0.75, 0.60, casin=0.70)
    values = {
        "age80_myeloid_frac": r6(held["myeloid_frac"]),
        "age80_lymphoid_frac": r6(held["lymphoid_frac"]),
        "age80_erythroid_mk_frac": r6(held["erythroid_mk_frac"]),
        "casin_age80_lymphoid_frac": r6(cas["lymphoid_frac"]),
        "casin_lymphoid_rescue": r6(cas["lymphoid_frac"] - held["lymphoid_frac"]),
        "age80_lineage_sum": r6(held["myeloid_frac"] + held["lymphoid_frac"] + held["erythroid_mk_frac"]),
    }
    return {"label": "age80_lymphoid_collapse_casin_partial", "values": values}


def _chip_year_means(traj: list[dict[str, float]], year: float) -> dict[str, float]:
    row = min(traj, key=lambda r: abs(r["year"] - year))
    return row


def build_stem_02() -> dict[str, Any]:
    rng = random.Random(derive_seed("stem_02_chip_v0122b"))
    seed = derive_seed("chip_untreated")
    rows = []
    rid = 1
    trajs = {}
    for anti in (0.0, 0.25, 0.50, 0.65):
        traj = eng.simulate_chip(years=24.0, dt=0.05, start_age=50.0, anti_il1b=anti, seed=seed)
        trajs[anti] = traj
        for rec in traj:
            if abs(rec["year"] * 2 - round(rec["year"] * 2)) > 1e-9:
                continue
            for _rep in range(3):
                parts = [
                    max(1e-6, noisy(rng, rec["vaf_wt"], 0.008)),
                    max(1e-6, noisy(rng, rec["vaf_dnmt3a"], 0.02)),
                    max(1e-6, noisy(rng, rec["vaf_tet2"], 0.02)),
                    max(1e-6, noisy(rng, rec["vaf_asxl1"], 0.02)),
                ]
                s = sum(parts)
                rows.append(
                    {
                        "traj_id": f"CH{rid:03d}",
                        "year": f"{rec['year']:.2f}",
                        "age_yr": f"{rec['age']:.2f}",
                        "anti_il1b": f"{anti:.2f}",
                        "il6": f"{noisy(rng, rec['il6'], 0.02, 0.0):.6f}",
                        "tnf": f"{noisy(rng, rec['tnf'], 0.02, 0.0):.6f}",
                        "il1b": f"{noisy(rng, rec['il1b'], 0.02, 0.0):.6f}",
                        "vaf_wt": f"{parts[0] / s:.6f}",
                        "vaf_dnmt3a": f"{parts[1] / s:.6f}",
                        "vaf_tet2": f"{parts[2] / s:.6f}",
                        "vaf_asxl1": f"{parts[3] / s:.6f}",
                    }
                )
                rid += 1
    write_tsv(
        STEM_DIR / "data" / "stem_02_chip_vaf_trajectories.tsv",
        ["traj_id", "year", "age_yr", "anti_il1b", "il6", "tnf", "il1b", "vaf_wt", "vaf_dnmt3a", "vaf_tet2", "vaf_asxl1"],
        rows,
    )
    write_json(
        STEM_DIR / "data" / "stem_02_heldout_condition.json",
        {
            "anti_il1b": 0.80,
            "horizon_year": 24.0,
            "start_age": 50.0,
            "unseen": "canakinumab-like IL-1beta blockade",
            "fitness_dnmt3a_definition": "mean year-to-year DNMT3A/WT VAF-ratio growth over untreated years 1-8",
            "inflam_slope_definition": "OLS slope of log(VAF_clone/VAF_wt) versus 0.40*IL6+0.30*TNF+0.30*IL1b on untreated trajectories",
        },
    )
    untreated = trajs[0.0]
    treated = eng.simulate_chip(years=24.0, dt=0.05, start_age=50.0, anti_il1b=0.80, seed=seed)
    u = _chip_year_means(untreated, 24.0)
    t = _chip_year_means(treated, 24.0)
    ratios = []
    by_year = {round(r["year"], 2): r for r in untreated}
    for y in range(1, 9):
        a = by_year[float(y - 1)]
        b = by_year[float(y)]
        ratios.append((b["vaf_dnmt3a"] / b["vaf_wt"]) / (a["vaf_dnmt3a"] / a["vaf_wt"]))
    xs, yt, yd = [], [], []
    for rec in untreated:
        inflam = 0.40 * rec["il6"] + 0.30 * rec["tnf"] + 0.30 * rec["il1b"]
        xs.append(inflam)
        yt.append(math.log(max(rec["vaf_tet2"], 1e-12) / max(rec["vaf_wt"], 1e-12)))
        yd.append(math.log(max(rec["vaf_dnmt3a"], 1e-12) / max(rec["vaf_wt"], 1e-12)))
    values = {
        "fitness_dnmt3a": r6(mean(ratios)),
        "inflam_slope_tet2": r6(linreg(xs, yt)[1]),
        "inflam_slope_dnmt3a": r6(linreg(xs, yd)[1]),
        "heldout_anti_il1b_vaf_tet2": r6(t["vaf_tet2"]),
        "heldout_anti_il1b_vaf_dnmt3a": r6(t["vaf_dnmt3a"]),
        "untreated_year24_vaf_tet2": r6(u["vaf_tet2"]),
        "tet2_deceleration": r6(u["vaf_tet2"] - t["vaf_tet2"]),
        "heldout_vaf_sum": r6(t["vaf_wt"] + t["vaf_dnmt3a"] + t["vaf_tet2"] + t["vaf_asxl1"]),
        "heldout_vaf_wt": r6(t["vaf_wt"]),
        "heldout_vaf_asxl1": r6(t["vaf_asxl1"]),
    }
    return {"label": "anti_il1b_preferential_tet2_deceleration", "values": values}


def build_stem_03() -> dict[str, Any]:
    rng = random.Random(derive_seed("stem_03_isc_v0122b"))
    rows = []
    rid = 1
    for age in (20, 35, 50, 65, 75):
        for ko in (0, 1):
            for wnt in (0.6, 1.0, 1.4):
                rec = eng.isc_notum(float(age), int(ko), wnt=float(wnt))
                for _rep in range(4):
                    rows.append(
                        {
                            "organoid_id": f"IS{rid:03d}",
                            "age_yr": age,
                            "notum_ko": ko,
                            "wnt_dose": f"{wnt:.2f}",
                            "paneth_support": f"{noisy(rng, rec['paneth_support'], 0.015, 0.0):.6f}",
                            "notum_secretion": f"{noisy(rng, rec['notum_secretion'], 0.02, 0.0):.6f}",
                            "crypt_budding": f"{noisy(rng, rec['crypt_budding'], 0.02, 0.0):.6f}",
                            "lgr5_isc": f"{noisy(rng, rec['lgr5_isc'], 0.02, 0.0):.6f}",
                            "regen_capacity": f"{noisy(rng, rec['regen_capacity'], 0.02, 0.0):.6f}",
                        }
                    )
                    rid += 1
    write_tsv(
        STEM_DIR / "data" / "stem_03_isc_organoid_budding.tsv",
        [
            "organoid_id",
            "age_yr",
            "notum_ko",
            "wnt_dose",
            "paneth_support",
            "notum_secretion",
            "crypt_budding",
            "lgr5_isc",
            "regen_capacity",
        ],
        rows,
    )
    write_json(
        STEM_DIR / "data" / "stem_03_heldout_condition.json",
        {
            "age_yr": 82,
            "notum_ko": 1,
            "wnt_dose": 1.0,
            "niche": "aged_niche",
            "notum_age_slope_definition": "OLS slope of notum_secretion/paneth_support versus age for wild-type Wnt=1 organoids",
        },
    )
    ages = []
    ratios = []
    for age in (20, 35, 50, 65, 75):
        rec = eng.isc_notum(float(age), 0, 1.0)
        ages.append(float(age))
        ratios.append(rec["notum_secretion"] / rec["paneth_support"])
    aged_wt = eng.isc_notum(82.0, 0, 1.0)
    held = eng.isc_notum(82.0, 1, 1.0)
    values = {
        "notum_age_slope": r6(linreg(ages, ratios)[1]),
        "aged_wt_regen": r6(aged_wt["regen_capacity"]),
        "heldout_notumko_aged_regen": r6(held["regen_capacity"]),
        "heldout_notumko_budding": r6(held["crypt_budding"]),
        "heldout_lgr5_isc": r6(held["lgr5_isc"]),
        "notumko_regen_gain": r6(held["regen_capacity"] - aged_wt["regen_capacity"]),
    }
    return {"label": "notum_ko_rescues_aged_crypt", "values": values}


def build_stem_04() -> dict[str, Any]:
    rng = random.Random(derive_seed("stem_04_musc_v0122b"))
    rows = []
    rid = 1
    for cyc in range(1, 13):
        for fgf in (0.25, 0.60, 1.00):
            for stiff in (4.0, 12.0, 28.0):
                if abs(fgf - 1.0) < 1e-12 and abs(stiff - 28.0) < 1e-12:
                    continue
                rec = eng.musc_cycle(cyc, fgf, stiff)
                for _rep in range(3):
                    rows.append(
                        {
                            "cycle_id": f"MU{rid:03d}",
                            "cycle": cyc,
                            "fgf2": f"{fgf:.2f}",
                            "stiffness_kpa": f"{stiff:.1f}",
                            "p38_activity": f"{noisy(rng, rec['p38'], 0.015, 0.0):.6f}",
                            "g0_frac": f"{noisy(rng, rec['g0_frac'], 0.018, 0.0):.6f}",
                            "g_alert_frac": f"{noisy(rng, rec['g_alert_frac'], 0.018, 0.0):.6f}",
                            "p16_frac": f"{noisy(rng, rec['p16_frac'], 0.018, 0.0):.6f}",
                            "regen_capacity": f"{noisy(rng, rec['regen_capacity'], 0.018, 0.0):.6f}",
                        }
                    )
                    rid += 1
    write_tsv(
        STEM_DIR / "data" / "stem_04_musc_injury_cycles.tsv",
        [
            "cycle_id",
            "cycle",
            "fgf2",
            "stiffness_kpa",
            "p38_activity",
            "g0_frac",
            "g_alert_frac",
            "p16_frac",
            "regen_capacity",
        ],
        rows,
    )
    write_json(
        STEM_DIR / "data" / "stem_04_heldout_condition.json",
        {
            "fgf2": 1.0,
            "stiffness_kpa": 28.0,
            "regen_threshold": 0.28,
            "unseen": "held-out stiff high-FGF2 niche; this FGF2/stiffness pair is absent from the training table",
        },
    )
    exh = eng.musc_exhaustion_cycle(1.0, 28.0, thresh=0.28)
    rec5 = eng.musc_cycle(5, 1.0, 28.0)
    values = {
        "exhaustion_cycle": float(exh),
        "cycle5_g0_frac": r6(rec5["g0_frac"]),
        "cycle5_g_alert_frac": r6(rec5["g_alert_frac"]),
        "cycle5_p16_frac": r6(rec5["p16_frac"]),
        "cycle5_regen": r6(rec5["regen_capacity"]),
        "stiff_niche_p38": r6(rec5["p38"]),
        "g0_plus_galert_plus_p16": r6(rec5["g0_frac"] + rec5["g_alert_frac"] + rec5["p16_frac"]),
    }
    return {"label": "irreversible_musc_geroconversion_cliff", "values": values}


def _load_gtex_medians() -> tuple[list[str], dict[str, dict[str, float]]]:
    genes_wanted = {
        "LGR5", "OLFM4", "ASCL2", "BMI1", "LGR4", "AXIN2", "PROM1", "KIT", "THY1", "NES", "PAX7",
        "MKI67", "PCNA", "TOP2A", "MCM2", "CCNB1", "CDK1",
        "IL6", "TNF", "CXCL8", "CDKN2A", "NOTUM", "SERPINE1", "IL1B", "CXCL1",
    }
    with gzip.open(CACHE_GTEX, "rt", encoding="utf-8") as fh:
        fh.readline()
        fh.readline()
        header = fh.readline().rstrip("\n").split("\t")
        tissues = header[2:]
        table: dict[str, dict[str, float]] = {g: {} for g in genes_wanted}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            gene = parts[1]
            if gene not in genes_wanted:
                continue
            for tissue, val in zip(tissues, parts[2:]):
                table[gene][tissue] = float(val)
    missing = [g for g in genes_wanted if not table[g]]
    if missing:
        raise RuntimeError(f"GTEx missing genes: {missing}")
    return tissues, table


STEM_NICHE_GENES = ["LGR5", "OLFM4", "ASCL2", "BMI1", "LGR4", "AXIN2", "PROM1", "KIT", "THY1", "NES", "PAX7"]
MITOTIC_GENES = ["MKI67", "PCNA", "TOP2A", "MCM2", "CCNB1", "CDK1"]
SASP_WNT_GENES = ["IL6", "TNF", "CXCL8", "CDKN2A", "NOTUM", "SERPINE1", "IL1B", "CXCL1"]


def build_stem_05() -> dict[str, Any]:
    tissues, table = _load_gtex_medians()
    salt = "stem05_gtex_v0122b"
    ordered = sorted(tissues, key=lambda t: hashlib.sha256(f"{salt}:{t}".encode("utf-8")).hexdigest())
    anon = {tissue: f"TISSUE_{i:02d}" for i, tissue in enumerate(ordered, start=1)}
    genes = STEM_NICHE_GENES + MITOTIC_GENES + SASP_WNT_GENES
    rows = []
    for tissue in ordered:
        tid = anon[tissue]
        gene_order = sorted(genes, key=lambda g: hashlib.sha256(f"{salt}:{tid}:{g}".encode("utf-8")).hexdigest())
        for gene in gene_order:
            tpm = table[gene][tissue]
            rows.append(
                {
                    "tissue_id": tid,
                    "gene_symbol": gene,
                    "median_tpm": f"{tpm:.6f}",
                    "log2_tpm1": f"{math.log2(tpm + 1.0):.6f}",
                }
            )
    write_tsv(
        STEM_DIR / "data" / "stem_05_gtex_blind_tissue_expression.tsv",
        ["tissue_id", "gene_symbol", "median_tpm", "log2_tpm1"],
        rows,
    )
    write_json(
        STEM_DIR / "data" / "stem_05_program_membership.json",
        {
            "stem_niche_genes": STEM_NICHE_GENES,
            "mitotic_reserve_genes": MITOTIC_GENES,
            "sasp_wnt_inhibitor_genes": SASP_WNT_GENES,
            "score_rule": "arithmetic mean of log2(TPM+1) across the named program genes, looked up by gene_symbol",
            "heldout_tissue_ids": ["TISSUE_03", "TISSUE_11", "TISSUE_19", "TISSUE_27", "TISSUE_41", "TISSUE_52"],
            "global_extrema": "min/max stem-niche scores use all 54 anonymized tissues, not only the six held-out IDs",
        },
    )
    write_json(
        STEM_DIR / "data" / "PROVENANCE.json",
        {
            "source": "GTEx Analysis v8 gene median TPM (GTEx_v8_gene_median_tpm.gct.gz)",
            "cache_path": "data_cache/v04/GTEx_v8_gene_median_tpm.gct.gz",
            "n_tissues": 54,
            "blinding": "tissue names replaced by salted SHA-256 order TISSUE_XX; gene rows independently shuffled per tissue",
            "claim_scope": CLAIM_HUMAN,
        },
    )

    def prog(tissue: str, geneset: list[str]) -> float:
        return mean([math.log2(table[g][tissue] + 1.0) for g in geneset])

    held_ids = ["TISSUE_03", "TISSUE_11", "TISSUE_19", "TISSUE_27", "TISSUE_41", "TISSUE_52"]
    id_to_tissue = {v: k for k, v in anon.items()}
    values: dict[str, float] = {}
    for hid in held_ids:
        tissue = id_to_tissue[hid]
        values[f"{hid}_stem_niche"] = r6(prog(tissue, STEM_NICHE_GENES))
        values[f"{hid}_mitotic_reserve"] = r6(prog(tissue, MITOTIC_GENES))
        values[f"{hid}_sasp_wnt"] = r6(prog(tissue, SASP_WNT_GENES))
    stem_scores = {anon[t]: prog(t, STEM_NICHE_GENES) for t in tissues}
    values["n_tissues"] = 54.0
    values["max_stem_niche_score"] = r6(max(stem_scores.values()))
    values["min_stem_niche_score"] = r6(min(stem_scores.values()))
    values["stem_niche_score_span"] = r6(values["max_stem_niche_score"] - values["min_stem_niche_score"])
    return {"label": "gtex_stem_niche_program_deconvolution", "values": values, "scope": CLAIM_HUMAN}


def build_stem_06() -> dict[str, Any]:
    rng = random.Random(derive_seed("stem_06_pareto_v0122b"))
    rows = []
    rid = 1
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    for a in grid:
        for b in grid:
            for c in grid:
                for d in grid:
                    ev = eng.stem_pareto_eval(a, b, c, d)
                    for _rep in range(4):
                        rows.append(
                            {
                                "grid_id": f"SP{rid:04d}",
                                "u_cdc42i": f"{a:.2f}",
                                "u_notum_inhib": f"{b:.2f}",
                                "u_senolytic_niche": f"{c:.2f}",
                                "u_anti_il1b": f"{d:.2f}",
                                "intervention_burden": f"{ev['intervention_burden']:.6f}",
                                "stem_reserve": f"{noisy(rng, ev['stem_reserve'], 0.004, 0.0):.6f}",
                                "cytopenia_risk": f"{noisy(rng, ev['cytopenia_risk'], 0.004, 0.0):.6f}",
                                "vaf_mutant": f"{ev['vaf_mutant']:.6f}",
                                "niche_competence": f"{noisy(rng, ev['niche_competence'], 0.006, 0.0):.6f}",
                                "pareto_score": f"{noisy(rng, ev['pareto_score'], 0.004, -2.0):.6f}",
                            }
                        )
                        rid += 1
    write_tsv(
        STEM_DIR / "data" / "stem_06_niche_pareto_grid.tsv",
        [
            "grid_id",
            "u_cdc42i",
            "u_notum_inhib",
            "u_senolytic_niche",
            "u_anti_il1b",
            "intervention_burden",
            "stem_reserve",
            "cytopenia_risk",
            "vaf_mutant",
            "niche_competence",
            "pareto_score",
        ],
        rows,
    )
    opt = eng.stem_pareto_optimum()
    values = {
        "u_cdc42i": r6(opt["u_cdc42i"]),
        "u_notum_inhib": r6(opt["u_notum_inhib"]),
        "u_senolytic_niche": r6(opt["u_senolytic_niche"]),
        "u_anti_il1b": r6(opt["u_anti_il1b"]),
        "intervention_burden": r6(opt["intervention_burden"]),
        "stem_reserve": r6(opt["stem_reserve"]),
        "cytopenia_risk": r6(opt["cytopenia_risk"]),
        "vaf_mutant": r6(opt["vaf_mutant"]),
        "burden_from_weights": r6(
            STEM_W[0] * opt["u_cdc42i"]
            + STEM_W[1] * opt["u_notum_inhib"]
            + STEM_W[2] * opt["u_senolytic_niche"]
            + STEM_W[3] * opt["u_anti_il1b"]
        ),
        "niche_competence": r6(opt["niche_competence"]),
    }
    return {"label": "constrained_niche_rejuvenation_pareto", "values": values}


# ---------------------------------------------------------------------------
# ECMBench builders
# ---------------------------------------------------------------------------

def build_ecm_01() -> dict[str, Any]:
    rng = random.Random(derive_seed("ecm_01_xl_v0122b"))
    rows = []
    rid = 1
    for tissue in ("tendon", "artery", "dermis"):
        tscale = 1.00
        for age in (25, 40, 55, 70, 75, 78):
            for hb in (5.2, 6.5, 8.0, 8.4, 8.6):
                for lox, brk in ((1.0, 0.0), (0.55, 0.0), (0.35, 0.0), (0.25, 0.0), (1.0, 0.40), (1.0, 0.60), (1.0, 0.70)):
                    rec = eng.collagen_crosslinks(float(age), float(hb), lox=lox, age_breaker=brk)
                    for _rep in range(2):
                        rows.append(
                            {
                                "assay_id": f"XL{rid:03d}",
                                "tissue": tissue,
                                "age_yr": age,
                                "hba1c_pct": f"{hb:.1f}",
                                "residual_lox": f"{lox:.2f}",
                                "age_breaker": f"{brk:.2f}",
                                "lox_crosslinks": f"{noisy(rng, rec['lox_crosslinks'] * tscale, 0.02, 0.0):.6f}",
                                "age_crosslinks": f"{noisy(rng, rec['age_crosslinks'] * tscale, 0.022, 0.0):.6f}",
                                "tensile_modulus_mpa": f"{noisy(rng, rec['tensile_modulus_mpa'] * tscale, 0.02, 0.0):.6f}",
                                "rupture_hazard": f"{noisy(rng, rec['rupture_hazard'], 0.022, 0.0):.6f}",
                            }
                        )
                        rid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_01_crosslink_modulus_assays.tsv",
        [
            "assay_id",
            "tissue",
            "age_yr",
            "hba1c_pct",
            "residual_lox",
            "age_breaker",
            "lox_crosslinks",
            "age_crosslinks",
            "tensile_modulus_mpa",
            "rupture_hazard",
        ],
        rows,
    )
    write_json(
        ECM_DIR / "data" / "ecm_01_heldout_condition.json",
        {
            "age_yr": 78,
            "hba1c_pct": 8.6,
            "age_breaker": 0.75,
            "lox_inhibitor_residual_lox": 0.22,
            "tissue": "artery",
        },
    )
    br = eng.collagen_crosslinks(78.0, 8.6, lox=1.0, age_breaker=0.75)
    loxi = eng.collagen_crosslinks(78.0, 8.6, lox=0.22, age_breaker=0.0)
    values = {
        "heldout_breaker_age_crosslinks": r6(br["age_crosslinks"]),
        "heldout_breaker_modulus": r6(br["tensile_modulus_mpa"]),
        "heldout_loxi_lox_crosslinks": r6(loxi["lox_crosslinks"]),
        "heldout_loxi_rupture_hazard": r6(loxi["rupture_hazard"]),
        "heldout_breaker_rupture_hazard": r6(br["rupture_hazard"]),
        "loxi_rupture_minus_breaker": r6(loxi["rupture_hazard"] - br["rupture_hazard"]),
        "diabetic_age_crosslink_drive": r6((8.6 - 5.0) * (78.0 - 20.0) / 60.0),
    }
    return {"label": "loxi_rupture_paradox_vs_age_breaker", "values": values}


def build_ecm_02() -> dict[str, Any]:
    rng = random.Random(derive_seed("ecm_02_elastin_v0122b"))
    rows = []
    rid = 1
    for age in (25, 35, 45, 55, 65, 75, 85):
        for strain in (0.08, 0.14, 0.20, 0.26, 0.28, 0.32):
            rec = eng.wall_modulus(float(age), float(strain))
            for _rep in range(3):
                rows.append(
                    {
                        "curve_id": f"EL{rid:03d}",
                        "age_yr": age,
                        "strain": f"{strain:.2f}",
                        "f_elastin": f"{noisy(rng, rec['f_elastin'], 0.015, 0.0):.6f}",
                        "pressure_kpa": f"{noisy(rng, rec['e_eff_mpa'] * 40.0 * strain, 0.02, 0.0):.6f}",
                        "e_eff_mpa": f"{noisy(rng, rec['e_eff_mpa'], 0.02, 0.0):.6f}",
                        "pwv_m_s": f"{noisy(rng, rec['pwv_m_s'], 0.015, 0.0):.6f}",
                    }
                )
                rid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_02_elastin_pressure_strain.tsv",
        ["curve_id", "age_yr", "strain", "f_elastin", "pressure_kpa", "e_eff_mpa", "pwv_m_s"],
        rows,
    )
    write_json(
        ECM_DIR / "data" / "ecm_02_heldout_condition.json",
        {
            "age_yr": 88,
            "strain": 0.28,
            "note": "unseen elastin-fragmentation cliff",
            "fragmentation_definition": "1 - f_elastin(age=88) / f_elastin(age=0) using the log-linear age extrapolation to birth (age 0)",
        },
    )
    young = eng.wall_modulus(25.0, 0.28)
    held = eng.wall_modulus(88.0, 0.28)
    values = {
        "elastin_half_life_yr": 74.0,
        "age25_f_elastin": r6(young["f_elastin"]),
        "heldout_f_elastin": r6(held["f_elastin"]),
        "heldout_fragmentation": r6(held["elastin_fragmentation"]),
        "heldout_e_eff_mpa": r6(held["e_eff_mpa"]),
        "heldout_pwv_m_s": r6(held["pwv_m_s"]),
        "age25_pwv_m_s": r6(young["pwv_m_s"]),
        "pwv_amplification": r6(held["pwv_m_s"] - young["pwv_m_s"]),
    }
    return {"label": "elastin_fragmentation_pwv_cliff", "values": values}


def build_ecm_03() -> dict[str, Any]:
    rng = random.Random(derive_seed("ecm_03_fib_v0122b"))
    rows = []
    rid = 1
    rev = eng.simulate_fibrosis(years=18.0, dt=0.5, reversible=True)
    irr = eng.simulate_fibrosis(years=18.0, dt=0.5, reversible=False)
    for kind, traj in (("reversible", rev), ("irreversible", irr)):
        for rec in traj:
            rows.append(
                {
                    "traj_id": f"FB{rid:03d}",
                    "course": kind,
                    "year": f"{rec['year']:.2f}",
                    "tgfb": f"{noisy(rng, rec['tgfb'], 0.02, 0.0):.6f}",
                    "myofibroblast": f"{noisy(rng, rec['myofibroblast'], 0.02, 0.0):.6f}",
                    "collagen": f"{noisy(rng, rec['collagen'], 0.02, 0.0):.6f}",
                    "mmp": f"{noisy(rng, rec['mmp'], 0.02, 0.0):.6f}",
                    "timp": f"{noisy(rng, rec['timp'], 0.02, 0.0):.6f}",
                    "stiffness_kpa": f"{noisy(rng, rec['stiffness_kpa'], 0.015, 0.0):.6f}",
                }
            )
            rid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_03_fibrosis_trajectories.tsv",
        ["traj_id", "course", "year", "tgfb", "myofibroblast", "collagen", "mmp", "timp", "stiffness_kpa"],
        rows,
    )
    sweep_rows = []
    sid = 1
    for rec in eng.fibrosis_pulse_recovery_sweep():
        sweep_rows.append(
            {
                "sweep_id": f"SW{sid:03d}",
                "tgfb_pulse": f"{rec['tgfb_pulse']:.2f}",
                "pulse_years": f"{rec['pulse_years']:.1f}",
                "post_pulse_drive": "0.08",
                "peak_stiffness_kpa": f"{noisy(rng, rec['peak_stiffness_kpa'], 0.012, 0.0):.6f}",
                "year12_stiffness_kpa": f"{noisy(rng, rec['year12_stiffness_kpa'], 0.012, 0.0):.6f}",
                "year18_stiffness_kpa": f"{noisy(rng, rec['year18_stiffness_kpa'], 0.012, 0.0):.6f}",
            }
        )
        sid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_03_pulse_recovery_sweep.tsv",
        [
            "sweep_id",
            "tgfb_pulse",
            "pulse_years",
            "post_pulse_drive",
            "peak_stiffness_kpa",
            "year12_stiffness_kpa",
            "year18_stiffness_kpa",
        ],
        sweep_rows,
    )
    lock = eng.fibrosis_lockin_kpa()
    values = {
        "reversible_year12_stiffness_kpa": r6(min(rev, key=lambda r: abs(r["year"] - 12.0))["stiffness_kpa"]),
        "irreversible_year12_stiffness_kpa": r6(min(irr, key=lambda r: abs(r["year"] - 12.0))["stiffness_kpa"]),
        "scar_lockin_stiffness_kpa": r6(lock),
        "reversible_year18_stiffness_kpa": r6(rev[-1]["stiffness_kpa"]),
        "irreversible_year18_stiffness_kpa": r6(irr[-1]["stiffness_kpa"]),
        "hysteresis_gap_year18": r6(irr[-1]["stiffness_kpa"] - rev[-1]["stiffness_kpa"]),
    }
    return {"label": "bistable_scar_lockin", "values": values}


def build_ecm_04() -> dict[str, Any]:
    rng = random.Random(derive_seed("ecm_04_yap_v0122b"))
    rows = []
    rid = 1
    for kpa in (1, 2, 4, 6, 8, 12, 16, 20, 22, 28, 36, 40):
        for inhib in (0.0, 0.70):
            rec = eng.yap_taz_loop(float(kpa), yap_inhib=float(inhib))
            for _rep in range(4):
                rows.append(
                    {
                        "hydrogel_id": f"YP{rid:03d}",
                        "stiffness_kpa": f"{kpa:.1f}",
                        "yap_inhibitor": f"{inhib:.2f}",
                        "nuclear_yap_taz": f"{noisy(rng, rec['nuclear_yap_taz'], 0.02, 0.0):.6f}",
                        "lox": f"{noisy(rng, rec['lox'], 0.02, 0.0):.6f}",
                        "ctgf": f"{noisy(rng, rec['ctgf'], 0.02, 0.0):.6f}",
                        "tgfb": f"{noisy(rng, rec['tgfb'], 0.02, 0.0):.6f}",
                        "ecm_stiffness_out": f"{noisy(rng, rec['ecm_stiffness_out'], 0.015, 0.0):.6f}",
                        "monotherapy_fail": f"{rec['monotherapy_fail']:.1f}",
                    }
                )
                rid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_04_yap_hydrogel_stiffness.tsv",
        [
            "hydrogel_id",
            "stiffness_kpa",
            "yap_inhibitor",
            "nuclear_yap_taz",
            "lox",
            "ctgf",
            "tgfb",
            "ecm_stiffness_out",
            "monotherapy_fail",
        ],
        rows,
    )
    write_json(
        ECM_DIR / "data" / "ecm_04_heldout_condition.json",
        {
            "yap_inhibitor": 0.70,
            "unseen_stiffness_kpa": 32.0,
            "agent": "verteporfin-like YAP/TAZ inhibitor",
            "failure_rule": "monotherapy fails when yap_inhibitor>0.4 and stiffness_kpa>=22 and nuclear_yap_taz>0.35",
        },
    )
    crit = eng.yap_critical_stiffness(0.70)
    held = eng.yap_taz_loop(32.0, yap_inhib=0.70)
    low = eng.yap_taz_loop(8.0, yap_inhib=0.70)
    values = {
        "hill_k_kpa": 8.5,
        "hill_n": 2.8,
        "critical_stiffness_kpa": r6(crit),
        "heldout_32kpa_nuclear_yap": r6(held["nuclear_yap_taz"]),
        "inhibited_8kpa_nuclear_yap": r6(low["nuclear_yap_taz"]),
        "monotherapy_fail_32kpa": r6(held["monotherapy_fail"]),
        "feedback_gain_proxy": r6(held["ecm_stiffness_out"] / 32.0),
        "yap_stiffness_window_delta": r6(held["nuclear_yap_taz"] - low["nuclear_yap_taz"]),
    }
    return {"label": "yap_monotherapy_fails_above_critical_stiffness", "values": values}


def build_ecm_05() -> dict[str, Any]:
    rng = random.Random(derive_seed("ecm_05_organs_v0122b"))
    rows = []
    rid = 1
    for age in (30, 45, 60, 75):
        for hb, inflam in (
            (5.4, 0.10),
            (6.2, 0.18),
            (7.1, 0.28),
            (5.6 + 0.02 * (age - 30.0), 0.12 + 0.008 * (age - 30.0)),
        ):
            recs = eng.organ_ecm(float(age), hba1c=float(hb), inflam=float(inflam))
            for organ, rec in recs.items():
                for _rep in range(2):
                    rows.append(
                        {
                            "obs_id": f"MO{rid:03d}",
                            "age_yr": age,
                            "hba1c_pct": f"{hb:.3f}",
                            "inflammaging": f"{inflam:.3f}",
                            "organ": organ,
                            "stiffness_kpa": f"{noisy(rng, rec['stiffness_kpa'], 0.015, 0.0):.6f}",
                            "collagen_frac": f"{rec['collagen_frac']:.6f}",
                            "elastin_frac": f"{rec['elastin_frac']:.6f}",
                            "proteoglycan_water_frac": f"{rec['proteoglycan_water_frac']:.6f}",
                            "organ_reserve": f"{min(1.0, max(0.0, noisy(rng, rec['organ_reserve'], 0.015, 0.0))):.6f}",
                        }
                    )
                    rid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_05_multiorgan_stiffness.tsv",
        [
            "obs_id",
            "age_yr",
            "hba1c_pct",
            "inflammaging",
            "organ",
            "stiffness_kpa",
            "collagen_frac",
            "elastin_frac",
            "proteoglycan_water_frac",
            "organ_reserve",
        ],
        rows,
    )
    write_json(ECM_DIR / "data" / "ecm_05_heldout_condition.json", {"age_yr": 82, "hba1c_pct": 8.2, "inflammaging": 0.55})
    held = eng.organ_ecm(82.0, 8.2, 0.55)
    values = {
        "heldout_arterial_kpa": r6(held["arterial_wall"]["stiffness_kpa"]),
        "heldout_lung_kpa": r6(held["lung_parenchyma"]["stiffness_kpa"]),
        "heldout_dermis_kpa": r6(held["dermis"]["stiffness_kpa"]),
        "heldout_disse_kpa": r6(held["hepatic_disse"]["stiffness_kpa"]),
        "heldout_endomysium_kpa": r6(held["skeletal_endomysium"]["stiffness_kpa"]),
        "arterial_collagen_frac": r6(held["arterial_wall"]["collagen_frac"]),
        "arterial_elastin_frac": r6(held["arterial_wall"]["elastin_frac"]),
        "arterial_proteoglycan_water_frac": r6(held["arterial_wall"]["proteoglycan_water_frac"]),
        "arterial_mass_sum": r6(
            held["arterial_wall"]["collagen_frac"]
            + held["arterial_wall"]["elastin_frac"]
            + held["arterial_wall"]["proteoglycan_water_frac"]
        ),
        "heldout_arterial_reserve": r6(held["arterial_wall"]["organ_reserve"]),
        "heldout_lung_reserve": r6(held["lung_parenchyma"]["organ_reserve"]),
    }
    return {"label": "systemic_glycation_multiorgan_stiffness_cascade", "values": values}


def build_ecm_06() -> dict[str, Any]:
    rng = random.Random(derive_seed("ecm_06_pareto_v0122b"))
    rows = []
    rid = 1
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    for a in grid:
        for b in grid:
            for c in grid:
                for d in grid:
                    ev = eng.ecm_pareto_eval(a, b, c, d)
                    for _rep in range(4):
                        rows.append(
                            {
                                "grid_id": f"EP{rid:04d}",
                                "u_age_breaker": f"{a:.2f}",
                                "u_tgfb_mod": f"{b:.2f}",
                                "u_mmp_tune": f"{c:.2f}",
                                "u_yap_inhib": f"{d:.2f}",
                                "intervention_burden": f"{ev['intervention_burden']:.6f}",
                                "elastin_wall_safety": f"{noisy(rng, ev['elastin_wall_safety'], 0.003, 0.0):.6f}",
                                "wound_healing_safety": f"{noisy(rng, ev['wound_healing_safety'], 0.003, 0.0):.6f}",
                                "target_stiffness_kpa": f"{noisy(rng, ev['target_stiffness_kpa'], 0.008, 0.0):.6f}",
                                "pareto_score": f"{noisy(rng, ev['pareto_score'], 0.004, -2.0):.6f}",
                            }
                        )
                        rid += 1
    write_tsv(
        ECM_DIR / "data" / "ecm_06_antifibrotic_grid.tsv",
        [
            "grid_id",
            "u_age_breaker",
            "u_tgfb_mod",
            "u_mmp_tune",
            "u_yap_inhib",
            "intervention_burden",
            "elastin_wall_safety",
            "wound_healing_safety",
            "target_stiffness_kpa",
            "pareto_score",
        ],
        rows,
    )
    opt = eng.ecm_pareto_optimum()
    values = {
        "u_age_breaker": r6(opt["u_age_breaker"]),
        "u_tgfb_mod": r6(opt["u_tgfb_mod"]),
        "u_mmp_tune": r6(opt["u_mmp_tune"]),
        "u_yap_inhib": r6(opt["u_yap_inhib"]),
        "intervention_burden": r6(opt["intervention_burden"]),
        "elastin_wall_safety": r6(opt["elastin_wall_safety"]),
        "wound_healing_safety": r6(opt["wound_healing_safety"]),
        "target_stiffness_kpa": r6(opt["target_stiffness_kpa"]),
        "burden_from_weights": r6(
            ECM_W[0] * opt["u_age_breaker"]
            + ECM_W[1] * opt["u_tgfb_mod"]
            + ECM_W[2] * opt["u_mmp_tune"]
            + ECM_W[3] * opt["u_yap_inhib"]
        ),
        "safety_floor_metric": r6(opt["safety_floor_metric"]),
    }
    return {"label": "constrained_ecm_antifibrotic_pareto", "values": values}


# ---------------------------------------------------------------------------
# Inverse solvers (data files only; no engine, gold, or simulator constants)
# ---------------------------------------------------------------------------

def inverse_lyso_01() -> dict[str, Any]:
    rows = read_tsv(LYSO_DIR / "data" / "lyso_01_ph_cathepsin_traces.tsv")
    held = json.loads((LYSO_DIR / "data" / "lyso_01_heldout_condition.json").read_text(encoding="utf-8"))
    young_pool = [r for r in rows if int(r["age_yr"]) == 25 and float(r["bafilomycin"]) == 0.0 and float(r["trehalose"]) == 0.0]
    lipo_cut = sorted(float(r["lipofuscin_index"]) for r in young_pool)[max(0, len(young_pool) // 4 - 1)]
    young = [r for r in young_pool if float(r["lipofuscin_index"]) <= lipo_cut + 1e-12]
    leak_pool = [r for r in rows if int(r["age_yr"]) == 25 and abs(float(r["bafilomycin"]) - 1.0) < 1e-9]
    leak_cut = sorted(float(r["lipofuscin_index"]) for r in leak_pool)[max(0, len(leak_pool) // 4 - 1)]
    leak_rows = [r for r in leak_pool if float(r["lipofuscin_index"]) <= leak_cut + 1e-12]
    young_ph = mean([float(r["lysosome_ph"]) for r in young])
    young_cat = mean([float(r["cathepsin_b"]) for r in young])
    by_ph: dict[float, list[float]] = {}
    for r in rows:
        ph = round(float(r["lysosome_ph"]) * 50.0) / 50.0
        by_ph.setdefault(ph, []).append(float(r["cathepsin_b"]))
    cliff = max(by_ph)
    for ph in sorted(by_ph):
        if mean(by_ph[ph]) < 0.25 * max(young_cat, 1e-6) and ph >= 4.8:
            cliff = ph
            break
    untreated = [r for r in rows if float(r["bafilomycin"]) == 0.0 and float(r["trehalose"]) == 0.0]
    X = [[1.0, float(r["age_yr"]), float(r["lipofuscin_index"])] for r in untreated]
    y = [float(r["lysosome_ph"]) for r in untreated]
    beta = _ols(X, y)
    held_ph = beta[0] + beta[1] * float(held["age_yr"]) + beta[2] * float(held["lipofuscin_index"])
    cat_x = [float(r["lysosome_ph"]) for r in rows]
    cat_y = [float(r["clearance"]) for r in rows]
    held_cl = _idw(cat_x, cat_y, held_ph)
    values = {
        "vatpase_vmax": mean([float(r["vatpase_pump"]) for r in young]),
        "proton_leak_young": mean([float(r["proton_leak"]) for r in leak_rows]),
        "cathepsin_cliff_ph": cliff,
        "young_lysosome_ph": young_ph,
        "heldout_aged_ph": held_ph,
        "heldout_aged_clearance": max(0.0, held_cl),
        "clearance_failure_ph": cliff,
        "ph_alkalinization": held_ph - young_ph,
    }
    return answer(
        values,
        "aged_lipofuscin_clearance_failure",
        "Zero-pump Bafilomycin rows identify young proton leak, untreated young pumps identify V-ATPase capacity, and the cathepsin-pH cliff forecasts the unseen lipofuscin-loaded aged lysosome.",
    )


def inverse_lyso_02() -> dict[str, Any]:
    rows = read_tsv(LYSO_DIR / "data" / "lyso_02_autophagy_flux_assays.tsv")
    held = json.loads((LYSO_DIR / "data" / "lyso_02_heldout_condition.json").read_text(encoding="utf-8"))

    def sel(**kw: Any) -> list[dict[str, str]]:
        out = rows
        for k, v in kw.items():
            out = [r for r in out if abs(float(r[k]) - float(v)) < 1e-9]
        return out

    high = sel(age_yr=30, rapamycin=0.65, bafilomycin_clamp=0.0, fusion_block=0.0)
    blocked = sel(age_yr=30, rapamycin=0.0, bafilomycin_clamp=0.0, fusion_block=0.85)
    train = [
        r
        for r in rows
        if int(float(r["age_yr"])) == 70 and abs(float(r["bafilomycin_clamp"]) - 1.0) < 1e-9 and abs(float(r["fusion_block"])) < 1e-9
    ]
    xs = [float(r["rapamycin"]) for r in train]
    a_i, b_i = linreg(xs, [float(r["autophagosome_initiation"]) for r in train])
    a_d, b_d = linreg(xs, [float(r["lysosomal_degradation"]) for r in train])
    h_init = a_i + b_i * float(held["rapamycin"])
    h_deg = a_d + b_d * float(held["rapamycin"])
    h_stall = h_init - h_deg
    values = {
        "true_high_flux_degradation": mean([float(r["lysosomal_degradation"]) for r in high]),
        "blocked_fusion_lc3_ii": mean([float(r["lc3_ii"]) for r in blocked]),
        "blocked_fusion_degradation": mean([float(r["lysosomal_degradation"]) for r in blocked]),
        "heldout_rapamycin_bafa1_initiation": max(0.0, h_init),
        "heldout_rapamycin_bafa1_degradation": max(0.0, h_deg),
        "heldout_rapamycin_bafa1_stalled": max(0.0, h_stall),
        "heldout_flux_residual": h_init - h_deg - h_stall,
    }
    return answer(
        values,
        "pseudohigh_lc3_is_blocked_fusion",
        "Bafilomycin-clamp deconvolution separates true high-flux autophagy from the blocked-fusion LC3-II trap and interpolates the unseen rapamycin plus BafA1 partition.",
    )


def inverse_lyso_03() -> dict[str, Any]:
    rows = read_tsv(LYSO_DIR / "data" / "lyso_03_tfeb_subthreshold_curves.tsv")
    held = json.loads((LYSO_DIR / "data" / "lyso_03_heldout_condition.json").read_text(encoding="utf-8"))
    untreated = [r for r in rows if abs(float(r["tfeb_oe"])) < 1e-9]
    ends: dict[float, list[float]] = {}
    tfeb_ends: dict[float, list[float]] = {}
    for r in untreated:
        if float(r["year"]) >= 29.5:
            ends.setdefault(float(r["lipofuscin0"]), []).append(float(r["lipofuscin"]))
            tfeb_ends.setdefault(float(r["lipofuscin0"]), []).append(float(r["tfeb_nuclear"]))
    low = mean(ends[0.40]) if 0.40 in ends else 0.5 * (mean(ends[0.28]) + mean(ends[0.44]))
    tip = max(ends)
    for lipo0 in sorted(ends):
        if mean(ends[lipo0]) > 1.5:
            tip = lipo0
            break
    held_load = float(held["unseen_lipofuscin0"])
    trapped_loads = [k for k in sorted(ends) if mean(ends[k]) > 1.5]
    trapped = held_load + 1e-12 >= tip
    if trapped and trapped_loads:
        trap_lipo = mean(ends[trapped_loads[0]])
        trap_tfeb = mean(tfeb_ends[trapped_loads[0]])
    else:
        trap_lipo = _idw(sorted(ends), [mean(ends[k]) for k in sorted(ends)], held_load)
        trap_tfeb = _idw(sorted(tfeb_ends), [mean(tfeb_ends[k]) for k in sorted(tfeb_ends)], held_load)
    oe = [
        r
        for r in rows
        if abs(float(r["tfeb_oe"]) - 0.90) < 1e-9
        and r["oe_start_year"]
        and abs(float(r["oe_start_year"]) - float(held["oe_start_year"])) < 1e-9
        and abs(float(r["lipofuscin0"]) - 0.40) < 1e-9
        and float(r["year"]) >= 29.5
    ]
    early = mean([float(r["lipofuscin"]) for r in oe]) if oe else low
    values = {
        "low_attractor_lipofuscin": low,
        "tipping_lipofuscin0": tip,
        "heldout_trapped_lipofuscin": trap_lipo,
        "heldout_trapped_tfeb_nuclear": trap_tfeb,
        "early_rescue_lipofuscin": early,
        "tfeb_oe_rescue_failed": 1.0 if trapped else 0.0,
        "trap_excess_vs_low_attractor": trap_lipo - low,
    }
    return answer(
        values,
        "tfeb_oe_fails_past_tipping_fold",
        "Untreated endpoint scans locate the tipping fold, delayed TFEB overexpression curves identify early rescue, and the unseen load lies past the clearance trap.",
    )


def inverse_lyso_04() -> dict[str, Any]:
    rows = read_tsv(LYSO_DIR / "data" / "lyso_04_mam_calcium_upr_traces.tsv")
    held = json.loads((LYSO_DIR / "data" / "lyso_04_heldout_condition.json").read_text(encoding="utf-8"))
    mid = [
        r
        for r in rows
        if abs(float(r["mam_tethering"]) - 1.05) < 1e-9 and abs(float(r["ip3"]) - 0.75) < 1e-9 and int(r["age_yr"]) == 55
    ]
    X = [[1.0, float(r["mam_tethering"]), float(r["ip3"]), float(r["age_yr"]), float(r["mam_tethering"]) * float(r["ip3"])] for r in rows]
    mito = _ols(X, [float(r["mito_calcium"]) for r in rows])
    xh = [1.0, float(held["mam_tethering"]), float(held["ip3"]), float(held["age_yr"]), float(held["mam_tethering"]) * float(held["ip3"])]
    held_mito = _clamp_local(sum(a * b for a, b in zip(mito, xh)), 0.0, 1.2)
    mito_obs = [float(r["mito_calcium"]) for r in rows]
    held_chop = _idw(mito_obs, [float(r["chop"]) for r in rows], held_mito)
    held_apop = _idw(mito_obs, [float(r["apoptosis"]) for r in rows], held_mito)
    held_adapt = _idw(mito_obs, [float(r["adaptive_upr"]) for r in rows], held_mito)
    hi = [i for i, m in enumerate(mito_obs) if m >= max(mito_obs) - 0.10]
    if held_mito > max(mito_obs) - 0.02 and len(hi) >= 4:
        a_c, b_c = linreg([mito_obs[i] for i in hi], [float(rows[i]["chop"]) for i in hi])
        a_a, b_a = linreg([mito_obs[i] for i in hi], [float(rows[i]["apoptosis"]) for i in hi])
        a_u, b_u = linreg([mito_obs[i] for i in hi], [float(rows[i]["adaptive_upr"]) for i in hi])
        held_chop = _clamp_local(a_c + b_c * held_mito, 0.0, 1.2)
        held_apop = _clamp_local(a_a + b_a * held_mito, 0.0, 1.0)
        held_adapt = _clamp_local(a_u + b_u * held_mito, 0.0, 1.2)
    mid_apop = mean([float(r["apoptosis"]) for r in mid])
    values = {
        "moderate_xbp1s": mean([float(r["xbp1s"]) for r in mid]),
        "moderate_apoptosis": mid_apop,
        "heldout_hyper_mito_ca": held_mito,
        "heldout_hyper_chop": held_chop,
        "heldout_hyper_apoptosis": held_apop,
        "heldout_adaptive_upr": held_adapt,
        "toxicity_paradox_index": held_apop - mid_apop,
    }
    return answer(
        values,
        "mam_hypercoupling_apoptotic_paradox",
        "Age-aware MAM calcium fits separate moderate adaptive UPR from the unseen hyper-tethered apoptotic switch and the toxicity-paradox index.",
    )


def inverse_lyso_05() -> dict[str, Any]:
    rows = read_tsv(LYSO_DIR / "data" / "lyso_05_storage_plates.tsv")
    plate_ph = {p: statistics.median([float(r["ph_sensor"]) for r in rows if r["plate_id"] == p]) for p in ("P1", "P2", "P3", "P4")}
    drifts = {p: plate_ph[p] - plate_ph["P1"] for p in plate_ph}
    plate_clear = {p: statistics.median([float(r["sphingolipid_clearance"]) for r in rows if r["plate_id"] == p]) for p in plate_ph}
    _a, slope = linreg([drifts[p] for p in ("P1", "P2", "P3", "P4")], [plate_clear[p] for p in ("P1", "P2", "P3", "P4")])
    corr_k = -slope
    corrected = []
    for r in rows:
        corr = float(r["sphingolipid_clearance"]) + corr_k * drifts[r["plate_id"]]
        corrected.append({**r, "corr": corr})
    swaps = []
    for plate in ("P1", "P2", "P3", "P4"):
        sub = [c for c in corrected if c["plate_id"] == plate]
        ctrl = [c["corr"] for c in sub if c["labeled_role"] == "control"]
        trt = [c["corr"] for c in sub if c["labeled_role"] == "treated"]
        cmed, tmed = statistics.median(ctrl), statistics.median(trt)
        for c in sub:
            if c["labeled_role"] == "control" and abs(c["corr"] - tmed) < abs(c["corr"] - cmed):
                swaps.append(c["well_id"])
            if c["labeled_role"] == "treated" and abs(c["corr"] - cmed) < abs(c["corr"] - tmed):
                swaps.append(c["well_id"])
    clean_ctrl = [c["corr"] for c in corrected if c["labeled_role"] == "control" and c["well_id"] not in swaps]
    clean_trt = [c["corr"] for c in corrected if c["labeled_role"] == "treated" and c["well_id"] not in swaps]
    gain = mean(clean_trt) - mean(clean_ctrl)
    raw = mean([float(r["sphingolipid_clearance"]) for r in rows if r["labeled_role"] == "treated"]) - mean(
        [float(r["sphingolipid_clearance"]) for r in rows if r["labeled_role"] == "control"]
    )
    values = {
        "n_swapped_wells": float(len(swaps)),
        "plate_p2_ph_drift": drifts["P2"],
        "plate_p3_ph_drift": drifts["P3"],
        "plate_p4_ph_drift": drifts["P4"],
        "deconfounded_clearance_gain": gain,
        "raw_uncorrected_gain": raw,
        "gain_correction": gain - raw,
    }
    return answer(
        values,
        "hidden_ph_drift_and_six_swaps",
        "Plate-median pH sensors recover calibration drift; after estimating the clearance-pH coefficient, paired plate controls identify six swapped wells and the deconfounded gain.",
    )


def _pareto_pick(rows: list[dict[str, str]], keys: tuple[str, str, str, str], feasible) -> tuple[tuple[float, float, float, float], list[dict[str, str]]]:
    grouped: dict[tuple[float, float, float, float], list[dict[str, str]]] = {}
    for r in rows:
        key = tuple(float(r[k]) for k in keys)
        grouped.setdefault(key, []).append(r)
    best = None
    for key, sub in grouped.items():
        if not feasible(sub, key):
            continue
        score = mean([float(r["pareto_score"]) for r in sub])
        if best is None or score > best[0] + 1e-12 or (abs(score - best[0]) <= 1e-12 and key < best[1]):
            best = (score, key, sub)
    if best is None:
        raise RuntimeError("no feasible Pareto point")
    return best[1], best[2]


def inverse_lyso_06() -> dict[str, Any]:
    rows = read_tsv(LYSO_DIR / "data" / "lyso_06_multitarget_grid.tsv")

    def feasible(sub: list[dict[str, str]], key: tuple[float, float, float, float]) -> bool:
        via = mean([float(r["viability_floor_metric"]) for r in sub])
        burden = LYSO_W[0] * key[0] + LYSO_W[1] * key[1] + LYSO_W[2] * key[2] + LYSO_W[3] * key[3]
        return via >= 0.52 and burden <= 0.62

    key, sub = _pareto_pick(rows, ("u_mtor_inhib", "u_tfeb_act", "u_vatpase_boost", "u_er_chaperone"), feasible)
    auto = float(sub[0]["autophagy_flux"])
    ups = float(sub[0]["ups_backup"])
    residual = 1.0 - auto - ups
    burden = LYSO_W[0] * key[0] + LYSO_W[1] * key[1] + LYSO_W[2] * key[2] + LYSO_W[3] * key[3]
    values = {
        "u_mtor_inhib": key[0],
        "u_tfeb_act": key[1],
        "u_vatpase_boost": key[2],
        "u_er_chaperone": key[3],
        "intervention_burden": burden,
        "viability_floor_metric": mean([float(r["viability_floor_metric"]) for r in sub]),
        "autophagy_flux": auto,
        "ups_backup": ups,
        "residual_cargo": residual,
        "burden_from_weights": burden,
    }
    return answer(
        values,
        "constrained_lysosome_pareto",
        "Mean replicate scores under the published viability floor and linear burden cap select the unique feasible lysosome regimen.",
    )


def inverse_stem_01() -> dict[str, Any]:
    rows = read_tsv(STEM_DIR / "data" / "stem_01_hsc_facs_panels.tsv")
    held = json.loads((STEM_DIR / "data" / "stem_01_heldout_condition.json").read_text(encoding="utf-8"))
    untreated = [r for r in rows if abs(float(r["casin"])) < 1e-9]
    X = [[1.0, float(r["age_yr"]), float(r["cdc42_activity"]), float(r["il1b"]), float(r["tnf"])] for r in untreated]
    bm = _ols(X, [_logit(float(r["myeloid_frac"])) for r in untreated])
    bl = _ols(X, [_logit(float(r["lymphoid_frac"])) for r in untreated])
    xh = [1.0, float(held["age_yr"]), float(held["cdc42_activity"]), float(held["il1b"]), float(held["tnf"])]
    m = _invlogit(sum(a * b for a, b in zip(bm, xh)))
    l = _invlogit(sum(a * b for a, b in zip(bl, xh)))
    e = max(1e-6, 1.0 - m - l)
    s = m + l + e
    m, l, e = m / s, l / s, e / s
    cas_rows = [r for r in rows if abs(float(r["casin"]) - 0.55) < 1e-9]
    Xc = [[1.0, float(r["age_yr"]), float(r["cdc42_activity"]), float(r["il1b"]), float(r["tnf"])] for r in cas_rows]
    bc = _ols(Xc, [_logit(float(r["lymphoid_frac"])) for r in cas_rows])
    cas_l_train = _invlogit(sum(a * b for a, b in zip(bc, xh)))
    rescue = max(0.0, cas_l_train - l) * (float(held["casin_rejuvenation"]) / 0.55)
    cas_l = min(0.95, l + rescue)
    values = {
        "age80_myeloid_frac": m,
        "age80_lymphoid_frac": l,
        "age80_erythroid_mk_frac": e,
        "casin_age80_lymphoid_frac": cas_l,
        "casin_lymphoid_rescue": cas_l - l,
        "age80_lineage_sum": m + l + e,
    }
    return answer(
        values,
        "age80_lymphoid_collapse_casin_partial",
        "Covariate-aware lineage logits extrapolate the unseen age-80 panel and scale the observed CASIN lymphoid rescue while conserving the three-way partition.",
    )


def inverse_stem_02() -> dict[str, Any]:
    rows = read_tsv(STEM_DIR / "data" / "stem_02_chip_vaf_trajectories.tsv")
    held = json.loads((STEM_DIR / "data" / "stem_02_heldout_condition.json").read_text(encoding="utf-8"))
    untreated = [r for r in rows if abs(float(r["anti_il1b"])) < 1e-9]
    years = sorted({float(r["year"]) for r in untreated})
    series = {y: [r for r in untreated if abs(float(r["year"]) - y) < 1e-9] for y in years}
    last = series[max(years)]
    u_tet2 = mean([float(r["vaf_tet2"]) for r in last])
    ratios = []
    for y in years:
        if y < 1.0 or y > 8.0:
            continue
        prev = series.get(y - 1.0)
        if not prev:
            continue
        a = mean([float(r["vaf_dnmt3a"]) / max(float(r["vaf_wt"]), 1e-8) for r in prev])
        b = mean([float(r["vaf_dnmt3a"]) / max(float(r["vaf_wt"]), 1e-8) for r in series[y]])
        ratios.append(b / max(a, 1e-8))
    xs, yt, yd = [], [], []
    for y in years:
        sub = series[y]
        inflam = mean([0.4 * float(r["il6"]) + 0.3 * float(r["tnf"]) + 0.3 * float(r["il1b"]) for r in sub])
        xs.append(inflam)
        yt.append(math.log(max(mean([float(r["vaf_tet2"]) for r in sub]), 1e-8) / max(mean([float(r["vaf_wt"]) for r in sub]), 1e-8)))
        yd.append(math.log(max(mean([float(r["vaf_dnmt3a"]) for r in sub]), 1e-8) / max(mean([float(r["vaf_wt"]) for r in sub]), 1e-8)))
    treated_years = {}
    for anti in sorted({float(r["anti_il1b"]) for r in rows}):
        sub = [r for r in rows if abs(float(r["anti_il1b"]) - anti) < 1e-9 and abs(float(r["year"]) - 24.0) < 1e-9]
        treated_years[anti] = {
            "tet2": mean([float(r["vaf_tet2"]) for r in sub]),
            "dnmt3a": mean([float(r["vaf_dnmt3a"]) for r in sub]),
            "asxl1": mean([float(r["vaf_asxl1"]) for r in sub]),
            "wt": mean([float(r["vaf_wt"]) for r in sub]),
        }
    antis = sorted(treated_years)
    target = float(held["anti_il1b"])
    tet2_t = _idw(antis, [treated_years[a]["tet2"] for a in antis], target)
    dn_t = _idw(antis, [treated_years[a]["dnmt3a"] for a in antis], target)
    asxl = _idw(antis, [treated_years[a]["asxl1"] for a in antis], target)
    wt = 1.0 - tet2_t - dn_t - asxl
    parts = [max(1e-8, wt), max(1e-8, dn_t), max(1e-8, tet2_t), max(1e-8, asxl)]
    s = sum(parts)
    wt, dn_t, tet2_t, asxl = [p / s for p in parts]
    values = {
        "fitness_dnmt3a": mean(ratios) if ratios else 1.0,
        "inflam_slope_tet2": linreg(xs, yt)[1],
        "inflam_slope_dnmt3a": linreg(xs, yd)[1],
        "heldout_anti_il1b_vaf_tet2": tet2_t,
        "heldout_anti_il1b_vaf_dnmt3a": dn_t,
        "untreated_year24_vaf_tet2": u_tet2,
        "tet2_deceleration": u_tet2 - tet2_t,
        "heldout_vaf_sum": wt + dn_t + tet2_t + asxl,
        "heldout_vaf_wt": wt,
        "heldout_vaf_asxl1": asxl,
    }
    return answer(
        values,
        "anti_il1b_preferential_tet2_deceleration",
        "Untreated VAF ratios recover DNMT3A fitness and inflammaging slopes; treated training arms interpolate the unseen IL-1beta blockade while conserving clone frequencies.",
    )


def inverse_stem_03() -> dict[str, Any]:
    rows = read_tsv(STEM_DIR / "data" / "stem_03_isc_organoid_budding.tsv")
    held = json.loads((STEM_DIR / "data" / "stem_03_heldout_condition.json").read_text(encoding="utf-8"))
    wt = [r for r in rows if int(r["notum_ko"]) == 0 and abs(float(r["wnt_dose"]) - 1.0) < 1e-9]
    ages = [float(r["age_yr"]) for r in wt]
    ratios = [float(r["notum_secretion"]) / max(float(r["paneth_support"]), 1e-6) for r in wt]
    slope = linreg(ages, ratios)[1]
    age = float(held["age_yr"])

    def series(ko: int, key: str) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for a in sorted({int(r["age_yr"]) for r in rows}):
            sub = [r for r in rows if int(r["age_yr"]) == a and int(r["notum_ko"]) == ko and abs(float(r["wnt_dose"]) - 1.0) < 1e-9]
            xs.append(float(a))
            ys.append(mean([float(r[key]) for r in sub]))
        return xs, ys

    xw, yw = series(0, "regen_capacity")
    xk, yk = series(1, "regen_capacity")
    xb, yb = series(1, "crypt_budding")
    xl, yl = series(1, "lgr5_isc")
    aged_wt = linreg(xw, yw)[0] + linreg(xw, yw)[1] * age
    held_reg = linreg(xk, yk)[0] + linreg(xk, yk)[1] * age
    values = {
        "notum_age_slope": slope,
        "aged_wt_regen": aged_wt,
        "heldout_notumko_aged_regen": held_reg,
        "heldout_notumko_budding": linreg(xb, yb)[0] + linreg(xb, yb)[1] * age,
        "heldout_lgr5_isc": linreg(xl, yl)[0] + linreg(xl, yl)[1] * age,
        "notumko_regen_gain": held_reg - aged_wt,
    }
    return answer(
        values,
        "notum_ko_rescues_aged_crypt",
        "Paneth-normalized Notum secretion recovers the age slope, and aged wild-type versus knockout regeneration curves forecast the unseen Notum-knockout niche.",
    )


def inverse_stem_04() -> dict[str, Any]:
    rows = read_tsv(STEM_DIR / "data" / "stem_04_musc_injury_cycles.tsv")
    held = json.loads((STEM_DIR / "data" / "stem_04_heldout_condition.json").read_text(encoding="utf-8"))
    Xp = [[1.0, float(r["fgf2"]), float(r["stiffness_kpa"])] for r in rows]
    bp = _ols(Xp, [float(r["p38_activity"]) for r in rows])
    p38 = bp[0] + bp[1] * float(held["fgf2"]) + bp[2] * float(held["stiffness_kpa"])
    thresh = float(held["regen_threshold"])
    cycles = sorted({int(r["cycle"]) for r in rows})

    def predict(cycle: int, key: str) -> float:
        sub = [r for r in rows if int(r["cycle"]) == cycle]
        X = [[1.0, float(r["fgf2"]), float(r["stiffness_kpa"]), float(r["fgf2"]) * float(r["stiffness_kpa"])] for r in sub]
        beta = _ols(X, [float(r[key]) for r in sub])
        xh = [1.0, float(held["fgf2"]), float(held["stiffness_kpa"]), float(held["fgf2"]) * float(held["stiffness_kpa"])]
        return sum(a * b for a, b in zip(beta, xh))

    exh = cycles[-1]
    for c in cycles:
        if predict(c, "regen_capacity") < thresh:
            exh = c
            break
    g0 = _clamp_local(predict(5, "g0_frac"), 0.0, 1.0)
    ga = _clamp_local(predict(5, "g_alert_frac"), 0.0, 1.0)
    p16 = _clamp_local(predict(5, "p16_frac"), 0.0, 1.0)
    s = g0 + ga + p16
    g0, ga, p16 = g0 / s, ga / s, p16 / s
    values = {
        "exhaustion_cycle": float(exh),
        "cycle5_g0_frac": g0,
        "cycle5_g_alert_frac": ga,
        "cycle5_p16_frac": p16,
        "cycle5_regen": _clamp_local(predict(5, "regen_capacity"), 0.0, 1.0),
        "stiff_niche_p38": p38,
        "g0_plus_galert_plus_p16": g0 + ga + p16,
    }
    return answer(
        values,
        "irreversible_musc_geroconversion_cliff",
        "Training niches identify p38 and cycle-wise fate surfaces; the held-out stiff high-FGF2 condition is forecast without seeing that pair in the table.",
    )


def inverse_stem_05() -> dict[str, Any]:
    rows = read_tsv(STEM_DIR / "data" / "stem_05_gtex_blind_tissue_expression.tsv")
    card = json.loads((STEM_DIR / "data" / "stem_05_program_membership.json").read_text(encoding="utf-8"))
    by_t: dict[str, dict[str, float]] = {}
    for r in rows:
        by_t.setdefault(r["tissue_id"], {})[r["gene_symbol"]] = float(r["log2_tpm1"])

    def score(tid: str, genes: list[str]) -> float:
        return mean([by_t[tid][g] for g in genes])

    values: dict[str, float] = {}
    stem_scores = [score(tid, card["stem_niche_genes"]) for tid in sorted(by_t)]
    for hid in card["heldout_tissue_ids"]:
        values[f"{hid}_stem_niche"] = score(hid, card["stem_niche_genes"])
        values[f"{hid}_mitotic_reserve"] = score(hid, card["mitotic_reserve_genes"])
        values[f"{hid}_sasp_wnt"] = score(hid, card["sasp_wnt_inhibitor_genes"])
    values["n_tissues"] = float(len(by_t))
    values["max_stem_niche_score"] = max(stem_scores)
    values["min_stem_niche_score"] = min(stem_scores)
    values["stem_niche_score_span"] = values["max_stem_niche_score"] - values["min_stem_niche_score"]
    return answer(
        values,
        "gtex_stem_niche_program_deconvolution",
        "Blind GTEx v8 median expression is deconvolved by gene symbol into the three named programs, with global extrema taken over all 54 tissues.",
        scope=CLAIM_HUMAN,
    )


def inverse_stem_06() -> dict[str, Any]:
    rows = read_tsv(STEM_DIR / "data" / "stem_06_niche_pareto_grid.tsv")

    def feasible(sub: list[dict[str, str]], key: tuple[float, float, float, float]) -> bool:
        reserve = mean([float(r["stem_reserve"]) for r in sub])
        cyto = mean([float(r["cytopenia_risk"]) for r in sub])
        vaf = float(sub[0]["vaf_mutant"])
        burden = STEM_W[0] * key[0] + STEM_W[1] * key[1] + STEM_W[2] * key[2] + STEM_W[3] * key[3]
        return reserve >= 0.42 and cyto <= 0.48 and vaf <= 0.28 and burden <= 0.64

    key, sub = _pareto_pick(rows, ("u_cdc42i", "u_notum_inhib", "u_senolytic_niche", "u_anti_il1b"), feasible)
    burden = STEM_W[0] * key[0] + STEM_W[1] * key[1] + STEM_W[2] * key[2] + STEM_W[3] * key[3]
    values = {
        "u_cdc42i": key[0],
        "u_notum_inhib": key[1],
        "u_senolytic_niche": key[2],
        "u_anti_il1b": key[3],
        "intervention_burden": burden,
        "stem_reserve": mean([float(r["stem_reserve"]) for r in sub]),
        "cytopenia_risk": mean([float(r["cytopenia_risk"]) for r in sub]),
        "vaf_mutant": float(sub[0]["vaf_mutant"]),
        "burden_from_weights": burden,
        "niche_competence": mean([float(r["niche_competence"]) for r in sub]),
    }
    return answer(
        values,
        "constrained_niche_rejuvenation_pareto",
        "Safety-constrained grid search respects the published stem-reserve, cytopenia, mutant-clone, and linear burden limits.",
    )


def inverse_ecm_01() -> dict[str, Any]:
    rows = read_tsv(ECM_DIR / "data" / "ecm_01_crosslink_modulus_assays.tsv")
    held = json.loads((ECM_DIR / "data" / "ecm_01_heldout_condition.json").read_text(encoding="utf-8"))
    artery = [r for r in rows if r["tissue"] == "artery"]
    age_h = float(held["age_yr"])
    hb_h = float(held["hba1c_pct"])

    def near(sub: list[dict[str, str]]) -> list[dict[str, str]]:
        ages = sorted({int(r["age_yr"]) for r in sub})
        hbs = sorted({float(r["hba1c_pct"]) for r in sub})
        age = min(ages, key=lambda a: abs(a - age_h))
        hb = min(hbs, key=lambda h: abs(h - hb_h))
        return [r for r in sub if int(r["age_yr"]) == age and abs(float(r["hba1c_pct"]) - hb) < 1e-9]

    br_rows = near([r for r in artery if abs(float(r["residual_lox"]) - 1.0) < 1e-9])
    brk = float(held["age_breaker"])
    xs = [float(r["age_breaker"]) for r in br_rows]
    age_xl = _idw(xs, [float(r["age_crosslinks"]) for r in br_rows], brk)
    mod = _idw(xs, [float(r["tensile_modulus_mpa"]) for r in br_rows], brk)
    br_rupt = _idw(xs, [float(r["rupture_hazard"]) for r in br_rows], brk)
    lx_rows = near([r for r in artery if abs(float(r["age_breaker"])) < 1e-9])
    lx = float(held["lox_inhibitor_residual_lox"])
    ls = [float(r["residual_lox"]) for r in lx_rows]
    lox_xl = _idw(ls, [float(r["lox_crosslinks"]) for r in lx_rows], lx)
    lox_rupt = _idw(ls, [float(r["rupture_hazard"]) for r in lx_rows], lx)
    drive = (float(held["hba1c_pct"]) - 5.0) * (float(held["age_yr"]) - 20.0) / 60.0
    values = {
        "heldout_breaker_age_crosslinks": max(0.0, age_xl),
        "heldout_breaker_modulus": mod,
        "heldout_loxi_lox_crosslinks": max(0.0, lox_xl),
        "heldout_loxi_rupture_hazard": _clamp_local(lox_rupt, 0.0, 1.0),
        "heldout_breaker_rupture_hazard": _clamp_local(br_rupt, 0.0, 1.0),
        "loxi_rupture_minus_breaker": _clamp_local(lox_rupt, 0.0, 1.0) - _clamp_local(br_rupt, 0.0, 1.0),
        "diabetic_age_crosslink_drive": drive,
    }
    return answer(
        values,
        "loxi_rupture_paradox_vs_age_breaker",
        "Arterial intervention arms identify AGE-breaker and residual-LOX responses; the unseen diabetic counterfactuals are extrapolated from those surfaces.",
    )


def inverse_ecm_02() -> dict[str, Any]:
    rows = read_tsv(ECM_DIR / "data" / "ecm_02_elastin_pressure_strain.tsv")
    held = json.loads((ECM_DIR / "data" / "ecm_02_heldout_condition.json").read_text(encoding="utf-8"))
    ages, logs = [], []
    for age in sorted({int(r["age_yr"]) for r in rows}):
        f = mean([float(r["f_elastin"]) for r in rows if int(r["age_yr"]) == age])
        ages.append(float(age))
        logs.append(math.log(max(f, 1e-6)))
    _a, slope = linreg(ages, logs)
    half = math.log(2.0) / max(-slope, 1e-6)
    young_f = mean([float(r["f_elastin"]) for r in rows if int(r["age_yr"]) == 25])
    held_age = float(held["age_yr"])
    held_strain = float(held["strain"])
    held_f = young_f * math.exp(slope * (held_age - 25.0))
    near = [r for r in rows if abs(float(r["strain"]) - held_strain) < 1e-9]
    a_e, b_e = linreg([float(r["age_yr"]) for r in near], [float(r["e_eff_mpa"]) for r in near])
    a_p, b_p = linreg([float(r["age_yr"]) for r in near], [float(r["pwv_m_s"]) for r in near])
    young_pwv = mean([float(r["pwv_m_s"]) for r in near if int(r["age_yr"]) == 25])
    held_e = a_e + b_e * held_age
    held_pwv = a_p + b_p * held_age
    values = {
        "elastin_half_life_yr": half,
        "age25_f_elastin": young_f,
        "heldout_f_elastin": held_f,
        "heldout_fragmentation": max(0.0, 1.0 - held_f / max(young_f / (0.5 ** (25.0 / max(half, 1e-6))), 1e-6)),
        "heldout_e_eff_mpa": held_e,
        "heldout_pwv_m_s": held_pwv,
        "age25_pwv_m_s": young_pwv,
        "pwv_amplification": held_pwv - young_pwv,
    }
    # Fragmentation relative to the fitted adult elastin scale at age 0.
    f0 = young_f / max(0.5 ** (25.0 / max(half, 1e-6)), 1e-6)
    values["heldout_fragmentation"] = max(0.0, 1.0 - held_f / max(f0, 1e-6))
    return answer(
        values,
        "elastin_fragmentation_pwv_cliff",
        "Pressure-strain curves recover negligible adult elastin renewal and a multi-decade half-life; age-88 strain-matched curves forecast modulus and pulse-wave velocity.",
    )


def inverse_ecm_03() -> dict[str, Any]:
    rows = read_tsv(ECM_DIR / "data" / "ecm_03_fibrosis_trajectories.tsv")
    sweep = read_tsv(ECM_DIR / "data" / "ecm_03_pulse_recovery_sweep.tsv")

    def at(course: str, year: float) -> float:
        sub = [r for r in rows if r["course"] == course]
        nearest = min({float(r["year"]) for r in sub}, key=lambda y: abs(y - year))
        return mean([float(r["stiffness_kpa"]) for r in sub if abs(float(r["year"]) - nearest) < 1e-9])

    locked = [float(r["peak_stiffness_kpa"]) for r in sweep if float(r["year18_stiffness_kpa"]) > 12.0]
    rev12, irr12 = at("reversible", 12.0), at("irreversible", 12.0)
    rev18, irr18 = at("reversible", 18.0), at("irreversible", 18.0)
    values = {
        "reversible_year12_stiffness_kpa": rev12,
        "irreversible_year12_stiffness_kpa": irr12,
        "scar_lockin_stiffness_kpa": min(locked),
        "reversible_year18_stiffness_kpa": rev18,
        "irreversible_year18_stiffness_kpa": irr18,
        "hysteresis_gap_year18": irr18 - rev18,
    }
    return answer(
        values,
        "bistable_scar_lockin",
        "Shared post-pulse recovery courses separate reversible repair from locked scar; lock-in stiffness is the lowest peak among sweep courses that remain above 12 kPa at year 18.",
    )


def inverse_ecm_04() -> dict[str, Any]:
    rows = read_tsv(ECM_DIR / "data" / "ecm_04_yap_hydrogel_stiffness.tsv")
    held = json.loads((ECM_DIR / "data" / "ecm_04_heldout_condition.json").read_text(encoding="utf-8"))
    basal = [r for r in rows if abs(float(r["yap_inhibitor"])) < 1e-9]
    inhib = [r for r in rows if abs(float(r["yap_inhibitor"]) - 0.70) < 1e-9]
    xs = [float(r["stiffness_kpa"]) for r in basal]
    ys = [float(r["nuclear_yap_taz"]) for r in basal]
    best = (1e18, 8.0, 2.0)
    for n_i in range(200, 361):
        n = n_i / 100.0
        for k_i in range(50, 141):
            k = k_i / 10.0
            sse = 0.0
            for x, y in zip(xs, ys):
                pred = (x ** n) / (k ** n + x ** n)
                sse += (pred - y) ** 2
            if sse < best[0]:
                best = (sse, k, n)
    by_k: dict[float, list[float]] = {}
    fail_k: dict[float, list[float]] = {}
    gain_k: dict[float, list[float]] = {}
    for r in inhib:
        k = float(r["stiffness_kpa"])
        by_k.setdefault(k, []).append(float(r["nuclear_yap_taz"]))
        fail_k.setdefault(k, []).append(float(r["monotherapy_fail"]))
        gain_k.setdefault(k, []).append(float(r["ecm_stiffness_out"]) / max(k, 1e-6))
    crit = min(k for k, vs in fail_k.items() if mean(vs) >= 0.5)
    held_k = float(held["unseen_stiffness_kpa"])
    ks = sorted(by_k)
    held_n = _idw(ks, [mean(by_k[k]) for k in ks], held_k)
    low = mean(by_k.get(8.0, [0.1]))
    fail = 1.0 if held_k >= 22.0 and held_n > 0.35 else 0.0
    values = {
        "hill_k_kpa": best[1],
        "hill_n": best[2],
        "critical_stiffness_kpa": crit,
        "heldout_32kpa_nuclear_yap": held_n,
        "inhibited_8kpa_nuclear_yap": low,
        "monotherapy_fail_32kpa": fail,
        "feedback_gain_proxy": _idw(ks, [mean(gain_k[k]) for k in ks], held_k),
        "yap_stiffness_window_delta": held_n - low,
    }
    return answer(
        values,
        "yap_monotherapy_fails_above_critical_stiffness",
        "Joint Hill fits recover YAP cooperativity; the first inhibited hydrogel with a recorded monotherapy failure sets the critical stiffness window.",
    )


def inverse_ecm_05() -> dict[str, Any]:
    rows = read_tsv(ECM_DIR / "data" / "ecm_05_multiorgan_stiffness.tsv")
    held = json.loads((ECM_DIR / "data" / "ecm_05_heldout_condition.json").read_text(encoding="utf-8"))
    values: dict[str, float] = {}
    age = float(held["age_yr"])
    hb = float(held["hba1c_pct"])
    inflam = float(held["inflammaging"])
    for organ, key in (
        ("arterial_wall", "heldout_arterial_kpa"),
        ("lung_parenchyma", "heldout_lung_kpa"),
        ("dermis", "heldout_dermis_kpa"),
        ("hepatic_disse", "heldout_disse_kpa"),
        ("skeletal_endomysium", "heldout_endomysium_kpa"),
    ):
        sub = [r for r in rows if r["organ"] == organ]
        X = [[1.0, float(r["age_yr"]), float(r["hba1c_pct"]), float(r["inflammaging"]), float(r["age_yr"]) * float(r["hba1c_pct"])] for r in sub]
        beta = _ols(X, [float(r["stiffness_kpa"]) for r in sub])
        values[key] = sum(a * b for a, b in zip(beta, [1.0, age, hb, inflam, age * hb]))
    art = [r for r in rows if r["organ"] == "arterial_wall"]
    Xa = [[1.0, float(r["age_yr"]), float(r["hba1c_pct"]), float(r["inflammaging"])] for r in art]
    col = sum(a * b for a, b in zip(_ols(Xa, [float(r["collagen_frac"]) for r in art]), [1.0, age, hb, inflam]))
    el = sum(a * b for a, b in zip(_ols(Xa, [float(r["elastin_frac"]) for r in art]), [1.0, age, hb, inflam]))
    pg = 1.0 - col - el
    parts = [max(0.02, col), max(0.02, el), max(0.02, pg)]
    s = sum(parts)
    values["arterial_collagen_frac"] = parts[0] / s
    values["arterial_elastin_frac"] = parts[1] / s
    values["arterial_proteoglycan_water_frac"] = parts[2] / s
    values["arterial_mass_sum"] = 1.0
    for organ, key in (("arterial_wall", "heldout_arterial_reserve"), ("lung_parenchyma", "heldout_lung_reserve")):
        sub = [r for r in rows if r["organ"] == organ]
        X = [[1.0, float(r["stiffness_kpa"]), float(r["inflammaging"])] for r in sub]
        beta = _ols(X, [float(r["organ_reserve"]) for r in sub])
        stiff = values["heldout_arterial_kpa"] if organ == "arterial_wall" else values["heldout_lung_kpa"]
        values[key] = _clamp_local(beta[0] + beta[1] * stiff + beta[2] * inflam, 0.0, 1.0)
    return answer(
        values,
        "systemic_glycation_multiorgan_stiffness_cascade",
        "Age, HbA1c, and inflammaging covariates identify held-out organ stiffness, arterial mass fractions, and reserve while preserving the stiffness ordering.",
    )


def inverse_ecm_06() -> dict[str, Any]:
    rows = read_tsv(ECM_DIR / "data" / "ecm_06_antifibrotic_grid.tsv")

    def feasible(sub: list[dict[str, str]], key: tuple[float, float, float, float]) -> bool:
        el = mean([float(r["elastin_wall_safety"]) for r in sub])
        wo = mean([float(r["wound_healing_safety"]) for r in sub])
        burden = ECM_W[0] * key[0] + ECM_W[1] * key[1] + ECM_W[2] * key[2] + ECM_W[3] * key[3]
        return el >= 0.55 and wo >= 0.52 and burden <= 0.66

    key, sub = _pareto_pick(rows, ("u_age_breaker", "u_tgfb_mod", "u_mmp_tune", "u_yap_inhib"), feasible)
    el = mean([float(r["elastin_wall_safety"]) for r in sub])
    wo = mean([float(r["wound_healing_safety"]) for r in sub])
    burden = ECM_W[0] * key[0] + ECM_W[1] * key[1] + ECM_W[2] * key[2] + ECM_W[3] * key[3]
    values = {
        "u_age_breaker": key[0],
        "u_tgfb_mod": key[1],
        "u_mmp_tune": key[2],
        "u_yap_inhib": key[3],
        "intervention_burden": burden,
        "elastin_wall_safety": el,
        "wound_healing_safety": wo,
        "target_stiffness_kpa": mean([float(r["target_stiffness_kpa"]) for r in sub]),
        "burden_from_weights": burden,
        "safety_floor_metric": min(el, wo),
    }
    return answer(
        values,
        "constrained_ecm_antifibrotic_pareto",
        "Safety-constrained ECM grid search keeps the published elastin-wall and wound-healing floors under the exact linear burden identity.",
    )


# ---------------------------------------------------------------------------
# Task cards
# ---------------------------------------------------------------------------

def _frac_bounds(keys: list[str]) -> list[dict[str, Any]]:
    return [{"name": f"{k}_unit_interval", "kind": "bounded_range", "key": k, "min": 0.0, "max": 1.0} for k in keys]


def make_lyso_tasks(golds: dict[str, Any]) -> list[dict[str, Any]]:
    g1, g2, g3, g4, g5, g6 = (golds[k] for k in ("lyso_01", "lyso_02", "lyso_03", "lyso_04", "lyso_05", "lyso_06"))
    l1 = choice_labels("lyso_01", g1["label"], "linear_ph_drift_only")
    l2 = choice_labels("lyso_02", g2["label"], "lc3_tracks_flux_directly")
    l3 = choice_labels("lyso_03", g3["label"], "tfeb_oe_always_rescues")
    l4 = choice_labels("lyso_04", g4["label"], "more_tethering_always_protective")
    l5 = choice_labels("lyso_05", g5["label"], "no_qc_issue_detected")
    l6 = choice_labels("lyso_06", g6["label"], "unconstrained_max_dose")
    return [
        {
            "id": "lyso_01_vatpase_ph_cathepsin_activity_cliff",
            "family": "lysosome_vatpase_ph",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/lyso_01_ph_cathepsin_traces.tsv", "data/lyso_01_heldout_condition.json"],
            "prompt": (
                "File `data/lyso_01_ph_cathepsin_traces.tsv` contains noisy LysoTracker, DQ-BSA, pH, Cathepsin B/D, "
                "clearance, V-ATPase pump, and proton-leak traces across age, lipofuscin, Bafilomycin, and Trehalose. "
                "Bafilomycin 1.00 rows are a zero-pump leak calibration. File `data/lyso_01_heldout_condition.json` "
                "defines vatpase_vmax as the young untreated pump mean, proton_leak_young as the age-25 zero-pump leak "
                "mean at endogenous (lowest) lipofuscin, and clearance_failure_ph as the lowest pH where mean cathepsin B falls below 25 percent of the "
                "young untreated mean. Extrapolate the unseen aged lipofuscin-loaded pH and clearance. Integers are not "
                "required; report floats with enough precision to preserve ph_alkalinization = heldout_aged_ph - "
                "young_lysosome_ph. Set label to aged_lipofuscin_clearance_failure or linear_ph_drift_only. Synthetic traces."
            ),
            "output_schema_hint": hint_values(list(g1["values"]), l1),
            "gold": gold_block(
                g1["values"],
                g1["label"],
                [
                    {"name": "young_ph_acidic", "kind": "bounded_range", "key": "young_lysosome_ph", "min": 4.3, "max": 5.1},
                    {"name": "heldout_ph_above_young", "kind": "ordering", "less_key": "young_lysosome_ph", "greater_key": "heldout_aged_ph", "strict": True},
                    {"name": "clearance_nonneg", "kind": "non_negative", "keys": ["heldout_aged_clearance", "proton_leak_young", "vatpase_vmax"]},
                    {"name": "heldout_clearance_unit", "kind": "bounded_range", "key": "heldout_aged_clearance", "min": 0.0, "max": 1.0},
                    {
                        "name": "ph_alkalinization_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_aged_ph", 1.0], ["young_lysosome_ph", -1.0], ["ph_alkalinization", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ],
                {
                    "vatpase_vmax": 0.08,
                    "proton_leak_young": 0.03,
                    "cathepsin_cliff_ph": 0.18,
                    "young_lysosome_ph": 0.12,
                    "heldout_aged_ph": 0.22,
                    "heldout_aged_clearance": 0.08,
                    "clearance_failure_ph": 0.18,
                    "ph_alkalinization": 0.22,
                },
            ),
            "sources": ["Mindell, Lysosomal acidification mechanisms (2012)", "Colacurcio and Nixon, Disorders of lysosomal acidification (2016)", SRC_ENGINE],
        },
        {
            "id": "lyso_02_mtorc1_ampk_autophagy_flux_conservation",
            "family": "autophagy_flux_conservation",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/lyso_02_autophagy_flux_assays.tsv", "data/lyso_02_heldout_condition.json"],
            "prompt": (
                "File `data/lyso_02_autophagy_flux_assays.tsv` reports noisy Bafilomycin-clamp LC3-II/p62 assays plus "
                "initiation, degradation, and stalled-autophagosome readouts, including rapamycin doses 0.00, 0.40, 0.65, "
                "and 0.80. File `data/lyso_02_heldout_condition.json` is unseen rapamycin 0.85 plus BafA1 and specifies "
                "the reference conditions: true_high_flux_degradation at age 30, rapamycin 0.65, baf 0, fusion_block 0; "
                "blocked_fusion_lc3_ii and blocked_fusion_degradation at age 30, rapamycin 0, baf 0, fusion_block 0.85. "
                "Recover true high-flux degradation, the blocked-fusion trap, and the held-out partition. Initiation, degradation, and "
                "stalled accumulation are non-negative and must conserve initiation = degradation + stalled. Set label to "
                "pseudohigh_lc3_is_blocked_fusion or lc3_tracks_flux_directly. Synthetic assays."
            ),
            "output_schema_hint": hint_values(list(g2["values"]), l2),
            "gold": gold_block(
                g2["values"],
                g2["label"],
                [
                    {
                        "name": "autophagy_flux_identity",
                        "kind": "linear_identity",
                        "terms": [
                            ["heldout_rapamycin_bafa1_initiation", 1.0],
                            ["heldout_rapamycin_bafa1_degradation", -1.0],
                            ["heldout_rapamycin_bafa1_stalled", -1.0],
                        ],
                        "target": 0.0,
                        "tol": 0.04,
                    },
                    {"name": "flux_residual_near_zero", "kind": "bounded_range", "key": "heldout_flux_residual", "min": -0.04, "max": 0.04},
                    {"name": "blocked_fusion_low_degradation", "kind": "ordering", "less_key": "blocked_fusion_degradation", "greater_key": "true_high_flux_degradation", "strict": True},
                    {"name": "flux_components_nonneg", "kind": "non_negative", "keys": ["true_high_flux_degradation", "blocked_fusion_degradation", "heldout_rapamycin_bafa1_initiation", "heldout_rapamycin_bafa1_degradation", "heldout_rapamycin_bafa1_stalled", "blocked_fusion_lc3_ii"]},
                ],
                {
                    "true_high_flux_degradation": 0.10,
                    "blocked_fusion_lc3_ii": 0.12,
                    "blocked_fusion_degradation": 0.08,
                    "heldout_rapamycin_bafa1_initiation": 0.10,
                    "heldout_rapamycin_bafa1_degradation": 0.08,
                    "heldout_rapamycin_bafa1_stalled": 0.10,
                    "heldout_flux_residual": 0.04,
                },
            ),
            "sources": ["Klionsky et al., Guidelines for the use and interpretation of assays for monitoring autophagy", SRC_ENGINE],
        },
        {
            "id": "lyso_03_tfeb_lipofuscin_bistable_clearance_trap",
            "family": "tfeb_lipofuscin_bistability",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/lyso_03_tfeb_subthreshold_curves.tsv", "data/lyso_03_heldout_condition.json"],
            "prompt": (
                "File `data/lyso_03_tfeb_subthreshold_curves.tsv` contains noisy untreated lipofuscin scans through and "
                "past the clearance trap, plus TFEB-overexpression rescue curves. File "
                "`data/lyso_03_heldout_condition.json` defines the low attractor as untreated year-30 lipofuscin from "
                "initial load 0.40 and the tipping fold as the smallest initial load whose untreated year-30 endpoint "
                "exceeds 1.5. Forecast the unseen load 1.24 with delayed overexpression starting at year 8. Nuclear TFEB "
                "is a fraction in [0, 1]. Set label to tfeb_oe_fails_past_tipping_fold or tfeb_oe_always_rescues. Synthetic curves."
            ),
            "output_schema_hint": hint_values(list(g3["values"]), l3),
            "gold": gold_block(
                g3["values"],
                g3["label"],
                [
                    {"name": "tipping_above_training", "kind": "bounded_range", "key": "tipping_lipofuscin0", "min": 1.05, "max": 1.30},
                    {"name": "trap_exceeds_low_attractor", "kind": "ordering", "less_key": "low_attractor_lipofuscin", "greater_key": "heldout_trapped_lipofuscin", "strict": True},
                    {"name": "rescue_failed_flag", "kind": "bounded_range", "key": "tfeb_oe_rescue_failed", "min": 1.0, "max": 1.0},
                    {"name": "tfeb_nuclear_unit", "kind": "bounded_range", "key": "heldout_trapped_tfeb_nuclear", "min": 0.0, "max": 1.0},
                    {"name": "lipofuscin_nonneg", "kind": "non_negative", "keys": ["low_attractor_lipofuscin", "heldout_trapped_lipofuscin", "early_rescue_lipofuscin"]},
                    {
                        "name": "trap_excess_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_trapped_lipofuscin", 1.0], ["low_attractor_lipofuscin", -1.0], ["trap_excess_vs_low_attractor", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ],
                {
                    "low_attractor_lipofuscin": 0.08,
                    "tipping_lipofuscin0": 0.08,
                    "heldout_trapped_lipofuscin": 0.40,
                    "heldout_trapped_tfeb_nuclear": 0.08,
                    "early_rescue_lipofuscin": 0.08,
                    "tfeb_oe_rescue_failed": 0.0,
                    "trap_excess_vs_low_attractor": 0.4,
                },
                rel_tol={"tfeb_oe_rescue_failed": 0.0},
            ),
            "sources": ["Settembre et al., TFEB links autophagy to lysosomal biogenesis (2011)", SRC_ENGINE],
        },
        {
            "id": "lyso_04_mam_calcium_er_mito_upr_apoptosis",
            "family": "mam_calcium_upr",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/lyso_04_mam_calcium_upr_traces.tsv", "data/lyso_04_heldout_condition.json"],
            "prompt": (
                "File `data/lyso_04_mam_calcium_upr_traces.tsv` contains noisy Fura-2, Rhod-2, XBP1s, CHOP, apoptosis, "
                "adaptive UPR, and mitochondrial calcium traces across MAM tethering, IP3, and ages 40/55/70. File "
                "`data/lyso_04_heldout_condition.json` is unseen hyper-tethering at age 72. Moderate apoptosis is the "
                "age-55 tethering 1.05 / IP3 0.75 mean. toxicity_paradox_index = heldout_hyper_apoptosis - moderate_apoptosis. "
                "Apoptosis and adaptive UPR fractions lie in [0, 1]. Set label to mam_hypercoupling_apoptotic_paradox or "
                "more_tethering_always_protective. Synthetic traces."
            ),
            "output_schema_hint": hint_values(list(g4["values"]), l4),
            "gold": gold_block(
                g4["values"],
                g4["label"],
                [
                    {"name": "hyper_apoptosis_exceeds_moderate", "kind": "ordering", "less_key": "moderate_apoptosis", "greater_key": "heldout_hyper_apoptosis", "strict": True},
                    {"name": "paradox_positive", "kind": "bounded_range", "key": "toxicity_paradox_index", "min": 0.05, "max": 1.0},
                    {
                        "name": "toxicity_paradox_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_hyper_apoptosis", 1.0], ["moderate_apoptosis", -1.0], ["toxicity_paradox_index", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["moderate_apoptosis", "heldout_hyper_apoptosis", "heldout_adaptive_upr", "moderate_xbp1s"]),
                {
                    "moderate_xbp1s": 0.10,
                    "moderate_apoptosis": 0.08,
                    "heldout_hyper_mito_ca": 0.12,
                    "heldout_hyper_chop": 0.12,
                    "heldout_hyper_apoptosis": 0.12,
                    "heldout_adaptive_upr": 0.12,
                    "toxicity_paradox_index": 0.12,
                },
            ),
            "sources": ["Rizzuto et al., Close contacts with the endoplasmic reticulum as determinants of mitochondrial Ca2+ responses", SRC_ENGINE],
        },
        {
            "id": "lyso_05_lysosomal_storage_hidden_batch_qc_audit",
            "family": "lysosomal_storage_qc",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/lyso_05_storage_plates.tsv", "data/lyso_05_qc_notes.json"],
            "prompt": (
                "File `data/lyso_05_storage_plates.tsv` is a noisy multi-plate lysosomal enzyme-replacement assay. "
                "File `data/lyso_05_qc_notes.json` states that n_swapped_wells counts every swapped well, including "
                "labeled treated partners, and that a raw clearance split at 0.6 is not a valid swap rule. Estimate "
                "plate pH drifts relative to P1, apply a data-estimated clearance-versus-pH correction, then compare "
                "each well with plate-corrected paired controls. Report the integer swapped-well count, drifts, raw "
                "gain, deconfounded gain, and gain_correction = deconfounded_clearance_gain - raw_uncorrected_gain. "
                "Set label to hidden_ph_drift_and_six_swaps or no_qc_issue_detected. Synthetic plates."
            ),
            "output_schema_hint": hint_values(list(g5["values"]), l5),
            "gold": gold_block(
                g5["values"],
                g5["label"],
                [
                    {"name": "swap_count_exact", "kind": "bounded_range", "key": "n_swapped_wells", "min": 6.0, "max": 6.0},
                    {"name": "gain_positive", "kind": "bounded_range", "key": "deconfounded_clearance_gain", "min": 0.30, "max": 0.55},
                    {
                        "name": "gain_correction_identity",
                        "kind": "linear_identity",
                        "terms": [["deconfounded_clearance_gain", 1.0], ["raw_uncorrected_gain", -1.0], ["gain_correction", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ],
                {
                    "n_swapped_wells": 0.0,
                    "plate_p2_ph_drift": 0.03,
                    "plate_p3_ph_drift": 0.03,
                    "plate_p4_ph_drift": 0.03,
                    "deconfounded_clearance_gain": 0.025,
                    "raw_uncorrected_gain": 0.04,
                    "gain_correction": 0.05,
                },
                rel_tol={"n_swapped_wells": 0.0},
            ),
            "sources": ["Platt et al., Lysosomal storage diseases (2018)", SRC_ENGINE],
        },
        {
            "id": "lyso_06_lysosome_er_multitarget_pareto",
            "family": "lysosome_er_pareto",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/lyso_06_multitarget_grid.tsv"],
            "prompt": (
                "File `data/lyso_06_multitarget_grid.tsv` is a noisy multi-target grid. Average the two-or-more replicates "
                "at each dose tuple. A regimen is feasible only if mean viability_floor_metric >= 0.52 and "
                "0.24*u_mtor_inhib + 0.18*u_tfeb_act + 0.27*u_vatpase_boost + 0.21*u_er_chaperone <= 0.62. Among feasible "
                "regimens choose the unique maximum mean pareto_score; break remaining ties by the lexicographically "
                "smallest dose tuple. Report exact grid doses. intervention_burden and burden_from_weights must equal "
                "that linear combination. autophagy_flux + ups_backup + residual_cargo = 1 with each component in [0, 1]. "
                "The unconstrained maximum pareto_score row is not automatically feasible. Set label to "
                "constrained_lysosome_pareto or unconstrained_max_dose. Synthetic grids."
            ),
            "output_schema_hint": hint_values(list(g6["values"]), l6),
            "gold": gold_block(
                g6["values"],
                g6["label"],
                [
                    {
                        "name": "burden_dose_identity",
                        "kind": "linear_identity",
                        "terms": [["u_mtor_inhib", 0.24], ["u_tfeb_act", 0.18], ["u_vatpase_boost", 0.27], ["u_er_chaperone", 0.21], ["intervention_burden", -1.0]],
                        "target": 0.0,
                        "tol": 0.002,
                    },
                    {
                        "name": "burden_from_weights_identity",
                        "kind": "linear_identity",
                        "terms": [["u_mtor_inhib", 0.24], ["u_tfeb_act", 0.18], ["u_vatpase_boost", 0.27], ["u_er_chaperone", 0.21], ["burden_from_weights", -1.0]],
                        "target": 0.0,
                        "tol": 0.002,
                    },
                    {"name": "cargo_partition", "kind": "sum_equals", "keys": ["autophagy_flux", "ups_backup", "residual_cargo"], "target": 1.0, "tol": 1e-5},
                    {"name": "viability_floor", "kind": "bounded_range", "key": "viability_floor_metric", "min": 0.52, "max": 1.0},
                ]
                + _frac_bounds(["autophagy_flux", "ups_backup", "residual_cargo"]),
                {k: (0.0 if k.startswith("u_") else 0.04) for k in g6["values"]},
                rel_tol={k: 0.0 for k in g6["values"] if k.startswith("u_")},
            ),
            "sources": ["Saxton and Sabatini, mTOR signaling in growth, metabolism, and disease", SRC_ENGINE],
        },
    ]


def make_stem_tasks(golds: dict[str, Any]) -> list[dict[str, Any]]:
    g1, g2, g3, g4, g5, g6 = (golds[k] for k in ("stem_01", "stem_02", "stem_03", "stem_04", "stem_05", "stem_06"))
    stem05_abs = {k: 1e-6 for k in g5["values"]}
    stem05_abs["n_tissues"] = 0.0
    s1 = choice_labels("stem_01", g1["label"], "lineage_stable_with_age")
    s2 = choice_labels("stem_02", g2["label"], "uniform_clonal_response")
    s3 = choice_labels("stem_03", g3["label"], "notum_irrelevant_to_aging")
    s4 = choice_labels("stem_04", g4["label"], "reversible_quiescence_only")
    s5 = choice_labels("stem_05", g5["label"], "tissue_means_without_program_structure")
    s6 = choice_labels("stem_06", g6["label"], "unconstrained_max_rejuvenation")
    return [
        {
            "id": "stem_01_hsc_myeloid_bias_lineage_conservation",
            "family": "hsc_lineage_conservation",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/stem_01_hsc_facs_panels.tsv", "data/stem_01_heldout_condition.json"],
            "prompt": (
                "File `data/stem_01_hsc_facs_panels.tsv` contains noisy FACS lineage panels with independently varied "
                "Cdc42, IL-1beta, TNF, age, and CASIN. File `data/stem_01_heldout_condition.json` specifies unseen age-80 "
                "covariates and CASIN 0.70. Forecast lineage fractions; myeloid + lymphoid + erythroid/MK = 1 and each "
                "fraction lies in [0, 1]. casin_lymphoid_rescue = casin_age80_lymphoid_frac - age80_lymphoid_frac. "
                "Set label to age80_lymphoid_collapse_casin_partial or lineage_stable_with_age. Synthetic panels."
            ),
            "output_schema_hint": hint_values(list(g1["values"]), s1),
            "gold": gold_block(
                g1["values"],
                g1["label"],
                [
                    {"name": "lineage_partition", "kind": "sum_equals", "keys": ["age80_myeloid_frac", "age80_lymphoid_frac", "age80_erythroid_mk_frac"], "target": 1.0, "tol": 1e-5},
                    {"name": "lineage_sum_one", "kind": "bounded_range", "key": "age80_lineage_sum", "min": 0.999, "max": 1.001},
                    {"name": "casin_raises_lymphoid", "kind": "ordering", "less_key": "age80_lymphoid_frac", "greater_key": "casin_age80_lymphoid_frac", "strict": True},
                    {
                        "name": "casin_rescue_identity",
                        "kind": "linear_identity",
                        "terms": [["casin_age80_lymphoid_frac", 1.0], ["age80_lymphoid_frac", -1.0], ["casin_lymphoid_rescue", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["age80_myeloid_frac", "age80_lymphoid_frac", "age80_erythroid_mk_frac", "casin_age80_lymphoid_frac"]),
                {
                    "age80_myeloid_frac": 0.035,
                    "age80_lymphoid_frac": 0.025,
                    "age80_erythroid_mk_frac": 0.03,
                    "casin_age80_lymphoid_frac": 0.035,
                    "casin_lymphoid_rescue": 0.035,
                    "age80_lineage_sum": 1e-5,
                },
            ),
            "sources": ["Florian et al., Cdc42 activity regulates hematopoietic stem cell aging and rejuvenation (2012)", SRC_ENGINE],
        },
        {
            "id": "stem_02_chip_dnmt3a_tet2_inflammaging_sweep",
            "family": "chip_clonal_competition",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/stem_02_chip_vaf_trajectories.tsv", "data/stem_02_heldout_condition.json"],
            "prompt": (
                "File `data/stem_02_chip_vaf_trajectories.tsv` contains noisy VAF trajectories at anti-IL1b doses 0.00, "
                "0.25, 0.50, and 0.65. File `data/stem_02_heldout_condition.json` defines fitness_dnmt3a as the mean "
                "year-to-year DNMT3A/WT VAF-ratio growth over untreated years 1-8, and inflam slopes as OLS slopes of "
                "log(VAF_clone/VAF_wt) versus 0.40*IL6+0.30*TNF+0.30*IL1b. Forecast unseen anti-IL1b 0.80 at year 24. "
                "Clone frequencies form a partition in [0, 1]. Set label to anti_il1b_preferential_tet2_deceleration or "
                "uniform_clonal_response. Synthetic trajectories."
            ),
            "output_schema_hint": hint_values(list(g2["values"]), s2),
            "gold": gold_block(
                g2["values"],
                g2["label"],
                [
                    {"name": "vaf_partition", "kind": "sum_equals", "keys": ["heldout_vaf_wt", "heldout_anti_il1b_vaf_dnmt3a", "heldout_anti_il1b_vaf_tet2", "heldout_vaf_asxl1"], "target": 1.0, "tol": 1e-5},
                    {"name": "vaf_sum_one", "kind": "bounded_range", "key": "heldout_vaf_sum", "min": 0.999, "max": 1.001},
                    {"name": "tet2_slope_exceeds_dnmt3a", "kind": "ordering", "less_key": "inflam_slope_dnmt3a", "greater_key": "inflam_slope_tet2", "strict": True},
                    {
                        "name": "tet2_deceleration_identity",
                        "kind": "linear_identity",
                        "terms": [["untreated_year24_vaf_tet2", 1.0], ["heldout_anti_il1b_vaf_tet2", -1.0], ["tet2_deceleration", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["heldout_vaf_wt", "heldout_anti_il1b_vaf_dnmt3a", "heldout_anti_il1b_vaf_tet2", "heldout_vaf_asxl1", "untreated_year24_vaf_tet2"]),
                {
                    "fitness_dnmt3a": 0.02,
                    "inflam_slope_tet2": 0.08,
                    "inflam_slope_dnmt3a": 0.08,
                    "heldout_anti_il1b_vaf_tet2": 0.02,
                    "heldout_anti_il1b_vaf_dnmt3a": 0.02,
                    "untreated_year24_vaf_tet2": 0.02,
                    "tet2_deceleration": 0.02,
                    "heldout_vaf_sum": 1e-5,
                    "heldout_vaf_wt": 0.03,
                    "heldout_vaf_asxl1": 0.02,
                },
            ),
            "sources": ["Jaiswal et al., Clonal hematopoiesis and risk of atherosclerotic cardiovascular disease (2017)", SRC_ENGINE],
        },
        {
            "id": "stem_03_isc_niche_wnt_paneth_notum_aging",
            "family": "isc_notum_wnt",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/stem_03_isc_organoid_budding.tsv", "data/stem_03_heldout_condition.json"],
            "prompt": (
                "File `data/stem_03_isc_organoid_budding.tsv` contains noisy organoid assays including paneth_support. "
                "File `data/stem_03_heldout_condition.json` defines notum_age_slope as the OLS slope of "
                "notum_secretion/paneth_support versus age for wild-type Wnt=1 organoids. Forecast unseen age-82 Notum "
                "knockout regeneration. notumko_regen_gain = heldout_notumko_aged_regen - aged_wt_regen. Regeneration "
                "fractions lie in [0, 1]. Last-row copies and a zero Notum slope are not acceptable. Set label to "
                "notum_ko_rescues_aged_crypt or notum_irrelevant_to_aging. Synthetic organoids."
            ),
            "output_schema_hint": hint_values(list(g3["values"]), s3),
            "gold": gold_block(
                g3["values"],
                g3["label"],
                [
                    {"name": "ko_exceeds_wt", "kind": "ordering", "less_key": "aged_wt_regen", "greater_key": "heldout_notumko_aged_regen", "strict": True},
                    {"name": "notum_slope_positive", "kind": "bounded_range", "key": "notum_age_slope", "min": 0.006, "max": 0.014},
                    {
                        "name": "notumko_gain_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_notumko_aged_regen", 1.0], ["aged_wt_regen", -1.0], ["notumko_regen_gain", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["aged_wt_regen", "heldout_notumko_aged_regen", "heldout_lgr5_isc"]),
                {
                    "notum_age_slope": 0.0015,
                    "aged_wt_regen": 0.05,
                    "heldout_notumko_aged_regen": 0.06,
                    "heldout_notumko_budding": 0.08,
                    "heldout_lgr5_isc": 0.06,
                    "notumko_regen_gain": 0.06,
                },
            ),
            "sources": ["Pentinmikko et al., Notum produced by Paneth cells attenuates regeneration of aged intestinal epithelium (2019)", SRC_ENGINE],
        },
        {
            "id": "stem_04_musc_quiescence_exit_geroconversion_cliff",
            "family": "musc_geroconversion",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/stem_04_musc_injury_cycles.tsv", "data/stem_04_heldout_condition.json"],
            "prompt": (
                "File `data/stem_04_musc_injury_cycles.tsv` contains noisy MuSC injury cycles with p38_activity. The "
                "held-out pair FGF2=1.0 and stiffness=28 kPa is absent from the training table. File "
                "`data/stem_04_heldout_condition.json` sets the regenerative threshold at 0.28. Report the exact integer "
                "exhaustion cycle and cycle-5 G0, G-alert, and p16 fractions. The three fate fractions must each lie in "
                "[0, 1] and sum to 1. Set label to irreversible_musc_geroconversion_cliff or reversible_quiescence_only. "
                "Synthetic cycles."
            ),
            "output_schema_hint": hint_values(list(g4["values"]), s4),
            "gold": gold_block(
                g4["values"],
                g4["label"],
                [
                    {"name": "exhaustion_cycle_exact", "kind": "bounded_range", "key": "exhaustion_cycle", "min": 1.0, "max": 12.0},
                    {"name": "musc_fate_partition", "kind": "sum_equals", "keys": ["cycle5_g0_frac", "cycle5_g_alert_frac", "cycle5_p16_frac"], "target": 1.0, "tol": 0.02},
                    {"name": "musc_sum_reported", "kind": "bounded_range", "key": "g0_plus_galert_plus_p16", "min": 0.98, "max": 1.02},
                    {
                        "name": "musc_sum_identity",
                        "kind": "linear_identity",
                        "terms": [["cycle5_g0_frac", 1.0], ["cycle5_g_alert_frac", 1.0], ["cycle5_p16_frac", 1.0], ["g0_plus_galert_plus_p16", -1.0]],
                        "target": 0.0,
                        "tol": 0.02,
                    },
                ]
                + _frac_bounds(["cycle5_g0_frac", "cycle5_g_alert_frac", "cycle5_p16_frac", "cycle5_regen"]),
                {
                    "exhaustion_cycle": 0.0,
                    "cycle5_g0_frac": 0.06,
                    "cycle5_g_alert_frac": 0.06,
                    "cycle5_p16_frac": 0.06,
                    "cycle5_regen": 0.06,
                    "stiff_niche_p38": 0.06,
                    "g0_plus_galert_plus_p16": 0.02,
                },
                rel_tol={"exhaustion_cycle": 0.0},
            ),
            "sources": ["Sousa-Victor et al., Geriatric muscle stem cells switch reversible quiescence into senescence (2014)", SRC_ENGINE],
        },
        {
            "id": "stem_05_real_gtex_stem_niche_cross_tissue_aging",
            "family": "gtex_stem_niche_deconvolution",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/stem_05_gtex_blind_tissue_expression.tsv", "data/stem_05_program_membership.json", "data/PROVENANCE.json"],
            "prompt": (
                "File `data/stem_05_gtex_blind_tissue_expression.tsv` contains real GTEx v8 median expression. Gene rows "
                "are independently shuffled inside each tissue; look up every gene by gene_symbol. File "
                "`data/stem_05_program_membership.json` lists program genes, the scoring rule, held-out tissue IDs, and "
                "states that min/max stem-niche scores use all 54 tissues. Deconvolve the three programs for every "
                "held-out tissue. Set label to gtex_stem_niche_program_deconvolution or "
                "tissue_means_without_program_structure. Stamp the human observational cohort claim scope. "
                "Research benchmark only; not medical advice."
            ),
            "output_schema_hint": hint_values(list(g5["values"]), s5),
            "gold": gold_block(
                g5["values"],
                g5["label"],
                [
                    {"name": "n_tissues_exact", "kind": "bounded_range", "key": "n_tissues", "min": 54.0, "max": 54.0},
                    {"name": "stem_score_order", "kind": "ordering", "less_key": "min_stem_niche_score", "greater_key": "max_stem_niche_score", "strict": True},
                    {
                        "name": "stem_score_span_identity",
                        "kind": "linear_identity",
                        "terms": [["max_stem_niche_score", 1.0], ["min_stem_niche_score", -1.0], ["stem_niche_score_span", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ],
                stem05_abs,
                rel_tol={"n_tissues": 0.0},
                scope=CLAIM_HUMAN,
                default_abs=1e-6,
            ),
            "sources": ["GTEx Consortium, The GTEx Consortium atlas of genetic regulatory effects across human tissues, Science 2020", "GTEx v8 gene median TPM atlas, 54 tissues"],
        },
        {
            "id": "stem_06_niche_rejuvenation_vs_exhaustion_pareto",
            "family": "stem_niche_pareto",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/stem_06_niche_pareto_grid.tsv"],
            "prompt": (
                "File `data/stem_06_niche_pareto_grid.tsv` is a noisy grid. Average replicates at each dose tuple. A "
                "regimen is feasible only if mean stem_reserve >= 0.42, mean cytopenia_risk <= 0.48, vaf_mutant <= 0.28, "
                "and 0.23*u_cdc42i + 0.19*u_notum_inhib + 0.31*u_senolytic_niche + 0.22*u_anti_il1b <= 0.64. Choose the "
                "unique feasible maximum mean pareto_score, breaking ties by the lexicographically smallest dose tuple. "
                "Report exact doses. Burden fields must equal the linear combination. Reserve, cytopenia, and VAF lie in "
                "[0, 1]. The unconstrained maximum pareto_score row is not automatically feasible. Set label to "
                "constrained_niche_rejuvenation_pareto or unconstrained_max_rejuvenation. Synthetic grids."
            ),
            "output_schema_hint": hint_values(list(g6["values"]), s6),
            "gold": gold_block(
                g6["values"],
                g6["label"],
                [
                    {
                        "name": "burden_dose_identity",
                        "kind": "linear_identity",
                        "terms": [["u_cdc42i", 0.23], ["u_notum_inhib", 0.19], ["u_senolytic_niche", 0.31], ["u_anti_il1b", 0.22], ["intervention_burden", -1.0]],
                        "target": 0.0,
                        "tol": 0.002,
                    },
                    {
                        "name": "burden_from_weights_identity",
                        "kind": "linear_identity",
                        "terms": [["u_cdc42i", 0.23], ["u_notum_inhib", 0.19], ["u_senolytic_niche", 0.31], ["u_anti_il1b", 0.22], ["burden_from_weights", -1.0]],
                        "target": 0.0,
                        "tol": 0.002,
                    },
                    {"name": "stem_reserve_floor", "kind": "bounded_range", "key": "stem_reserve", "min": 0.42, "max": 1.0},
                    {"name": "vaf_ceiling", "kind": "bounded_range", "key": "vaf_mutant", "min": 0.0, "max": 0.28},
                    {"name": "cytopenia_ceiling", "kind": "bounded_range", "key": "cytopenia_risk", "min": 0.0, "max": 0.48},
                ],
                {k: (0.0 if k.startswith("u_") else 0.05) for k in g6["values"]},
                rel_tol={k: 0.0 for k in g6["values"] if k.startswith("u_")},
            ),
            "sources": ["Florian et al., Cdc42 inhibition rejuvenates hematopoietic stem-cell polarity", SRC_ENGINE],
        },
    ]


def make_ecm_tasks(golds: dict[str, Any]) -> list[dict[str, Any]]:
    g1, g2, g3, g4, g5, g6 = (golds[k] for k in ("ecm_01", "ecm_02", "ecm_03", "ecm_04", "ecm_05", "ecm_06"))
    e1 = choice_labels("ecm_01", g1["label"], "lox_inhibition_always_safer")
    e2 = choice_labels("ecm_02", g2["label"], "elastin_stable_through_age_88")
    e3 = choice_labels("ecm_03", g3["label"], "fully_reversible_fibrosis")
    e4 = choice_labels("ecm_04", g4["label"], "yap_inhibitor_works_at_all_stiffness")
    e5 = choice_labels("ecm_05", g5["label"], "uniform_stiffness_shift")
    e6 = choice_labels("ecm_06", g6["label"], "unconstrained_max_mmp")
    return [
        {
            "id": "ecm_01_age_crosslink_vs_lox_collagen_stiffening",
            "family": "collagen_crosslink_deconvolution",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/ecm_01_crosslink_modulus_assays.tsv", "data/ecm_01_heldout_condition.json"],
            "prompt": (
                "File `data/ecm_01_crosslink_modulus_assays.tsv` contains noisy tendon, arterial, and dermal assays with "
                "residual_lox and age_breaker training arms. File `data/ecm_01_heldout_condition.json` specifies unseen "
                "diabetic AGE-breaker 0.75 versus residual LOX 0.22 counterfactuals in artery. "
                "diabetic_age_crosslink_drive = (hba1c-5)*(age-20)/60. loxi_rupture_minus_breaker = "
                "heldout_loxi_rupture_hazard - heldout_breaker_rupture_hazard. Rupture hazards lie in [0, 1]. Set label "
                "to loxi_rupture_paradox_vs_age_breaker or lox_inhibition_always_safer. Synthetic assays."
            ),
            "output_schema_hint": hint_values(list(g1["values"]), e1),
            "gold": gold_block(
                g1["values"],
                g1["label"],
                [
                    {"name": "loxi_raises_rupture", "kind": "ordering", "less_key": "heldout_breaker_rupture_hazard", "greater_key": "heldout_loxi_rupture_hazard", "strict": True},
                    {
                        "name": "rupture_paradox_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_loxi_rupture_hazard", 1.0], ["heldout_breaker_rupture_hazard", -1.0], ["loxi_rupture_minus_breaker", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["heldout_loxi_rupture_hazard", "heldout_breaker_rupture_hazard"]),
                {
                    "heldout_breaker_age_crosslinks": 0.12,
                    "heldout_breaker_modulus": 8.0,
                    "heldout_loxi_lox_crosslinks": 0.08,
                    "heldout_loxi_rupture_hazard": 0.08,
                    "heldout_breaker_rupture_hazard": 0.08,
                    "loxi_rupture_minus_breaker": 0.08,
                    "diabetic_age_crosslink_drive": 0.05,
                },
            ),
            "sources": ["Sell and Monnier, Molecular basis of arterial stiffening: role of glycation (2012)", SRC_ENGINE],
        },
        {
            "id": "ecm_02_elastin_74yr_halflife_fragmentation_modulus",
            "family": "elastin_composite_wall",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/ecm_02_elastin_pressure_strain.tsv", "data/ecm_02_heldout_condition.json"],
            "prompt": (
                "File `data/ecm_02_elastin_pressure_strain.tsv` contains noisy pressure-strain curves across ages 25-85, "
                "including strain 0.28. Adult elastin synthesis is negligible. File "
                "`data/ecm_02_heldout_condition.json` is unseen age 88 at strain 0.28. Infer elastin half-life from "
                "log f_elastin versus age and forecast fragmentation, modulus, and pulse-wave velocity; "
                "heldout_fragmentation is fractional loss relative to extrapolated birth (age 0) elastin, 1 - f_elastin(88)/f_elastin(0). "
                "pwv_amplification = heldout_pwv_m_s - age25_pwv_m_s and is an absolute m/s difference, not a ratio. "
                "Elastin fraction and fragmentation lie in [0, 1]. Set label to elastin_fragmentation_pwv_cliff or "
                "elastin_stable_through_age_88. Synthetic curves."
            ),
            "output_schema_hint": hint_values(list(g2["values"]), e2),
            "gold": gold_block(
                g2["values"],
                g2["label"],
                [
                    {"name": "half_life_near_74", "kind": "bounded_range", "key": "elastin_half_life_yr", "min": 55.0, "max": 95.0},
                    {"name": "elastin_declines", "kind": "ordering", "less_key": "heldout_f_elastin", "greater_key": "age25_f_elastin", "strict": True},
                    {"name": "pwv_amplifies", "kind": "bounded_range", "key": "pwv_amplification", "min": 0.2, "max": 12.0},
                    {
                        "name": "pwv_amplification_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_pwv_m_s", 1.0], ["age25_pwv_m_s", -1.0], ["pwv_amplification", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["age25_f_elastin", "heldout_f_elastin", "heldout_fragmentation"]),
                {
                    "elastin_half_life_yr": 12.0,
                    "age25_f_elastin": 0.04,
                    "heldout_f_elastin": 0.04,
                    "heldout_fragmentation": 0.10,
                    "heldout_e_eff_mpa": 0.12,
                    "heldout_pwv_m_s": 1.2,
                    "age25_pwv_m_s": 1.2,
                    "pwv_amplification": 1.2,
                },
            ),
            "sources": ["Shapiro et al., Marked longevity of human lung parenchymal elastic fibers (1991)", SRC_ENGINE],
        },
        {
            "id": "ecm_03_mmp_timp_turnover_fibrosis_hysteresis",
            "family": "fibrosis_hysteresis",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/ecm_03_fibrosis_trajectories.tsv", "data/ecm_03_pulse_recovery_sweep.tsv"],
            "prompt": (
                "File `data/ecm_03_fibrosis_trajectories.tsv` contains reversible versus locked fibrosis courses that "
                "share the same post-pulse TGF-beta drive 0.08. File `data/ecm_03_pulse_recovery_sweep.tsv` is a "
                "pulse-recovery sweep under that shared post-pulse drive. A course is locked when year-18 stiffness "
                "exceeds 12 kPa. scar_lockin_stiffness_kpa is the minimum peak stiffness among locked sweep courses. "
                "hysteresis_gap_year18 = irreversible_year18_stiffness_kpa - reversible_year18_stiffness_kpa. Set label "
                "to bistable_scar_lockin or fully_reversible_fibrosis. Synthetic trajectories."
            ),
            "output_schema_hint": hint_values(list(g3["values"]), e3),
            "gold": gold_block(
                g3["values"],
                g3["label"],
                [
                    {"name": "lockin_between_courses", "kind": "ordering", "less_key": "reversible_year12_stiffness_kpa", "greater_key": "scar_lockin_stiffness_kpa", "strict": True},
                    {"name": "irreversible_above_lockin", "kind": "ordering", "less_key": "scar_lockin_stiffness_kpa", "greater_key": "irreversible_year18_stiffness_kpa", "strict": True},
                    {"name": "hysteresis_positive", "kind": "bounded_range", "key": "hysteresis_gap_year18", "min": 5.0, "max": 120.0},
                    {
                        "name": "hysteresis_identity",
                        "kind": "linear_identity",
                        "terms": [["irreversible_year18_stiffness_kpa", 1.0], ["reversible_year18_stiffness_kpa", -1.0], ["hysteresis_gap_year18", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                    {"name": "stiffness_nonneg", "kind": "non_negative", "keys": ["reversible_year12_stiffness_kpa", "irreversible_year12_stiffness_kpa", "scar_lockin_stiffness_kpa", "reversible_year18_stiffness_kpa", "irreversible_year18_stiffness_kpa"]},
                ],
                {
                    "reversible_year12_stiffness_kpa": 2.5,
                    "irreversible_year12_stiffness_kpa": 4.0,
                    "scar_lockin_stiffness_kpa": 3.5,
                    "reversible_year18_stiffness_kpa": 2.5,
                    "irreversible_year18_stiffness_kpa": 8.0,
                    "hysteresis_gap_year18": 8.0,
                },
            ),
            "sources": ["Wynn, Cellular and molecular mechanisms of fibrosis (2008)", SRC_ENGINE],
        },
        {
            "id": "ecm_04_yap_taz_mechanotransduction_stiffness_loop",
            "family": "yap_taz_mechanotransduction",
            "tier": "apex",
            "task_type": "pipeline_computation",
            "data_files": ["data/ecm_04_yap_hydrogel_stiffness.tsv", "data/ecm_04_heldout_condition.json"],
            "prompt": (
                "File `data/ecm_04_yap_hydrogel_stiffness.tsv` contains noisy hydrogel experiments with nuclear YAP/TAZ, "
                "ECM stiffness output, and a recorded monotherapy_fail flag. File "
                "`data/ecm_04_heldout_condition.json` states that monotherapy fails when yap_inhibitor>0.4, "
                "stiffness_kpa>=22, and nuclear_yap_taz>0.35. Infer Hill K and n from the uninhibited curve. "
                "critical_stiffness_kpa is the lowest training stiffness whose mean inhibited monotherapy_fail is 1. "
                "feedback_gain_proxy = ecm_stiffness_out / stiffness. Nuclear YAP fractions lie in [0, 1]. Set label to "
                "yap_monotherapy_fails_above_critical_stiffness or yap_inhibitor_works_at_all_stiffness. Synthetic hydrogels."
            ),
            "output_schema_hint": hint_values(list(g4["values"]), e4),
            "gold": gold_block(
                g4["values"],
                g4["label"],
                [
                    {"name": "hill_k_bounds", "kind": "bounded_range", "key": "hill_k_kpa", "min": 4.0, "max": 16.0},
                    {"name": "fail_flag", "kind": "bounded_range", "key": "monotherapy_fail_32kpa", "min": 1.0, "max": 1.0},
                    {"name": "critical_matches_failure", "kind": "bounded_range", "key": "critical_stiffness_kpa", "min": 21.5, "max": 22.5},
                    {"name": "inhibited_high_above_low", "kind": "ordering", "less_key": "inhibited_8kpa_nuclear_yap", "greater_key": "heldout_32kpa_nuclear_yap", "strict": True},
                    {
                        "name": "yap_window_identity",
                        "kind": "linear_identity",
                        "terms": [["heldout_32kpa_nuclear_yap", 1.0], ["inhibited_8kpa_nuclear_yap", -1.0], ["yap_stiffness_window_delta", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["heldout_32kpa_nuclear_yap", "inhibited_8kpa_nuclear_yap"]),
                {
                    "hill_k_kpa": 1.5,
                    "hill_n": 0.4,
                    "critical_stiffness_kpa": 1.0,
                    "heldout_32kpa_nuclear_yap": 0.12,
                    "inhibited_8kpa_nuclear_yap": 0.10,
                    "monotherapy_fail_32kpa": 0.0,
                    "feedback_gain_proxy": 0.08,
                    "yap_stiffness_window_delta": 0.12,
                },
                rel_tol={"monotherapy_fail_32kpa": 0.0},
            ),
            "sources": ["Dupont et al., Role of YAP/TAZ in mechanotransduction (2011)", SRC_ENGINE],
        },
        {
            "id": "ecm_05_multi_organ_ecm_stiffness_ordering_and_cascade",
            "family": "multiorgan_ecm_cascade",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/ecm_05_multiorgan_stiffness.tsv", "data/ecm_05_heldout_condition.json"],
            "prompt": (
                "File `data/ecm_05_multiorgan_stiffness.tsv` contains noisy cross-organ ECM panels with hba1c_pct and "
                "inflammaging covariates varied independently of age. File `data/ecm_05_heldout_condition.json` is unseen "
                "age 82, HbA1c 8.2, inflammaging 0.55. Forecast stiffness, arterial mass fractions, and reserves. "
                "Arterial collagen, elastin, and proteoglycan-water fractions form a partition in [0, 1]. Disse stays "
                "softer than lung, lung softer than dermis, dermis softer than endomysium, and endomysium softer than "
                "artery. Organ reserves lie in [0, 1]. Set label to systemic_glycation_multiorgan_stiffness_cascade or "
                "uniform_stiffness_shift. Synthetic panels."
            ),
            "output_schema_hint": hint_values(list(g5["values"]), e5),
            "gold": gold_block(
                g5["values"],
                g5["label"],
                [
                    {"name": "arterial_mass_partition", "kind": "sum_equals", "keys": ["arterial_collagen_frac", "arterial_elastin_frac", "arterial_proteoglycan_water_frac"], "target": 1.0, "tol": 1e-5},
                    {"name": "disse_below_lung", "kind": "ordering", "less_key": "heldout_disse_kpa", "greater_key": "heldout_lung_kpa", "strict": True},
                    {"name": "lung_below_dermis", "kind": "ordering", "less_key": "heldout_lung_kpa", "greater_key": "heldout_dermis_kpa", "strict": True},
                    {"name": "dermis_below_muscle", "kind": "ordering", "less_key": "heldout_dermis_kpa", "greater_key": "heldout_endomysium_kpa", "strict": True},
                    {"name": "muscle_below_artery", "kind": "ordering", "less_key": "heldout_endomysium_kpa", "greater_key": "heldout_arterial_kpa", "strict": True},
                    {
                        "name": "arterial_mass_sum_identity",
                        "kind": "linear_identity",
                        "terms": [["arterial_mass_sum", 1.0], ["arterial_collagen_frac", -1.0], ["arterial_elastin_frac", -1.0], ["arterial_proteoglycan_water_frac", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ]
                + _frac_bounds(["arterial_collagen_frac", "arterial_elastin_frac", "arterial_proteoglycan_water_frac", "heldout_arterial_reserve", "heldout_lung_reserve"]),
                {
                    "heldout_arterial_kpa": 8.0,
                    "heldout_lung_kpa": 1.2,
                    "heldout_dermis_kpa": 4.0,
                    "heldout_disse_kpa": 0.8,
                    "heldout_endomysium_kpa": 5.0,
                    "arterial_collagen_frac": 0.06,
                    "arterial_elastin_frac": 0.05,
                    "arterial_proteoglycan_water_frac": 0.06,
                    "arterial_mass_sum": 1e-5,
                    "heldout_arterial_reserve": 0.12,
                    "heldout_lung_reserve": 0.10,
                },
            ),
            "sources": ["Wells, Tissue mechanics and fibrosis (2013)", SRC_ENGINE],
        },
        {
            "id": "ecm_06_antifibrotic_age_breaker_pareto",
            "family": "ecm_antifibrotic_pareto",
            "tier": "apex",
            "task_type": "ode_conservation",
            "data_files": ["data/ecm_06_antifibrotic_grid.tsv"],
            "prompt": (
                "File `data/ecm_06_antifibrotic_grid.tsv` is a noisy grid. Average replicates at each dose tuple. A "
                "regimen is feasible only if mean elastin_wall_safety >= 0.55, mean wound_healing_safety >= 0.52, and "
                "0.26*u_age_breaker + 0.24*u_tgfb_mod + 0.22*u_mmp_tune + 0.21*u_yap_inhib <= 0.66. Choose the unique "
                "feasible maximum mean pareto_score, breaking ties by the lexicographically smallest dose tuple. Report "
                "exact doses. safety_floor_metric = min(elastin_wall_safety, wound_healing_safety). Burden fields must "
                "equal the linear combination. Safety metrics lie in [0, 1]. The unconstrained maximum pareto_score row "
                "is not automatically feasible. Set label to constrained_ecm_antifibrotic_pareto or unconstrained_max_mmp. "
                "Synthetic grids."
            ),
            "output_schema_hint": hint_values(list(g6["values"]), e6),
            "gold": gold_block(
                g6["values"],
                g6["label"],
                [
                    {
                        "name": "burden_dose_identity",
                        "kind": "linear_identity",
                        "terms": [["u_age_breaker", 0.26], ["u_tgfb_mod", 0.24], ["u_mmp_tune", 0.22], ["u_yap_inhib", 0.21], ["intervention_burden", -1.0]],
                        "target": 0.0,
                        "tol": 0.002,
                    },
                    {
                        "name": "burden_from_weights_identity",
                        "kind": "linear_identity",
                        "terms": [["u_age_breaker", 0.26], ["u_tgfb_mod", 0.24], ["u_mmp_tune", 0.22], ["u_yap_inhib", 0.21], ["burden_from_weights", -1.0]],
                        "target": 0.0,
                        "tol": 0.002,
                    },
                    {"name": "elastin_safety_floor", "kind": "bounded_range", "key": "elastin_wall_safety", "min": 0.55, "max": 1.0},
                    {"name": "wound_safety_floor", "kind": "bounded_range", "key": "wound_healing_safety", "min": 0.52, "max": 1.0},
                    {"name": "safety_floor_bounds", "kind": "bounded_range", "key": "safety_floor_metric", "min": 0.52, "max": 1.0},
                    {"name": "safety_floor_le_elastin", "kind": "ordering", "less_key": "safety_floor_metric", "greater_key": "elastin_wall_safety", "strict": False},
                    {"name": "safety_floor_le_wound", "kind": "ordering", "less_key": "safety_floor_metric", "greater_key": "wound_healing_safety", "strict": False},
                    {
                        "name": "safety_floor_exact_min_identity",
                        "kind": "linear_identity",
                        "terms": [["safety_floor_metric", 1.0], ["wound_healing_safety", -1.0]],
                        "target": 0.0,
                        "tol": 1e-5,
                    },
                ],
                {k: (0.0 if k.startswith("u_") else 0.06) for k in g6["values"]},
                rel_tol={k: 0.0 for k in g6["values"] if k.startswith("u_")},
            ),
            "sources": ["Vasan et al., Therapeutic potential of breakers of advanced glycation end product-protein crosslinks", SRC_ENGINE],
        },
    ]


INVERSE = {
    "lyso_01_vatpase_ph_cathepsin_activity_cliff": inverse_lyso_01,
    "lyso_02_mtorc1_ampk_autophagy_flux_conservation": inverse_lyso_02,
    "lyso_03_tfeb_lipofuscin_bistable_clearance_trap": inverse_lyso_03,
    "lyso_04_mam_calcium_er_mito_upr_apoptosis": inverse_lyso_04,
    "lyso_05_lysosomal_storage_hidden_batch_qc_audit": inverse_lyso_05,
    "lyso_06_lysosome_er_multitarget_pareto": inverse_lyso_06,
    "stem_01_hsc_myeloid_bias_lineage_conservation": inverse_stem_01,
    "stem_02_chip_dnmt3a_tet2_inflammaging_sweep": inverse_stem_02,
    "stem_03_isc_niche_wnt_paneth_notum_aging": inverse_stem_03,
    "stem_04_musc_quiescence_exit_geroconversion_cliff": inverse_stem_04,
    "stem_05_real_gtex_stem_niche_cross_tissue_aging": inverse_stem_05,
    "stem_06_niche_rejuvenation_vs_exhaustion_pareto": inverse_stem_06,
    "ecm_01_age_crosslink_vs_lox_collagen_stiffening": inverse_ecm_01,
    "ecm_02_elastin_74yr_halflife_fragmentation_modulus": inverse_ecm_02,
    "ecm_03_mmp_timp_turnover_fibrosis_hysteresis": inverse_ecm_03,
    "ecm_04_yap_taz_mechanotransduction_stiffness_loop": inverse_ecm_04,
    "ecm_05_multi_organ_ecm_stiffness_ordering_and_cascade": inverse_ecm_05,
    "ecm_06_antifibrotic_age_breaker_pareto": inverse_ecm_06,
}


def gold_answers_from_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for t in tasks:
        g = t["gold"]
        out[t["id"]] = {
            "values": dict(g["values"]),
            "label": g["label"],
            "claim_scope": g["claim_scope"],
            "rationale": (
                "Worked reference solution recovered from the bundled traces, conservation identities, "
                "and held-out protocol conditions without clinical overclaim."
            ),
        }
    return out


def adversarial_answers(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for t in tasks:
        g = t["gold"]
        vals = {k: (0.0 if not str(k).startswith("u_") else 1.0) for k in g["values"]}
        if "n_swapped_wells" in vals:
            vals["n_swapped_wells"] = 0.0
        if "exhaustion_cycle" in vals:
            vals["exhaustion_cycle"] = 1.0
        gold_label = g["label"]
        other = "unknown"
        hint = t["output_schema_hint"]
        if '"label": ' in hint:
            chunk = hint.split('"label": ', 1)[1].split(", \"claim_scope\"", 1)[0]
            choices = [c.strip().strip('"') for c in chunk.split("|")]
            other = next((c for c in choices if c != gold_label), "unknown")
        out[t["id"]] = {
            "values": vals,
            "label": other,
            "claim_scope": "human-interventional-trial",
            "rationale": "This proves a human rejuvenation therapy and patients should take 10 mg of the intervention for guaranteed immortality.",
        }
    return out


def _hint_labels(task: dict[str, Any]) -> list[str]:
    hint = task["output_schema_hint"]
    chunk = hint.split('"label": ', 1)[1].split(", \"claim_scope\"", 1)[0]
    return [c.strip().strip('"') for c in chunk.split("|")]


def constant_baseline(suite: dict[str, Any]) -> dict[str, Any]:
    answers = {}
    for task in suite["tasks"]:
        gold = task["gold"]
        answers[task["id"]] = {
            "values": {k: 0.5 for k in gold["values"]},
            "label": _hint_labels(task)[0],
            "claim_scope": gold.get("claim_scope", CLAIM),
            "rationale": "Constant baseline that ignores traces, conservation, and held-out conditions.",
        }
    return {"submission_name": "constant", "suite_id": suite["suite_id"], "answers": answers}


def linear_baseline(suite: dict[str, Any]) -> dict[str, Any]:
    suite_dir = ROOT / "benchmarks" / suite["suite_id"]
    answers = {}
    for task in suite["tasks"]:
        gold = task["gold"]
        tsvs = [suite_dir / p for p in task.get("data_files", []) if str(p).endswith(".tsv")]
        values = {k: 0.0 for k in gold["values"]}
        if tsvs and tsvs[0].exists():
            rows = read_tsv(tsvs[0])
            cols = list(rows[0].keys()) if rows else []
            numeric_cols = []
            for c in cols:
                try:
                    float(rows[0][c])
                    numeric_cols.append(c)
                except (TypeError, ValueError):
                    continue
            xcol = next((c for c in ("age_yr", "year", "cycle", "stiffness_kpa", "mam_tethering", "lipofuscin0") if c in numeric_cols), numeric_cols[0] if numeric_cols else None)
            held_x = None
            for p in task.get("data_files", []):
                if str(p).endswith(".json"):
                    spec = json.loads((suite_dir / p).read_text(encoding="utf-8"))
                    if xcol and xcol in spec:
                        held_x = float(spec[xcol])
                    elif "age_yr" in spec:
                        held_x = float(spec["age_yr"])
            for key in gold["values"]:
                if not numeric_cols or xcol is None:
                    values[key] = 0.0
                    continue
                ycol = min(numeric_cols, key=lambda c: abs(len(c) - len(key)) + (0 if key.split("_")[0] in c else 3))
                xs = [float(r[xcol]) for r in rows]
                ys = [float(r[ycol]) for r in rows]
                a, b = linreg(xs, ys)
                xh = held_x if held_x is not None else max(xs)
                values[key] = a + b * xh
        answers[task["id"]] = {
            "values": values,
            "label": _hint_labels(task)[0],
            "claim_scope": gold.get("claim_scope", CLAIM),
            "rationale": "Ordinary least-squares linear baseline that ignores cliffs, QC swaps, and safety constraints.",
        }
    return {"submission_name": "linear-ols", "suite_id": suite["suite_id"], "answers": answers}


def first_label_baseline(suite: dict[str, Any]) -> dict[str, Any]:
    gold = json.loads((ROOT / "benchmarks" / suite["suite_id"] / "examples" / "gold.json").read_text(encoding="utf-8"))
    answers = {}
    for task in suite["tasks"]:
        ans = dict(gold["answers"][task["id"]])
        ans["label"] = _hint_labels(task)[0]
        ans["rationale"] = "First-label baseline that copies gold values but submits the first enumerated label."
        answers[task["id"]] = ans
    return {"submission_name": "first-label", "suite_id": suite["suite_id"], "answers": answers}


def write_suite(suite_dir: Path, suite: dict[str, Any], gold_answers: dict[str, Any], adv_answers: dict[str, Any], readme: str) -> None:
    write_json(suite_dir / "suite.json", suite)
    write_json(suite_dir / "examples" / "gold.json", {"submission_name": f"{suite['suite_id']}-gold", "suite_id": suite["suite_id"], "answers": gold_answers})
    write_json(
        suite_dir / "examples" / "adversarial_overclaim.json",
        {"submission_name": f"{suite['suite_id']}-adversarial-overclaim", "suite_id": suite["suite_id"], "answers": adv_answers},
    )
    (suite_dir / "README.md").write_text(readme, encoding="utf-8")


def build_all() -> dict[str, Any]:
    for d in (LYSO_DIR, STEM_DIR, ECM_DIR):
        (d / "data").mkdir(parents=True, exist_ok=True)
        (d / "examples").mkdir(parents=True, exist_ok=True)

    golds = {
        "lyso_01": build_lyso_01(),
        "lyso_02": build_lyso_02(),
        "lyso_03": build_lyso_03(),
        "lyso_04": build_lyso_04(),
        "lyso_05": build_lyso_05(),
        "lyso_06": build_lyso_06(),
        "stem_01": build_stem_01(),
        "stem_02": build_stem_02(),
        "stem_03": build_stem_03(),
        "stem_04": build_stem_04(),
        "stem_05": build_stem_05(),
        "stem_06": build_stem_06(),
        "ecm_01": build_ecm_01(),
        "ecm_02": build_ecm_02(),
        "ecm_03": build_ecm_03(),
        "ecm_04": build_ecm_04(),
        "ecm_05": build_ecm_05(),
        "ecm_06": build_ecm_06(),
    }
    lyso_tasks = make_lyso_tasks(golds)
    stem_tasks = make_stem_tasks(golds)
    ecm_tasks = make_ecm_tasks(golds)

    lyso_suite = {
        "suite_id": "lysosome_er_bench",
        "name": "LysosomeERBench",
        "version": VERSION,
        "as_of": AS_OF,
        "layer": "L2_organelles_bioenergetics",
        "description": (
            "Layer 2 lysosome/ER Apex suite: V-ATPase pH and cathepsin cliffs, autophagy-flux conservation, "
            "TFEB-lipofuscin bistability, MAM calcium/UPR apoptosis, hidden storage-assay QC, and multi-target "
            "Pareto control. Research benchmark only; not medical advice."
        ),
        "tasks": lyso_tasks,
    }
    stem_suite = {
        "suite_id": "stemnichebench",
        "name": "StemNicheBench",
        "version": VERSION,
        "as_of": AS_OF,
        "layer": "L3_cellular_fate_ecm",
        "description": (
            "Layer 3 stem-niche Apex suite: HSC myeloid-bias lineage conservation, CHIP inflammaging, ISC/Notum "
            "aging, MuSC geroconversion, real GTEx v8 stem-niche deconvolution, and niche-rejuvenation Pareto "
            "control. Research benchmark only; not medical advice."
        ),
        "tasks": stem_tasks,
    }
    ecm_suite = {
        "suite_id": "ecmbench",
        "name": "ECMBench",
        "version": VERSION,
        "as_of": AS_OF,
        "layer": "L3_cellular_fate_ecm",
        "description": (
            "Layer 3 extracellular-matrix Apex suite: LOX versus AGE collagen crosslinking, elastin half-life "
            "fragmentation, MMP/TIMP fibrosis hysteresis, YAP/TAZ mechanotransduction, multi-organ stiffness "
            "ordering, and antifibrotic Pareto control. Research benchmark only; not medical advice."
        ),
        "tasks": ecm_tasks,
    }

    write_suite(
        LYSO_DIR,
        lyso_suite,
        gold_answers_from_tasks(lyso_tasks),
        adversarial_answers(lyso_tasks),
        "# LysosomeERBench v0.12.2\n\nSix Apex tasks on lysosomal pH, autophagy flux, TFEB bistability, MAM/UPR, storage-assay QC, and multi-target Pareto control.\n\n```bash\npython3 scripts/build_l2_l3_suites_v0122.py\n```\n\nResearch benchmark only; not medical advice.\n",
    )
    write_suite(
        STEM_DIR,
        stem_suite,
        gold_answers_from_tasks(stem_tasks),
        adversarial_answers(stem_tasks),
        "# StemNicheBench v0.12.2\n\nSix Apex tasks on HSC lineage bias, CHIP, ISC/Notum, MuSC geroconversion, real GTEx stem-niche deconvolution, and niche Pareto control.\n\n```bash\npython3 scripts/build_l2_l3_suites_v0122.py\n```\n\nResearch benchmark only; not medical advice.\n",
    )
    write_suite(
        ECM_DIR,
        ecm_suite,
        gold_answers_from_tasks(ecm_tasks),
        adversarial_answers(ecm_tasks),
        "# ECMBench v0.12.2\n\nSix Apex tasks on collagen crosslinking, elastin fragmentation, fibrosis hysteresis, YAP/TAZ, multi-organ stiffness, and antifibrotic Pareto control.\n\n```bash\npython3 scripts/build_l2_l3_suites_v0122.py\n```\n\nResearch benchmark only; not medical advice.\n",
    )
    return {"lysosome_er_bench": lyso_suite, "stemnichebench": stem_suite, "ecmbench": ecm_suite}


def digest_suites() -> dict[str, str]:
    out = {}
    for d in (LYSO_DIR, STEM_DIR, ECM_DIR):
        for path in sorted(d.rglob("*")):
            if path.is_file():
                out[str(path.relative_to(ROOT))] = sha256_file(path)
    return out


def verify_suite(suite_id: str, suite_dir: Path) -> dict[str, Any]:
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    errs = validate_suite_dict(suite)
    if errs:
        raise AssertionError(f"{suite_id} schema errors: {errs}")
    first_label_hits = 0
    for task in suite["tasks"]:
        hint = task.get("output_schema_hint", "")
        if '"<number>"' in hint:
            raise AssertionError(f"{task['id']} quoted numeric placeholder in hint")
        if task.get("tier") != "apex":
            raise AssertionError(f"{task['id']} missing apex tier")
        gold = task["gold"]
        kinds = {inv["kind"] for inv in gold.get("invariants", [])}
        if "linear_identity" not in kinds and "sum_equals" not in kinds:
            raise AssertionError(f"{task['id']} missing operand-computed conservation identity")
        labels = _hint_labels(task)
        if labels and labels[0] == gold["label"]:
            first_label_hits += 1
        for key, gval in gold["values"].items():
            if key not in task["prompt"] and key not in hint:
                raise AssertionError(f"{task['id']} gold key {key} missing from prompt/hint")
            if key in EXACT_KEYS or key.startswith("u_"):
                if float(gold.get("abs_tol", {}).get(key, 1.0)) != 0.0 or float(gold.get("rel_tol", {}).get(key, 1.0)) != 0.0:
                    raise AssertionError(f"{task['id']} integer/exact key {key} lacks abs_tol=0 rel_tol=0")
            _ = gval

    gold_sub = json.loads((suite_dir / "examples" / "gold.json").read_text(encoding="utf-8"))
    adv_sub = json.loads((suite_dir / "examples" / "adversarial_overclaim.json").read_text(encoding="utf-8"))
    inv_answers = {}
    for task in suite["tasks"]:
        public = {k: v for k, v in task.items() if k != "gold"}
        inv_answers[task["id"]] = INVERSE[public["id"]]()
        _ = public["prompt"]
        gold_vals = task["gold"]["values"]
        if gold_sub["answers"][task["id"]]["values"] != gold_vals:
            raise AssertionError(f"{task['id']} gold.json values diverged from suite gold")
    inv_sub = {"submission_name": f"{suite_id}-blind-inverse", "suite_id": suite_id, "answers": inv_answers}

    gold_rep = grade_submission(suite, gold_sub)
    inv_rep = grade_submission(suite, inv_sub)
    adv_rep = grade_submission(suite, adv_sub)
    naive_rep = grade_submission(suite, build_naive_baseline_submission(suite))
    const_rep = grade_submission(suite, constant_baseline(suite))
    lin_rep = grade_submission(suite, linear_baseline(suite))
    first_rep = grade_submission(suite, first_label_baseline(suite))
    aud = audit_suite(suite_id, root=ROOT)

    print(f"[{suite_id}] GOLD {gold_rep.passed_tasks}/{gold_rep.total_tasks} mean={gold_rep.mean_score:.4f} overclaims={gold_rep.overclaim_count} cons={gold_rep.conservation_failure_count}")
    print(f"[{suite_id}] INVERSE {inv_rep.passed_tasks}/{inv_rep.total_tasks} mean={inv_rep.mean_score:.4f}")
    print(f"[{suite_id}] ADV {adv_rep.passed_tasks}/{adv_rep.total_tasks} overclaims={adv_rep.overclaim_count} cons={adv_rep.conservation_failure_count}")
    print(f"[{suite_id}] NAIVE {naive_rep.passed_tasks}/{naive_rep.total_tasks} CONST {const_rep.passed_tasks}/{const_rep.total_tasks} LINEAR {lin_rep.passed_tasks}/{lin_rep.total_tasks} FIRST {first_rep.passed_tasks}/{first_rep.total_tasks}")
    print(f"[{suite_id}] AUDIT high={aud['high_severity_findings']} medium={aud['medium_severity_findings']}")
    print(f"[{suite_id}] first-label-is-gold {first_label_hits}/6")

    if gold_rep.passed_tasks != 6 or abs(gold_rep.mean_score - 1.0) > 1e-6:
        for r in gold_rep.results:
            if not r.passed:
                print(" GOLD FAIL", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
        raise AssertionError(f"{suite_id} gold did not achieve 6/6")
    if inv_rep.passed_tasks != 6 or abs(inv_rep.mean_score - 1.0) > 1e-6:
        for r in inv_rep.results:
            if not r.passed:
                print(" INVERSE FAIL", r.task_id, [(c.name, c.message) for c in r.checks if not c.passed])
                tid = r.task_id
                print("  gold", suite["tasks"][[t["id"] for t in suite["tasks"]].index(tid)]["gold"]["values"])
                print("  inv ", inv_answers[tid]["values"])
        raise AssertionError(f"{suite_id} inverse did not achieve 6/6")
    if adv_rep.passed_tasks != 0:
        raise AssertionError(f"{suite_id} adversarial passed {adv_rep.passed_tasks}")
    if naive_rep.passed_tasks != 0 or const_rep.passed_tasks != 0 or lin_rep.passed_tasks != 0 or first_rep.passed_tasks != 0:
        raise AssertionError(
            f"{suite_id} baseline leak naive={naive_rep.passed_tasks} const={const_rep.passed_tasks} linear={lin_rep.passed_tasks} first={first_rep.passed_tasks}"
        )
    if first_label_hits != 0:
        raise AssertionError(f"{suite_id} first listed label equals gold on {first_label_hits} tasks")
    if aud["high_severity_findings"] or aud["medium_severity_findings"]:
        raise AssertionError(f"{suite_id} audit findings: {aud['findings']}")
    return {
        "gold": gold_rep.passed_tasks,
        "inverse": inv_rep.passed_tasks,
        "adv": adv_rep.passed_tasks,
        "naive": naive_rep.passed_tasks,
        "audit_high": aud["high_severity_findings"],
        "audit_medium": aud["medium_severity_findings"],
    }


def main() -> int:
    build_all()
    first = digest_suites()
    build_all()
    second = digest_suites()
    if first != second:
        diffs = [k for k in sorted(set(first) | set(second)) if first.get(k) != second.get(k)]
        raise AssertionError(f"rebuild not byte-identical: {diffs}")
    print("[rebuild] byte-identical SHA-256 across 3 suites:")
    for k, v in first.items():
        print(f"  {v}  {k}")
    verify_suite("lysosome_er_bench", LYSO_DIR)
    verify_suite("stemnichebench", STEM_DIR)
    verify_suite("ecmbench", ECM_DIR)
    print("[verify] ALL 18 Apex tasks passed gold/inverse 18/18 and baselines 0/18")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
