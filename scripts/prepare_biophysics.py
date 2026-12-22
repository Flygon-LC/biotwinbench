#!/usr/bin/env python3
"""Build biotwinbench/challenge/data/biophysics.json.gz from pinned primary datasets.

Primary open-licensed experimental sources (zero ClinVar, zero GPL, zero personal data):
1. ProteinGym v1.3 (Zenodo 15293562, MIT License) — DMS_ProteinGym_substitutions.zip,
   ProteinGym_AF2_structures.zip and two later reference CSVs pinned below.
2. Kircher et al., Nature Communications (2019), doi:10.1038/s41467-019-11526-w (CC BY 4.0) —
   OSF 75b2m GRCh38 saturation mutagenesis MPRA tables for TERT-GBM, TERT-HEK, HBG1, IRF6.

Usage:
  python3 scripts/prepare_biophysics.py          # build or rebuild compressed extract
  python3 scripts/prepare_biophysics.py --check  # verify exact SHA-256 reproducibility
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "v06"
OUT = ROOT / "biotwinbench" / "challenge" / "data" / "biophysics.json.gz"

SOURCES = {
    "DMS_ProteinGym_substitutions.zip": {
        "sha256": "3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921",
        "url": "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip",
        "license": "MIT (Zenodo 15293562 / ProteinGym v1.3)",
    },
    "ProteinGym_AF2_structures.zip": {
        "sha256": "ed8611bf12cfb840ea1c2561be36254901008610a49b1be475e917b6c5d6d56a",
        "url": "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip",
        "license": "MIT (Zenodo 15293562 / ProteinGym v1.3)",
    },
    "DMS_substitutions.csv": {
        "sha256": "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308",
        "url": "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/ce80571c26f32b2e4179a2a6b2b4d97548bb1f6f/reference_files/DMS_substitutions.csv",
        "license": "MIT (ProteinGym CSV snapshot ce80571c26f32b2e4179a2a6b2b4d97548bb1f6f)",
    },
    "DMS_substitutions_AUC_DMS_level.csv": {
        "sha256": "83683a894f4ef693ecd367144557c530f6a33f12f9ec6c176a4c19aaaaff3068",
        "url": "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/ce80571c26f32b2e4179a2a6b2b4d97548bb1f6f/benchmarks/DMS_zero_shot/substitutions/AUC/DMS_substitutions_AUC_DMS_level.csv",
        "license": "MIT (ProteinGym CSV snapshot ce80571c26f32b2e4179a2a6b2b4d97548bb1f6f)",
    },
    "mpra/GRCh38_TERT-GBM.tsv": {
        "sha256": "92bcdfab5aab64851dd120350d11511aab02d40e9e980dce94d9e90458aee1df",
        "url": "https://osf.io/download/w3a75/",
        "license": "CC BY 4.0 (Kircher et al., Nat. Commun. 2019, OSF 75b2m)",
    },
    "mpra/GRCh38_TERT-HEK.tsv": {
        "sha256": "5b7e19ccc5a8f98b0ee42e9ab28658dbc0f0a04dcb7974609b15afc2828a9543",
        "url": "https://osf.io/download/afjzs/",
        "license": "CC BY 4.0 (Kircher et al., Nat. Commun. 2019, OSF 75b2m)",
    },
    "mpra/GRCh38_HBG1.tsv": {
        "sha256": "8ee97d880f3d50fe1f1320dd01c026b70808f20dd8c027f4040091e2f12ad64d",
        "url": "https://osf.io/download/c4h9q/",
        "license": "CC BY 4.0 (Kircher et al., Nat. Commun. 2019, OSF 75b2m)",
    },
    "mpra/GRCh38_IRF6.tsv": {
        "sha256": "d20891ff50c8e35318396922eb6db2918ddc0d04cc275d24aa96b1502242fbc2",
        "url": "https://osf.io/download/5bfc21e69e56860016984d16/",
        "license": "CC BY 4.0 (Kircher et al., Nat. Commun. 2019, OSF 75b2m)",
    },
}

# Zero protein overlap with BioTwinBench v0.4 (which used MSH2, PTEN, MTHFR, TP53, GCK/HXK4, CYP2C9, RHO).
SINGLE_ASSAYS = {
    "NUD15": ("NUD15_HUMAN_Suiter_2020", 0.25, 0.75, None),
    "BRCA1": ("BRCA1_HUMAN_Findlay_2018", 0.25, 0.75, {24, 27, 39, 41, 44, 47, 61, 64}),  # exclude textbook RING Zn-ligands
    "UBC9": ("UBC9_HUMAN_Weile_2017", 0.25, 0.75, None),
    "SUMO1": ("SUMO1_HUMAN_Weile_2017", 0.25, 0.75, None),
    "TPMT": ("TPMT_HUMAN_Matreyek_2018", 0.25, 0.75, None),
    "ILF3": ("ILF3_HUMAN_Tsuboyama_2023_2L33", 0.25, 0.75, None),
    "PRKN": ("PRKN_HUMAN_Clausen_2023", 0.25, 0.75, None),
    "PPM1D": ("PPM1D_HUMAN_Miller_2022", 0.25, 0.75, None),
    "CASP3": ("CASP3_HUMAN_Roychowdhury_2020", 0.25, 0.75, None),
    "CASP7": ("CASP7_HUMAN_Roychowdhury_2020", 0.25, 0.75, None),
    "PPARG": ("PPARG_HUMAN_Majithia_2016", 0.25, 0.75, None),
    "MET": ("MET_HUMAN_Estevam_2023", 0.25, 0.75, None),
}

EPISTASIS_ASSAYS = {
    "YAP1_EPI": ("YAP1_HUMAN_Araya_2012", 0.15, 0.85, 900),
    "CBX4_EPI": ("CBX4_HUMAN_Tsuboyama_2023_2K28", 0.20, 0.80, 400),
    "TNKS2_EPI": ("TNKS2_HUMAN_Tsuboyama_2023_5JRT", 0.25, 0.75, 300),
}

# Exclude TERT promoter textbook melanoma hotspots C228T (chr5:1295113) & C250T (chr5:1295135) +/- 2 bp
TERT_EXCLUDED_POS = set(range(1295111, 1295116)) | set(range(1295133, 1295138))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_sources(cache: Path) -> dict[str, dict[str, str | int]]:
    provenance = {}
    for rel, meta in SOURCES.items():
        path = cache / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "BioTwinBench/0.6"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                path.write_bytes(resp.read())
        digest = sha256_file(path)
        if digest != meta["sha256"]:
            raise ValueError(f"Source checksum mismatch for {rel}: {digest}")
        provenance[rel] = {
            "url": meta["url"],
            "license": meta["license"],
            "bytes": path.stat().st_size,
            "sha256": digest,
        }
    return provenance


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        if abs(d) < 1e-12:
            raise ValueError("Singular normal matrix")
        for j in range(col, n + 1):
            m[col][j] /= d
        for r in range(n):
            if r != col:
                f = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= f * m[col][j]
    return [m[i][n] for i in range(n)]


def _poly3_residual(us: list[float], vs: list[float], ys: list[float]) -> list[float]:
    """Fit degree-3 polynomial in (u=min(sa,sb), v=max(sa,sb)) via ridge-stabilized normal eqs."""
    feats = [
        [1.0, u, v, u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3]
        for u, v in zip(us, vs)
    ]
    p = 10
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(feats, ys):
        for i in range(p):
            xty[i] += row[i] * y
            ri = row[i]
            for j in range(i, p):
                xtx[i][j] += ri * row[j]
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        if i > 0:
            xtx[i][i] += 1e-6
    beta = _solve_linear(xtx, xty)
    return [y - sum(b * f for b, f in zip(beta, row)) for y, row in zip(ys, feats)]


def _load_dms(zf: zipfile.ZipFile, did: str) -> list[dict[str, str]]:
    target = f"{did}.csv"
    full = next(n for n in zf.namelist() if n.endswith("/" + target) or n == target)
    with zf.open(full) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))


def _load_ca(zf: zipfile.ZipFile, pdb_file: str) -> dict[int, list[float]]:
    full = next(n for n in zf.namelist() if n.endswith("/" + pdb_file) or n == pdb_file)
    ca: dict[int, list[float]] = {}
    with zf.open(full) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                pos = int(line[22:26])
                ca[pos] = [
                    round(float(line[30:38]), 3),
                    round(float(line[38:46]), 3),
                    round(float(line[46:54]), 3),
                ]
    return ca


def _best_zs_auc(auc_rows: dict[str, dict[str, str]], did: str) -> dict[str, float | str]:
    row = auc_rows.get(did, {})
    skip = {
        "DMS ID", "UniProt ID", "Selection Type", "Taxon", "MSA_Neff_L_category",
        "Number of Mutants", "Number of Singles", "Number of Multiples",
        "DMS_total_number_mutants", "",
    }
    best_val, best_name = 0.0, ""
    for k, v in row.items():
        if k in skip:
            continue
        try:
            fv = float(v)
            if 0.0 <= fv <= 1.0 and fv > best_val:
                best_val, best_name = fv, k
        except ValueError:
            pass
    gemme = None
    try:
        gemme = round(float(row["GEMME"]), 4)
    except (KeyError, ValueError):
        pass
    return {"best_zs_auroc": round(best_val, 4), "best_zs_model": best_name, "gemme_auroc": gemme}


def _crop_protein(seq: str, ca: dict[int, list[float]], used_positions: set[int], pad: int = 22) -> list[dict]:
    """Keep compact contiguous fragment(s) covering all mutated positions + structural context."""
    spans: list[tuple[int, int]] = []
    for p in sorted(used_positions):
        lo, hi = max(1, p - pad), min(len(seq), p + pad)
        if spans and lo <= spans[-1][1] + 15:
            spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
        else:
            spans.append((lo, hi))
    # For small/medium proteins (<=250 aa), retain the full structure!
    if len(seq) <= 250:
        spans = [(1, len(seq))]
    frags = []
    for idx, (lo, hi) in enumerate(spans):
        coords = [[p - lo + 1, *ca[p]] for p in range(lo, hi + 1) if p in ca]
        frags.append({
            "orig_start": lo,
            "orig_end": hi,
            "seq": seq[lo - 1 : hi],
            "ca": coords,
        })
    return frags


def _build_single(key: str, did: str, lo_q: float, hi_q: float, exclude_pos: set[int] | None,
                  z_sub: zipfile.ZipFile, z_pdb: zipfile.ZipFile, ref: dict, auc_rows: dict) -> dict:
    meta = ref[did]
    seq = meta["target_seq"]
    ca = _load_ca(z_pdb, meta["pdb_file"])
    rows = [r for r in _load_dms(z_sub, did) if ":" not in r["mutant"]]
    excl = exclude_pos or set()
    valid = []
    for r in rows:
        m = r["mutant"]
        a, p, b = m[0], int(m[1:-1]), m[-1]
        if a != b and p not in excl and p in ca and 1 <= p <= len(seq) and seq[p - 1] == a:
            valid.append((p, a, b, float(r["DMS_score"])))
    scores = sorted(v[3] for v in valid)
    lo = scores[int(len(scores) * lo_q)]
    hi = scores[int(len(scores) * hi_q)]
    # Relative assay tails only. The lower tail is 1 and the upper tail is 0.
    selected = []
    for p, a, b, s in valid:
        if s <= lo:
            selected.append((p, a, b, 1, round(s, 4)))
        elif s >= hi:
            selected.append((p, a, b, 0, round(s, 4)))
    # Restrict to positions belonging to fragments that hold both classes well
    used_pos = {v[0] for v in selected}
    frags = _crop_protein(seq, ca, used_pos)
    # Map each variant to fragment index & local 1-based position inside that fragment
    pos_to_frag = {}
    for fi, fr in enumerate(frags):
        for p in range(fr["orig_start"], fr["orig_end"] + 1):
            pos_to_frag[p] = (fi, p - fr["orig_start"] + 1)
    # Compute 10A CA burial within the full structure for exact matching fidelity!
    all_p = sorted(ca)
    bur10 = {}
    for p in used_pos:
        x0, y0, z0 = ca[p]
        cnt = 0
        for q in all_p:
            if q == p:
                continue
            x1, y1, z1 = ca[q]
            dx, dy, dz = x0 - x1, y0 - y1, z0 - z1
            if dx * dx + dy * dy + dz * dz <= 100.0:
                cnt += 1
        bur10[p] = cnt
    # Compact variant tuples: [frag_idx, local_pos, ref, alt, label, burial10]
    variants = []
    for p, a, b, y, _ in sorted(selected):
        fi, lpos = pos_to_frag[p]
        variants.append([fi, lpos, a, b, y, bur10[p]])
    # Strip original genomic/UniProt coordinates from stored fragments
    clean_frags = [{"seq": fr["seq"], "ca": fr["ca"]} for fr in frags]
    return {
        "dms_id": did,
        "selection_type": meta.get("coarse_selection_type", ""),
        "citation": f"{meta.get('first_author', '')} ({meta.get('year', '')}), {meta.get('jo', '')}",
        "zs_ceiling": _best_zs_auc(auc_rows, did),
        "tail_cutoffs": [round(lo, 4), round(hi, 4)],
        "frags": clean_frags,
        "variants": variants,
    }


def _build_epistasis(key: str, did: str, lo_q: float, hi_q: float, max_per_tail: int,
                     z_sub: zipfile.ZipFile, z_pdb: zipfile.ZipFile, ref: dict, auc_rows: dict) -> dict:
    meta = ref[did]
    seq = meta["target_seq"]
    ca = _load_ca(z_pdb, meta["pdb_file"])
    rows = _load_dms(z_sub, did)
    singles = {}
    for r in rows:
        if ":" not in r["mutant"]:
            m = r["mutant"]
            a, p, b = m[0], int(m[1:-1]), m[-1]
            if a != b and p in ca and 1 <= p <= len(seq) and seq[p - 1] == a:
                singles[m] = float(r["DMS_score"])
    doubles = []
    for r in rows:
        parts = r["mutant"].split(":")
        if len(parts) == 2 and parts[0] in singles and parts[1] in singles:
            m1, m2 = parts
            p1, p2 = int(m1[1:-1]), int(m2[1:-1])
            if p1 > p2:
                m1, m2, p1, p2 = m2, m1, p2, p1
            sa, sb, sab = singles[m1], singles[m2], float(r["DMS_score"])
            x1, y1, z1 = ca[p1]
            x2, y2, z2 = ca[p2]
            d3d = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
            doubles.append((p1, m1[0], m1[-1], sa, p2, m2[0], m2[-1], sb, sab, d3d))
    us = [min(d[3], d[7]) for d in doubles]
    vs = [max(d[3], d[7]) for d in doubles]
    ys = [d[8] for d in doubles]
    resids = _poly3_residual(us, vs, ys)
    sres = sorted(resids)
    lo = sres[int(len(sres) * lo_q)]
    hi = sres[int(len(sres) * hi_q)]
    neg_tail = sorted([(resids[i], doubles[i]) for i in range(len(doubles)) if resids[i] <= lo], key=lambda x: x[0])[:max_per_tail]
    pos_tail = sorted([(resids[i], doubles[i]) for i in range(len(doubles)) if resids[i] >= hi], key=lambda x: -x[0])[:max_per_tail]
    # Label 1 = strong negative (synergistic collapse) specific epistasis; Label 0 = strong positive (buffering) specific epistasis
    used_pos = {d[0] for _, d in neg_tail + pos_tail} | {d[4] for _, d in neg_tail + pos_tail}
    lo_p, hi_p = max(1, min(used_pos) - 20), min(len(seq), max(used_pos) + 20)
    if len(seq) <= 120:
        lo_p, hi_p = 1, len(seq)
    # Compact tuple: [local_p1, r1, a1, s1, local_p2, r2, a2, s2, d3d, label]
    variants = []
    for _, d in neg_tail:
        variants.append([d[0] - lo_p + 1, d[1], d[2], round(d[3], 4), d[4] - lo_p + 1, d[5], d[6], round(d[7], 4), round(d[9], 3), 1])
    for _, d in pos_tail:
        variants.append([d[0] - lo_p + 1, d[1], d[2], round(d[3], 4), d[4] - lo_p + 1, d[5], d[6], round(d[7], 4), round(d[9], 3), 0])
    variants.sort()
    coords = [[p - lo_p + 1, *ca[p]] for p in range(lo_p, hi_p + 1) if p in ca]
    return {
        "dms_id": did,
        "selection_type": "Double-mutant specific epistasis (cubic global trend removed)",
        "citation": f"{meta.get('first_author', '')} ({meta.get('year', '')}), {meta.get('jo', '')}",
        "zs_ceiling": _best_zs_auc(auc_rows, did),
        "resid_cutoffs": [round(lo, 4), round(hi, 4)],
        "frags": [{"seq": seq[lo_p - 1 : hi_p], "ca": coords}],
        "variants": variants,
    }


def _load_mpra_file(path: Path) -> dict[tuple[int, str, str], dict[str, str]]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#") or l.startswith("#Chromosome")]
    lines[0] = lines[0].lstrip("#")
    out = {}
    for r in csv.DictReader(lines, delimiter="\t"):
        if {r["Ref"], r["Alt"]} <= set("ACGT") and r["Ref"] != r["Alt"]:
            out[(int(r["Position"]), r["Ref"], r["Alt"])] = r
    return out


def _build_mpra(cache: Path) -> dict:
    # 1. TERT promoter (GBM + HEK293T concordant loss-of-activity vs concordant neutral, excl. C228T/C250T +/- 2 bp)
    gbm = _load_mpra_file(cache / "mpra/GRCh38_TERT-GBM.tsv")
    hek = _load_mpra_file(cache / "mpra/GRCh38_TERT-HEK.tsv")
    pos_ref = {p: r for p, r, _ in gbm}
    mn, mx = min(pos_ref), max(pos_ref)
    tert_seq = "".join(pos_ref[p] for p in range(mn, mx + 1))
    tert_vars = []
    for k in sorted(set(gbm) & set(hek)):
        p, ref_b, alt_b = k
        if p in TERT_EXCLUDED_POS:
            continue
        rg, rh = gbm[k], hek[k]
        if int(rg["Tags"]) < 15 or int(rh["Tags"]) < 15:
            continue
        vg, pg = float(rg["Value"]), float(rg["P-Value"])
        vh, ph = float(rh["Value"]), float(rh["P-Value"])
        if pg < 1e-3 and ph < 1e-3 and vg <= -0.35 and vh <= -0.35:
            tert_vars.append([p - mn + 1, ref_b, alt_b, 1])
        elif pg > 0.20 and ph > 0.20 and abs(vg) <= 0.10 and abs(vh) <= 0.10:
            tert_vars.append([p - mn + 1, ref_b, alt_b, 0])

    # 2. HBG1 (fetal gamma-globin) & IRF6 (craniofacial enhancer) loss-of-activity vs neutral
    def single_mpra(rel: str) -> dict:
        d = _load_mpra_file(cache / rel)
        pr = {p: r for p, r, _ in d}
        lo, hi = min(pr), max(pr)
        seq = "".join(pr[p] for p in range(lo, hi + 1))
        vs = []
        for (p, ref_b, alt_b), row in sorted(d.items()):
            if int(row["Tags"]) < 15:
                continue
            v, pv = float(row["Value"]), float(row["P-Value"])
            if pv < 1e-4 and v <= -0.40:
                vs.append([p - lo + 1, ref_b, alt_b, 1])
            elif pv > 0.25 and abs(v) <= 0.08:
                vs.append([p - lo + 1, ref_b, alt_b, 0])
        return {"seq": seq, "variants": vs}

    return {
        "TERT_MPRA": {
            "citation": "Kircher et al., Nat. Commun. 10:3583 (2019), doi:10.1038/s41467-019-11526-w (OSF 75b2m, CC BY 4.0)",
            "seq": tert_seq,
            "variants": tert_vars,
        },
        "HBG1_MPRA": {
            "citation": "Kircher et al., Nat. Commun. 10:3583 (2019), doi:10.1038/s41467-019-11526-w (OSF 75b2m, CC BY 4.0)",
            **single_mpra("mpra/GRCh38_HBG1.tsv"),
        },
        "IRF6_MPRA": {
            "citation": "Kircher et al., Nat. Commun. 10:3583 (2019), doi:10.1038/s41467-019-11526-w (OSF 75b2m, CC BY 4.0)",
            **single_mpra("mpra/GRCh38_IRF6.tsv"),
        },
    }


def build_payload(cache: Path) -> bytes:
    provenance = ensure_sources(cache)
    z_sub = zipfile.ZipFile(cache / "DMS_ProteinGym_substitutions.zip")
    z_pdb = zipfile.ZipFile(cache / "ProteinGym_AF2_structures.zip")
    ref = {r["DMS_id"]: r for r in csv.DictReader((cache / "DMS_substitutions.csv").open(encoding="utf-8"))}
    auc_rows = {r["DMS ID"]: r for r in csv.DictReader((cache / "DMS_substitutions_AUC_DMS_level.csv").open(encoding="utf-8"))}

    singles = {
        k: _build_single(k, did, lo_q, hi_q, excl, z_sub, z_pdb, ref, auc_rows)
        for k, (did, lo_q, hi_q, excl) in SINGLE_ASSAYS.items()
    }
    epistasis = {
        k: _build_epistasis(k, did, lo_q, hi_q, cap, z_sub, z_pdb, ref, auc_rows)
        for k, (did, lo_q, hi_q, cap) in EPISTASIS_ASSAYS.items()
    }
    mpra = _build_mpra(cache)
    payload = {
        "version": "biophysics-2",
        "sources": provenance,
        "singles": singles,
        "epistasis": epistasis,
        "mpra": mpra,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        gz.write(raw)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--check", action="store_true", help="Verify existing extract matches bit-for-bit")
    args = parser.parse_args()
    data = build_payload(args.cache)
    digest = hashlib.sha256(data).hexdigest()
    if args.check:
        if not OUT.exists():
            raise SystemExit(f"Missing extract: {OUT}")
        cur = OUT.read_bytes()
        if cur != data:
            raise SystemExit(f"Mismatch: built {digest}, existing {hashlib.sha256(cur).hexdigest()}")
        print(f"OK {OUT} ({len(data)} bytes, sha256={digest})")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(f"Wrote {OUT} ({len(data)} bytes, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
