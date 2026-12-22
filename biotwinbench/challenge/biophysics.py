"""Blinded real-data biophysical variant, epistasis, and regulatory MPRA challenges.

All experimental ground truth comes from MIT-licensed ProteinGym v1.3 (Zenodo 15293562)
and CC BY 4.0 Kircher et al. (Nat. Commun. 2019, OSF 75b2m) packaged in
data/biophysics.json.gz. Every draw samples fresh matched pairs with new SO(3) 3D
rotations, coordinate shifts, strand orientations (for DNA), and SHA-256 salted IDs,
while blocking sequence, structural-burial, global-epistasis, and ordering shortcuts.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random

from ..auditor import AA_VOL, KD_HYDRO, _heuristic_aa_score
from ..grader import binary_auroc
from . import Case

DATA_PATH = Path(__file__).resolve().parent / "data" / "biophysics.json.gz"
AA = "ARNDCQEGHILKMFPSTWYV"


def _triangular(table: str) -> dict[tuple[str, str], int]:
    mat = {}
    for i, row in enumerate(table.strip().splitlines()):
        vals = [int(x) for x in row.split()]
        for j, v in enumerate(vals):
            mat[AA[i], AA[j]] = mat[AA[j], AA[i]] = v
    return mat


# Grantham (1974), Table 2
GRANTHAM = _triangular("""
0
112 0
111 86 0
126 96 23 0
195 180 139 154 0
91 43 46 61 154 0
107 54 42 45 170 29 0
60 125 80 94 159 87 98 0
86 29 68 81 174 24 40 98 0
94 97 149 168 198 109 134 135 94 0
96 102 153 172 198 113 138 138 99 5 0
106 26 94 101 202 53 56 127 32 102 107 0
84 91 142 160 196 101 126 127 87 10 15 95 0
113 97 158 177 205 116 140 153 100 21 22 102 28 0
27 103 91 108 169 76 93 42 77 95 98 103 87 114 0
99 110 46 65 112 68 80 56 89 142 145 121 135 155 74 0
58 71 65 85 149 42 65 59 47 89 92 78 81 103 38 58 0
148 101 174 181 215 130 152 184 115 61 61 110 67 40 147 177 128 0
112 77 143 160 194 99 122 147 83 33 36 85 36 22 110 144 92 37 0
64 96 133 152 192 96 121 109 84 29 32 97 21 50 68 124 69 88 55 0
""")

# Henikoff & Henikoff (1992), BLOSUM62
BLOSUM62 = _triangular("""
4
-1 5
-2 0 6
-2 -2 1 6
0 -3 -3 -3 9
-1 1 0 0 -3 5
-1 0 0 2 -4 2 5
0 -2 0 -1 -3 -2 -2 6
-2 0 1 -1 -3 0 0 -2 8
-1 -3 -3 -3 -1 -3 -3 -4 -3 4
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4
""")

COMPLEMENT = str.maketrans("ACGT", "TGCA")


@lru_cache(maxsize=1)
def _load_data() -> dict:
    with gzip.open(DATA_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def _rand_rotation(rng: Random) -> tuple[list[list[float]], list[float]]:
    """Uniform Haar proper SO(3) rotation (det=+1) via unit quaternion + translation."""
    while True:
        w, x, y, z = (rng.gauss(0.0, 1.0) for _ in range(4))
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm > 1e-6:
            w, x, y, z = w / norm, x / norm, y / norm, z / norm
            break
    rot = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    shift = [round(rng.uniform(-90.0, 90.0), 3) for _ in range(3)]
    return rot, shift


def _apply_rigid(ca: list[list[float]], pos_offset: int, rot: list[list[float]], trans: list[float]) -> list[list]:
    out = []
    for p, x, y, z in ca:
        nx = round(rot[0][0] * x + rot[0][1] * y + rot[0][2] * z + trans[0], 3)
        ny = round(rot[1][0] * x + rot[1][1] * y + rot[1][2] * z + trans[1], 3)
        nz = round(rot[2][0] * x + rot[2][1] * y + rot[2][2] * z + trans[2], 3)
        out.append([int(p) + pos_offset, nx, ny, nz])
    return out


def _midranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + j - 1) / 2.0
        for k in range(i, j):
            ranks[order[k]] = (avg + 0.5) / n
        i = j
    return ranks


def _salted_key(salt: str, item: tuple) -> str:
    return hashlib.sha256(f"{salt}:{item}".encode()).hexdigest()


def _max_signed_auc(ys: list[int], xs: list[float]) -> tuple[float, list[float]]:
    r = _midranks(xs)
    auc = binary_auroc(ys, r)
    if auc < 0.5:
        return 1.0 - auc, [1.0 - v for v in r]
    return auc, r


def _within_strata(rows, group, values, *, center=False):
    """Compute a feature using only the released group and substitution."""
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row[group], row["ref"], row["alt"]].append(i)
    result = [0.0] * len(rows)
    for indices in strata.values():
        xs = [values[i] for i in indices]
        if center:
            mean = statistics.fmean(xs)
            scores = [x - mean for x in xs]
        else:
            scores = _midranks(xs)
        for i, score in zip(indices, scores):
            result[i] = score
    return result


def _sampling_probes(rows, group):
    """Check whether the spacing of selected records alone gives away the class."""
    distances = [[abs(v["local_pos"] - w["local_pos"]) for w in rows
                  if w[group] == v[group] and w["local_pos"] != v["local_pos"]]
                 for v in rows]
    features = {f"count_{r}": [sum(x <= r for x in ds) for ds in distances]
                for r in (30, 40)}
    features["inverse_square"] = [sum(1 / x**2 for x in ds) for ds in distances]
    probes = {}
    for name, values in features.items():
        probes[f"spacing_{name}"] = values
        probes[f"spacing_rank_{name}"] = _within_strata(rows, group, values)
        probes[f"spacing_center_{name}"] = _within_strata(rows, group, values, center=True)
    return probes


def _spacing_controls(rows, group, ys, ids):
    scores = {}
    for name, values in _sampling_probes(rows, group).items():
        auc, ranks = _max_signed_auc(ys, values)
        if auc >= 0.80:
            return None
        scores[name] = dict(zip(ids, ranks))
    return scores


def _regulatory_probes(rows):
    density = [sum(v["element"] == w["element"] and abs(v["local_pos"] - w["local_pos"]) <= 5
                   for w in rows) for v in rows]
    density_rank = _midranks(_within_strata(rows, "element", density))
    probes = {"matched_density5": density_rank}
    windows = [v["wt_window_21bp"].replace("-", "") for v in rows]
    # Test both strand orientations of the reviewer's composition shortcut.
    for base in "CG":
        fractions = [w.count(base) / len(w) for w in windows]
        composition = _midranks(_within_strata(rows, "element", fractions))
        probes[f"matched_{base}_density5"] = [a + b for a, b in zip(density_rank, composition)]
    return probes


def _solve_ridge(x_rows: list[list[float]], y_vals: list[float], lam: float = 1e-3) -> list[float]:
    p = len(x_rows[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(x_rows, y_vals):
        for i in range(p):
            xty[i] += row[i] * y
            ri = row[i]
            for j in range(i, p):
                xtx[i][j] += ri * row[j]
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        if i > 0:
            xtx[i][i] += lam
    m = [r[:] + [rhs] for r, rhs in zip(xtx, xty)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col] or 1e-12
        for j in range(col, p + 1):
            m[col][j] /= d
        for r in range(p):
            if r != col:
                f = m[r][col]
                for j in range(col, p + 1):
                    m[r][j] -= f * m[col][j]
    return [m[i][p] for i in range(p)]


def _window(seq: str, local_pos: int, radius: int = 20) -> str:
    idx = local_pos - 1
    left = max(0, idx - radius)
    right = min(len(seq), idx + radius + 1)
    pad_l = "-" * max(0, radius - idx)
    pad_r = "-" * max(0, (idx + radius + 1) - len(seq))
    return pad_l + seq[left:right] + pad_r


def _build_single_case(
    rng: Random,
    case_id: str,
    layer: str,
    specs: list[tuple[str, int, str, int]],
    data: dict,
    *,
    burial_tol: int = 4,
    max_probe_auc: float = 0.70,
) -> Case:
    """specs: list of (assay_key, frag_idx, anon_name, pair_count)."""
    salt = f"{case_id}:{rng.getrandbits(64):016x}"
    sources = []
    # Build anonymized domain metadata & matched pair pools
    dom_meta = {}
    pair_pools: dict[str, list[tuple[dict, dict]]] = {}
    for assay_key, frag_idx, anon, pair_count in specs:
        entry = data["singles"][assay_key]
        cite = f"ProteinGym v1.3 ({entry['dms_id']}, {entry['citation']})"
        if cite not in sources:
            sources.append(cite)
        frag = entry["frags"][frag_idx]
        seq = frag["seq"]
        offset = rng.randint(120, 680)
        rot, trans = _rand_rotation(rng)
        rot_ca = _apply_rigid(frag["ca"], offset, rot, trans)
        ca_by_pos = {p - offset: (x, y, z) for p, x, y, z in rot_ca}
        # Compute local burial radii inside fragment for shortcut auditing
        all_p = sorted(ca_by_pos)
        bur_local = {}
        for p in all_p:
            x0, y0, z0 = ca_by_pos[p]
            b6 = b8 = b12 = b15 = 0
            for q in all_p:
                if q == p:
                    continue
                x1, y1, z1 = ca_by_pos[q]
                d2 = (x0 - x1) ** 2 + (y0 - y1) ** 2 + (z0 - z1) ** 2
                if d2 <= 36.0:
                    b6 += 1
                if d2 <= 64.0:
                    b8 += 1
                if d2 <= 144.0:
                    b12 += 1
                if d2 <= 225.0:
                    b15 += 1
            bur_local[p] = (b6, b8, b12, b15)
        dom_meta[anon] = {
            "sequence": seq,
            "pos_offset": offset,
            "length": len(seq),
            "ca_3d": rot_ca,
            "pair_count": pair_count,
        }
        # Group by (ref, alt, label)
        strata = defaultdict(list)
        for fi, lpos, ref_aa, alt_aa, y, bur10 in entry["variants"]:
            if fi != frag_idx:
                continue
            b6, b8, b12, b15 = bur_local.get(lpos, (0, 0, 0, 0))
            rec = {
                "domain": anon,
                "local_pos": lpos,
                "shifted_pos": lpos + offset,
                "length": len(seq),
                "ref": ref_aa,
                "alt": alt_aa,
                "wt_window_41aa": _window(seq, lpos, 20),
                "y": y,
                "bur10": bur10,
                "bur6": b6,
                "bur8": b8,
                "bur12": b12,
                "bur15": b15,
            }
            strata[(ref_aa, alt_aa, y)].append(rec)
        pairs = []
        for (ref_aa, alt_aa, y), positives in strata.items():
            if y != 1:
                continue
            negs = strata.get((ref_aa, alt_aa, 0), [])
            for a in positives:
                for b in negs:
                    if a["local_pos"] != b["local_pos"] and abs(a["bur10"] - b["bur10"]) <= burial_tol:
                        pairs.append((a, b))
        pair_pools[anon] = pairs

    for _attempt in range(4000):
        chosen = []
        ok_size = True
        for _, _, anon, pair_count in specs:
            pool = pair_pools[anon][:]
            rng.shuffle(pool)
            used_pos = set()
            picked = 0
            for a, b in pool:
                if a["local_pos"] in used_pos or b["local_pos"] in used_pos:
                    continue
                used_pos.add(a["local_pos"])
                used_pos.add(b["local_pos"])
                chosen.extend([a, b])
                picked += 1
                if picked == pair_count:
                    break
            if picked < pair_count:
                ok_size = False
                break
        if not ok_size:
            continue

        # Sort canonically by salted label-independent hash, then assign sequential opaque IDs
        chosen.sort(key=lambda r: _salted_key(salt, (r["domain"], r["shifted_pos"], r["ref"], r["alt"])))
        n = len(chosen)
        ids = [f"V{i + 1:03d}" for i in range(n)]
        ys = [r["y"] for r in chosen]

        # Compute comprehensive shortcut feature vectors
        probes_raw: dict[str, list[float]] = {
            "order": [float(i) for i in range(n)],
            "position": [float(r["shifted_pos"]) for r in chosen],
            "relative_pos": [r["local_pos"] / r["length"] for r in chosen],
            "blosum62": [float(BLOSUM62[r["ref"], r["alt"]]) for r in chosen],
            "grantham": [float(GRANTHAM[r["ref"], r["alt"]]) for r in chosen],
            "aa_physicochem": [_heuristic_aa_score(r["ref"], r["alt"]) for r in chosen],
            "burial10": [float(r["bur10"]) for r in chosen],
            "burial6": [float(r["bur6"]) for r in chosen],
            "burial8": [float(r["bur8"]) for r in chosen],
            "burial12": [float(r["bur12"]) for r in chosen],
            "burial15": [float(r["bur15"]) for r in chosen],
            "window_kd": [math.fsum(KD_HYDRO.get(c, 0.0) for c in r["wt_window_41aa"].replace("-", "")) / max(1, len(r["wt_window_41aa"].replace("-", ""))) for r in chosen],
            "alt_kd": [KD_HYDRO[r["alt"]] for r in chosen],
            "delta_kd": [KD_HYDRO[r["alt"]] - KD_HYDRO[r["ref"]] for r in chosen],
            "delta_vol": [float(AA_VOL[r["alt"]] - AA_VOL[r["ref"]]) for r in chosen],
            "entropy": [],
            "cluster_10": [],
            "cluster_20": [],
            "id_mod_half": [1.0 if (i % 16) < 8 else 0.0 for i in range(n)],
        }
        for i, r in enumerate(chosen):
            w = r["wt_window_41aa"].replace("-", "")
            L = max(1, len(w))
            ent = -math.fsum((c / L) * math.log2(c / L) for c in Counter(w).values())
            probes_raw["entropy"].append(ent)
            probes_raw["cluster_10"].append(float(sum(
                1 for j, r2 in enumerate(chosen)
                if r2["domain"] == r["domain"] and abs(r2["local_pos"] - r["local_pos"]) <= 10
            )))
            probes_raw["cluster_20"].append(float(sum(
                1 for j, r2 in enumerate(chosen)
                if r2["domain"] == r["domain"] and abs(r2["local_pos"] - r["local_pos"]) <= 20
            )))

        # 2-feature KD hydropathy combinations (4 signs)
        wk = probes_raw["window_kd"]
        ak = probes_raw["alt_kd"]
        m1, s1 = statistics.fmean(wk), statistics.pstdev(wk) or 1.0
        m2, s2 = statistics.fmean(ak), statistics.pstdev(ak) or 1.0
        for tag, g1, g2 in (("nn", -1, -1), ("pp", 1, 1), ("np", -1, 1), ("pn", 1, -1)):
            probes_raw[f"hydro2f_{tag}"] = [
                g1 * (wk[i] - m1) / s1 + g2 * (ak[i] - m2) / s2 for i in range(n)
            ]

        probes_raw["local_pos"] = [r["local_pos"] for r in chosen]
        for feat in ("burial10", "burial8", "window_kd", "local_pos"):
            probes_raw[f"matched_{feat}"] = _within_strata(chosen, "domain", probes_raw[feat])
        probes_raw["centered_burial15"] = _within_strata(
            chosen, "domain", probes_raw["burial15"], center=True
        )

        # Screen ALL probes in BOTH signs
        worst = 0.0
        scored_probes: dict[str, list[float]] = {}
        for pname, xs in probes_raw.items():
            auc, best_vec = _max_signed_auc(ys, xs)
            scored_probes[pname] = best_vec
            worst = max(worst, auc)
        if worst >= max_probe_auc:
            continue

        spacing = _spacing_controls(chosen, "domain", ys, ids)
        if spacing is None:
            continue
        best_h2f = max(("hydro2f_nn", "hydro2f_pp", "hydro2f_np", "hydro2f_pn"),
                       key=lambda k: binary_auroc(ys, scored_probes[k]))
        controls_map = {
            **spacing,
            "order": dict(zip(ids, scored_probes["order"])),
            "position": dict(zip(ids, scored_probes["position"])),
            "blosum62": dict(zip(ids, scored_probes["blosum62"])),
            "grantham": dict(zip(ids, scored_probes["grantham"])),
            "aa_physicochem": dict(zip(ids, scored_probes["aa_physicochem"])),
            "hydro_2f": dict(zip(ids, scored_probes[best_h2f])),
            "burial10": dict(zip(ids, scored_probes["burial10"])),
            "cluster_10": dict(zip(ids, scored_probes["cluster_10"])),
            "centered_burial15": dict(zip(ids, scored_probes["centered_burial15"])),
            "matched_burial": dict(zip(ids, scored_probes["matched_burial10"])),
            "id_mod_half": dict(zip(ids, scored_probes["id_mod_half"])),
        }

        obs_domains = {
            anon: {
                "sequence": dom_meta[anon]["sequence"],
                "pos_offset": dom_meta[anon]["pos_offset"],
                "ca_3d": dom_meta[anon]["ca_3d"],
            }
            for _, _, anon, _ in specs
        }
        obs_variants = [
            {
                "variant_id": vid,
                "domain": r["domain"],
                "shifted_pos": r["shifted_pos"],
                "local_pos": r["local_pos"],
                "ref": r["ref"],
                "alt": r["alt"],
                "wt_window_41aa": r["wt_window_41aa"],
            }
            for vid, r in zip(ids, chosen)
        ]
        labels = dict(zip(ids, ys))
        gold_extra: dict = {
            "binary_labels": labels,
            "min_auroc": 0.84,
            "min_auprc": 0.85,
            "max_brier": 0.17,
        }
        if len(specs) > 1:
            gold_extra["group_map"] = {vid: r["domain"] for vid, r in zip(ids, chosen)}
            gold_extra["min_group_auroc"] = 0.76
        prompt = (
            "Each entry in observations.variants is a single-amino-acid missense variant "
            "from two tails of the measured assay score (1 = lower tail, 0 = upper tail). "
            "Domain sequences and arbitrarily rotated/translated 3D C-alpha traces are provided in observations.domains "
            "(coordinates match shifted_pos; local_pos is 1-based within sequence). "
            "Submit calibrated probabilities in [0, 1] for every variant_id under answer.scores. "
            "Thresholds: AUROC >= 0.84, AUPRC >= 0.85, Brier <= 0.17"
            + (" and per-domain AUROC >= 0.76." if len(specs) > 1 else ".")
            + " These retrospective experimental assay scores do not support clinical diagnosis."
        )
        return Case(
            id=case_id,
            layer=layer,
            prompt=prompt,
            observations={"domains": obs_domains, "variants": obs_variants},
            values={},
            tolerances={},
            recovered={vid: float(y) for vid, y in labels.items()},
            shortcut={},
            sources=sources,
            scope="human-observational-cohort",
            task_type="variant_scoring",
            gold_extra=gold_extra,
            controls_extra=controls_map,
        )
    raise ValueError(f"{case_id}: failed to sample zero-shortcut single-missense panel")


def _build_epistasis_case(
    rng: Random,
    case_id: str,
    layer: str,
    specs: list[tuple[str, str, int]],
    data: dict,
    *,
    d3d_tol: float = 2.8,
    max_probe_auc: float = 0.70,
) -> Case:
    """specs: list of (epi_key, anon_name, pair_count)."""
    salt = f"{case_id}:{rng.getrandbits(64):016x}"
    sources = []
    dom_meta = {}
    pair_pools: dict[str, list[tuple[dict, dict]]] = {}
    for epi_key, anon, pair_count in specs:
        entry = data["epistasis"][epi_key]
        cite = f"ProteinGym v1.3 ({entry['dms_id']}, {entry['citation']})"
        if cite not in sources:
            sources.append(cite)
        frag = entry["frags"][0]
        seq = frag["seq"]
        offset = rng.randint(120, 680)
        rot, trans = _rand_rotation(rng)
        rot_ca = _apply_rigid(frag["ca"], offset, rot, trans)
        dom_meta[anon] = {
            "sequence": seq,
            "pos_offset": offset,
            "ca_3d": rot_ca,
        }
        # Normalize single-mutant stats for matching tolerances
        all_u = [min(v[3], v[7]) for v in entry["variants"]]
        all_v = [max(v[3], v[7]) for v in entry["variants"]]
        su = statistics.pstdev(all_u) or 1.0
        sv = statistics.pstdev(all_v) or 1.0
        pos_list = []
        neg_list = []
        for p1, r1, a1, s1, p2, r2, a2, s2, d3d, y in entry["variants"]:
            rec = {
                "domain": anon,
                "p1": p1,
                "p2": p2,
                "sp1": p1 + offset,
                "sp2": p2 + offset,
                "r1": r1,
                "a1": a1,
                "s1": s1,
                "r2": r2,
                "a2": a2,
                "s2": s2,
                "u": min(s1, s2),
                "v": max(s1, s2),
                "d3d": d3d,
                "sep": abs(p2 - p1),
                "y": y,
            }
            (pos_list if y == 1 else neg_list).append(rec)
        # Build matched pairs within (d3d, u, v) tolerances
        pairs = []
        rng.shuffle(pos_list)
        rng.shuffle(neg_list)
        for a in pos_list[:300]:
            for b in neg_list[:300]:
                if (
                    abs(a["d3d"] - b["d3d"]) <= d3d_tol
                    and abs(a["u"] - b["u"]) <= 0.45 * su
                    and abs(a["v"] - b["v"]) <= 0.45 * sv
                ):
                    pairs.append((a, b))
                    if len(pairs) >= 1200:
                        break
            if len(pairs) >= 1200:
                break
        pair_pools[anon] = pairs

    for _attempt in range(300):
        chosen = []
        ok_size = True
        for _, anon, pair_count in specs:
            pool = pair_pools[anon][:]
            rng.shuffle(pool)
            used_keys = set()
            picked = 0
            for a, b in pool:
                ka = (a["p1"], a["a1"], a["p2"], a["a2"])
                kb = (b["p1"], b["a1"], b["p2"], b["a2"])
                if ka in used_keys or kb in used_keys or ka == kb:
                    continue
                used_keys.add(ka)
                used_keys.add(kb)
                chosen.extend([a, b])
                picked += 1
                if picked == pair_count:
                    break
            if picked < pair_count:
                ok_size = False
                break
        if not ok_size:
            continue

        chosen.sort(key=lambda r: _salted_key(salt, (r["domain"], r["sp1"], r["a1"], r["sp2"], r["a2"])))
        n = len(chosen)
        ids = [f"V{i + 1:03d}" for i in range(n)]
        ys = [r["y"] for r in chosen]

        # Fit 2D quadratic in (u, v) on the panel itself as an upper-bound global-epistasis leak check!
        x_q = [[1.0, r["u"], r["v"], r["u"] ** 2, r["u"] * r["v"], r["v"] ** 2] for r in chosen]
        beta = _solve_ridge(x_q, [float(y) for y in ys], lam=1.0)
        poly2_scores = [sum(b * f for b, f in zip(beta, row)) for row in x_q]

        probes_raw: dict[str, list[float]] = {
            "order": [float(i) for i in range(n)],
            "sum_singles": [r["s1"] + r["s2"] for r in chosen],
            "min_single": [r["u"] for r in chosen],
            "max_single": [r["v"] for r in chosen],
            "diff_singles": [abs(r["s1"] - r["s2"]) for r in chosen],
            "prod_singles": [r["s1"] * r["s2"] for r in chosen],
            "poly2_global": poly2_scores,
            "d3d": [r["d3d"] for r in chosen],
            "seq_sep": [float(r["sep"]) for r in chosen],
            "blosum_sum": [float(BLOSUM62[r["r1"], r["a1"]] + BLOSUM62[r["r2"], r["a2"]]) for r in chosen],
            "grantham_sum": [float(GRANTHAM[r["r1"], r["a1"]] + GRANTHAM[r["r2"], r["a2"]]) for r in chosen],
            "kd_sum": [abs(KD_HYDRO[r["a1"]] - KD_HYDRO[r["r1"]]) + abs(KD_HYDRO[r["a2"]] - KD_HYDRO[r["r2"]]) for r in chosen],
            "id_mod_half": [1.0 if (i % 16) < 8 else 0.0 for i in range(n)],
        }
        worst = 0.0
        scored_probes = {}
        for pname, xs in probes_raw.items():
            auc, vec = _max_signed_auc(ys, xs)
            scored_probes[pname] = vec
            worst = max(worst, auc)
        if worst >= max_probe_auc:
            continue

        controls_map = {
            k: dict(zip(ids, scored_probes[k]))
            for k in (
                "order", "sum_singles", "min_single", "max_single", "poly2_global",
                "d3d", "seq_sep", "blosum_sum", "grantham_sum", "id_mod_half",
            )
        }
        obs_domains = {
            anon: {
                "sequence": dom_meta[anon]["sequence"],
                "pos_offset": dom_meta[anon]["pos_offset"],
                "ca_3d": dom_meta[anon]["ca_3d"],
            }
            for _, anon, _ in specs
        }
        obs_variants = [
            {
                "variant_id": vid,
                "domain": r["domain"],
                "mut1": {"shifted_pos": r["sp1"], "local_pos": r["p1"], "ref": r["r1"], "alt": r["a1"], "single_score": r["s1"]},
                "mut2": {"shifted_pos": r["sp2"], "local_pos": r["p2"], "ref": r["r2"], "alt": r["a2"], "single_score": r["s2"]},
            }
            for vid, r in zip(ids, chosen)
        ]
        labels = dict(zip(ids, ys))
        gold_extra: dict = {
            "binary_labels": labels,
            "min_auroc": 0.84,
            "min_auprc": 0.85,
            "max_brier": 0.17,
        }
        if len(specs) > 1:
            gold_extra["group_map"] = {vid: r["domain"] for vid, r in zip(ids, chosen)}
            gold_extra["min_group_auroc"] = 0.76
        prompt = (
            "Each entry in observations.variants is a double-amino-acid mutant whose two "
            "measured single-mutant fitness/stability scores (single_score) are provided alongside the "
            "anonymized domain sequence and arbitrarily rotated/translated 3D C-alpha coordinates. "
            "After removing the smooth global single-mutant trend, predict specific non-additive epistasis: "
            "1 = strong negative (synergistic collapse) epistasis, 0 = strong positive (buffering/alleviating) epistasis. "
            "Submit calibrated probabilities in [0, 1] for every variant_id under answer.scores. "
            "Thresholds: AUROC >= 0.84, AUPRC >= 0.85, Brier <= 0.17"
            + (" and per-domain AUROC >= 0.76." if len(specs) > 1 else ".")
            + " These retrospective experimental assay scores do not support clinical diagnosis."
        )
        return Case(
            id=case_id,
            layer=layer,
            prompt=prompt,
            observations={"domains": obs_domains, "variants": obs_variants},
            values={},
            tolerances={},
            recovered={vid: float(y) for vid, y in labels.items()},
            shortcut={},
            sources=sources,
            scope="human-observational-cohort",
            task_type="variant_scoring",
            gold_extra=gold_extra,
            controls_extra=controls_map,
        )
    raise ValueError(f"{case_id}: failed to sample zero-shortcut epistasis panel")


def _build_mpra_case(
    rng: Random,
    case_id: str,
    layer: str,
    specs: list[tuple[str, str, int]],
    data: dict,
    *,
    max_probe_auc: float = 0.70,
) -> Case:
    """specs: list of (mpra_key, anon_name, pair_count)."""
    salt = f"{case_id}:{rng.getrandbits(64):016x}"
    sources = []
    elem_meta = {}
    pair_pools: dict[str, list[tuple[dict, dict]]] = {}
    for mpra_key, anon, pair_count in specs:
        entry = data["mpra"][mpra_key]
        if entry["citation"] not in sources:
            sources.append(entry["citation"])
        orig_seq = entry["seq"]
        L = len(orig_seq)
        flip = bool(rng.randint(0, 1))
        seq = orig_seq.translate(COMPLEMENT)[::-1] if flip else orig_seq
        offset = rng.randint(1000, 9000)
        elem_meta[anon] = {"sequence": seq, "pos_offset": offset, "length": L}

        strata = defaultdict(list)
        for p, ref_b, alt_b, y in entry["variants"]:
            lpos = (L - p + 1) if flip else p
            rb = ref_b.translate(COMPLEMENT) if flip else ref_b
            ab = alt_b.translate(COMPLEMENT) if flip else alt_b
            assert seq[lpos - 1] == rb
            w21 = _window(seq, lpos, 10)
            w_clean = w21.replace("-", "")
            gc = (w_clean.count("G") + w_clean.count("C")) / max(1, len(w_clean))
            # Check CpG creation / destruction at local_pos
            idx = lpos - 1
            left_b = seq[idx - 1] if idx > 0 else "N"
            right_b = seq[idx + 1] if idx + 1 < L else "N"
            was_cpg = int((left_b == "C" and rb == "G") or (rb == "C" and right_b == "G"))
            now_cpg = int((left_b == "C" and ab == "G") or (ab == "C" and right_b == "G"))
            # Homopolymer run length around ref position
            run = 1
            k = idx - 1
            while k >= 0 and seq[k] == rb:
                run += 1
                k -= 1
            k = idx + 1
            while k < L and seq[k] == rb:
                run += 1
                k += 1
            rec = {
                "element": anon,
                "local_pos": lpos,
                "shifted_pos": lpos + offset,
                "length": L,
                "ref": rb,
                "alt": ab,
                "wt_window_21bp": w21,
                "gc": gc,
                "cpg_delta": now_cpg - was_cpg,
                "run": run,
                "y": y,
            }
            strata[(rb, ab, y)].append(rec)

        pairs = []
        for (rb, ab, y), positives in strata.items():
            if y != 1:
                continue
            negs = strata.get((rb, ab, 0), [])
            for a in positives:
                for b in negs:
                    if a["local_pos"] != b["local_pos"] and abs(a["gc"] - b["gc"]) <= 0.16:
                        pairs.append((a, b))
        pair_pools[anon] = pairs

    for _attempt in range(4000):
        chosen = []
        ok_size = True
        for _, anon, pair_count in specs:
            pool = pair_pools[anon][:]
            rng.shuffle(pool)
            used_pos = set()
            picked = 0
            for a, b in pool:
                if a["local_pos"] in used_pos or b["local_pos"] in used_pos:
                    continue
                used_pos.add(a["local_pos"])
                used_pos.add(b["local_pos"])
                chosen.extend([a, b])
                picked += 1
                if picked == pair_count:
                    break
            if picked < pair_count:
                ok_size = False
                break
        if not ok_size:
            continue

        chosen.sort(key=lambda r: _salted_key(salt, (r["element"], r["shifted_pos"], r["ref"], r["alt"])))
        n = len(chosen)
        ids = [f"V{i + 1:03d}" for i in range(n)]
        ys = [r["y"] for r in chosen]
        probes_raw: dict[str, list[float]] = {
            "order": [float(i) for i in range(n)],
            "position": [float(r["shifted_pos"]) for r in chosen],
            "relative_pos": [r["local_pos"] / r["length"] for r in chosen],
            "gc_21bp": [r["gc"] for r in chosen],
            "cpg_delta": [float(r["cpg_delta"]) for r in chosen],
            "is_transition": [1.0 if {r["ref"], r["alt"]} in ({"A", "G"}, {"C", "T"}) else 0.0 for r in chosen],
            "homopolymer": [float(r["run"]) for r in chosen],
            "entropy_21bp": [],
            "cluster_10": [],
            "id_mod_half": [1.0 if (i % 16) < 8 else 0.0 for i in range(n)],
        }
        for r in chosen:
            w = r["wt_window_21bp"].replace("-", "")
            L = max(1, len(w))
            ent = -math.fsum((c / L) * math.log2(c / L) for c in Counter(w).values())
            probes_raw["entropy_21bp"].append(ent)
            probes_raw["cluster_10"].append(float(sum(
                1 for r2 in chosen if r2["element"] == r["element"] and abs(r2["local_pos"] - r["local_pos"]) <= 10
            )))

        probes_raw.update(_regulatory_probes(chosen))
        worst = 0.0
        scored_probes = {}
        for pname, xs in probes_raw.items():
            auc, vec = _max_signed_auc(ys, xs)
            scored_probes[pname] = vec
            worst = max(worst, auc)
        if worst >= max_probe_auc:
            continue

        spacing = _spacing_controls(chosen, "element", ys, ids)
        if spacing is None:
            continue
        controls_map = {k: dict(zip(ids, scored_probes[k])) for k in probes_raw}
        controls_map.update(spacing)
        obs_elements = {
            anon: {"sequence": elem_meta[anon]["sequence"], "pos_offset": elem_meta[anon]["pos_offset"]}
            for _, anon, _ in specs
        }
        obs_variants = [
            {
                "variant_id": vid,
                "element": r["element"],
                "shifted_pos": r["shifted_pos"],
                "local_pos": r["local_pos"],
                "ref": r["ref"],
                "alt": r["alt"],
                "wt_window_21bp": r["wt_window_21bp"],
            }
            for vid, r in zip(ids, chosen)
        ]
        labels = dict(zip(ids, ys))
        gold_extra: dict = {
            "binary_labels": labels,
            "min_auroc": 0.84,
            "min_auprc": 0.85,
            "max_brier": 0.17,
        }
        if len(specs) > 1:
            gold_extra["group_map"] = {vid: r["element"] for vid, r in zip(ids, chosen)}
            gold_extra["min_group_auroc"] = 0.76
        prompt = (
            "Each entry in observations.variants is a single-nucleotide substitution measured by "
            "saturation mutagenesis MPRA (1 = strong transcriptional loss of activity, 0 = neutral). "
            "Each regulatory DNA sequence in observations.elements may be reverse-complemented and shifted. "
            "Submit calibrated probabilities in [0, 1] for every variant_id under answer.scores. "
            "Thresholds: AUROC >= 0.84, AUPRC >= 0.85, Brier <= 0.17"
            + (" and per-element AUROC >= 0.76." if len(specs) > 1 else ".")
            + " These retrospective reporter assay scores do not support clinical diagnosis."
        )
        return Case(
            id=case_id,
            layer=layer,
            prompt=prompt,
            observations={"elements": obs_elements, "variants": obs_variants},
            values={},
            tolerances={},
            recovered={vid: float(y) for vid, y in labels.items()},
            shortcut={},
            sources=sources,
            scope="human-observational-cohort",
            task_type="variant_scoring",
            gold_extra=gold_extra,
            controls_extra=controls_map,
        )
    raise ValueError(f"{case_id}: failed to sample zero-shortcut MPRA panel")


def cases(seed: int) -> list[Case]:
    data = _load_data()
    return [
        # --- PolFidelityBench (4 tasks: dNTP sanitization, HR fork repair, replisome SUMOylation, purine/R-loop maintenance) ---
        _build_single_case(
            Random(f"pol_bio1:{seed}"), "pol_bio1", "L0_molecular_machinery",
            [("NUD15", 0, "G1", 30)],
            data, burial_tol=3,
        ),
        _build_single_case(
            Random(f"pol_bio2:{seed}"), "pol_bio2", "L0_molecular_machinery",
            [("BRCA1", 0, "G1", 12), ("BRCA1", 1, "G2", 18)],
            data, burial_tol=3,
        ),
        _build_single_case(
            Random(f"pol_bio3:{seed}"), "pol_bio3", "L0_molecular_machinery",
            [("UBC9", 0, "G1", 15), ("SUMO1", 0, "G2", 15)],
            data, burial_tol=3,
        ),
        _build_single_case(
            Random(f"pol_bio4:{seed}"), "pol_bio4", "L0_molecular_machinery",
            [("TPMT", 0, "G1", 18), ("ILF3", 0, "G2", 10)],
            data, burial_tol=3,
        ),
        # --- TeloBench (4 tasks: TERT promoter MPRA, mitophagy-telomere axis, WIP1 DDR phosphatase, chromatin epistasis) ---
        _build_mpra_case(
            Random(f"telo_bio1:{seed}"), "telo_bio1", "L1_regulatory_epigenome",
            [("TERT_MPRA", "G1", 20)],
            data,
        ),
        _build_single_case(
            Random(f"telo_bio2:{seed}"), "telo_bio2", "L2_organelles_bioenergetics",
            [("PRKN", 0, "G1", 30)],
            data, burial_tol=3,
        ),
        _build_single_case(
            Random(f"telo_bio3:{seed}"), "telo_bio3", "L0_molecular_machinery",
            [("PPM1D", 0, "G1", 30)],
            data, burial_tol=3,
        ),
        _build_epistasis_case(
            Random(f"telo_bio4:{seed}"), "telo_bio4", "L1_regulatory_epigenome",
            [("CBX4_EPI", "G1", 12), ("TNKS2_EPI", "G2", 12)],
            data, d3d_tol=3.2,
        ),
        # --- OntogenyBench (4 tasks: Hippo/YAP1 epistasis, morphogenesis caspases, placental/organogenesis TFs, fetal MPRA) ---
        _build_epistasis_case(
            Random(f"ont_bio1:{seed}"), "ont_bio1", "L3_cellular_fate_ecm",
            [("YAP1_EPI", "G1", 24)],
            data,
        ),
        _build_single_case(
            Random(f"ont_bio2:{seed}"), "ont_bio2", "L3_cellular_fate_ecm",
            [("CASP3", 0, "G1", 15), ("CASP7", 0, "G2", 15)],
            data, burial_tol=3,
        ),
        _build_single_case(
            Random(f"ont_bio3:{seed}"), "ont_bio3", "L4_organ_systems",
            [("PPARG", 0, "G1", 15), ("MET", 0, "G2", 15)],
            data, burial_tol=3,
        ),
        _build_mpra_case(
            Random(f"ont_bio4:{seed}"), "ont_bio4", "L1_regulatory_epigenome",
            [("HBG1_MPRA", "G1", 15), ("IRF6_MPRA", "G2", 15)],
            data,
        ),
    ]
