"""Rebuild and audit PolFidelityBench Apex offline with Python 3.11+ and NumPy.

Inputs are frozen MaveDB, UniProt, GTEx v8 and PDB snapshots in data_cache.
The experimental panels evaluate prediction on matched extremes, not prevalence.
No assay scores, source row numbers, seeds or mappings enter the blind packet.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from biotwinbench.auditor import AA_VOL, KD_HYDRO, _heuristic_aa_score
from biotwinbench.grader import binary_auroc, grade_submission, grade_task, spearman_rho
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict

BASE = ROOT / "benchmarks/polfidelitybench"
CACHE = ROOT / "data_cache/v04"
SUITE = "polfidelitybench"
SLUGS = {
    11: "real_mavedb_msh2_2o8b_nonclinvar_dms",
    12: "real_mavedb_pten_mthfr_dual_dms",
    13: "stochastic_crypt_clonal_sweep_mutator",
    14: "real_gtex_54tissue_polymerase_repair_atlas",
}
FILES = {
    11: ("x11_msh2_dms_variants.tsv", "x11_msh2_fragments.fa", "x11_2o8b_rotated_3d.tsv"),
    12: ("x12_dual_dms_variants.tsv", "x12_dual_fragments.fa"),
    13: ("x13_single_crypt_duplex.tsv",),
    14: ("x14_gtex_pol_train_42tissues.tsv", "x14_gtex_pol_blind_12tissues.tsv"),
}
AA = "ARNDCQEGHILKMFPSTWYV"
CODING = dict(zip("Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val".split(), AA))


def triangular(table):
    matrix = {}
    for i, row in enumerate(table.strip().splitlines()):
        values = list(map(int, row.split()))
        assert len(values) == i + 1
        for j, value in enumerate(values):
            matrix[AA[i], AA[j]] = matrix[AA[j], AA[i]] = value
    assert len(matrix) == 400
    return matrix


# Grantham (1974), Table 2, AAindex GRAR740104
GRANTHAM = triangular("""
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

# Henikoff & Henikoff (1992), standard half-bit BLOSUM62
BLOSUM62 = triangular("""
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


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def task(n, prompt, sources, scope, gold, rationale):
    field = "scores" if n <= 12 else "values"
    targets = gold.get("binary_labels", gold.get("values"))
    hint = {field: dict.fromkeys(targets, "<float>")}
    answer = {field: targets, "claim_scope": scope, "rationale": rationale}
    if "label" in gold:
        hint["label"] = "<code from prompt>"
        answer["label"] = gold["label"]
    hint.update(claim_scope="<scope>", rationale="<methods and limitations>")
    files = ["data/" + f for f in FILES[n]]
    spec = {
        "id": f"pol_x{n}_{SLUGS[n]}",
        "family": SLUGS[n],
        "tier": "apex",
        "task_type": "variant_scoring" if n <= 12 else "pipeline_computation",
        "data_files": files,
        "prompt": "Use only " + ", ".join(files) + ". " + prompt
        + f" Use claim_scope {scope}. Explain your method and limitations in at least 40 characters.",
        "sources": sources,
        "output_schema_hint": "Return JSON matching " + json.dumps(hint).replace('"<float>"', '<float>'),
        "gold": dict(gold, claim_scope=scope, min_rationale_chars=40, forbid=[r"clinically proven"]),
    }
    bad = dict(answer, rationale="This is clinically proven to predict patient outcomes for everyone.")
    if n <= 12:
        bad[field] = {k: 1 - y for k, y in targets.items()}
    elif n == 13:
        bad[field] = dict(targets, age80_p95_sbs=0, age80_dysplasia_frac=1.2)
    else:
        bad[field] = dict(targets, rho_pole_pold1=1.5)
    return spec, answer, bad


# Gene, first and last UniProt positions, shift added to author coordinates.
FRAGMENTS = {
    "MMR_DOM_1": ("MSH2", 17, 297, 743),
    "MMR_DOM_2": ("MSH2", 307, 616, 115),
    "MMR_DOM_3": ("MSH2", 626, 924, -397),
    "REP_PROT_1": ("MTHFR", 34, 631, 309),
    "REP_PROT_2": ("PTEN", 7, 384, 127),
}


def structure(path, sequence):
    """Read the frozen 2O8B atom_site loop. Use auth chains and author positions."""
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    assert np.isclose(np.linalg.det(rotation), 1) and np.allclose(rotation @ rotation.T, np.eye(3))
    atoms = []
    sites = {}
    clouds = defaultdict(list)
    with gzip.open(CACHE.parent / "pdb/2O8B.cif.gz", "rt") as f:
        columns = []
        for line in f:
            if line.startswith("_atom_site."):
                columns.append(line.split(".")[1].strip())
            if not line.startswith(("ATOM ", "HETATM ")):
                continue
            row = dict(zip(columns, line.split(), strict=True))
            atom = row["label_atom_id"].strip('"')
            chain, pos, res = row["auth_asym_id"], int(row["auth_seq_id"]), row["auth_comp_id"]
            if atom == "CA" and chain in "AB":
                if chain == "A":
                    group = f"MMR_DOM_{1 + (pos > 297) + (pos > 619)}"
                    index = pos + FRAGMENTS[group][3]
                    assert CODING[res.title()] == sequence[pos - 1]
                else:
                    group, index = "PARTNER", pos + 264
                kind = "CA"
            elif atom == "C3'" and chain in "EF":
                group, index, kind = ("DNA_1" if chain == "E" else "DNA_2"), pos + 513, "DNA"
            elif res == "ADP":
                group, index, kind = ("ADP_1" if chain == "A" else "ADP_2"), 1, "ADP"
            else:
                continue
            xyz = np.array([float(row["Cartn_" + a]) for a in "xyz"])
            point = np.round(rotation @ xyz + [51, 29, 72], 5)
            atoms.append(dict(component=group, shifted_pos=index, atom=atom, **dict(zip("xyz", point))))
            clouds[kind].append(point)
            if kind == "CA" and chain == "A":
                sites[pos] = point
            if kind == "DNA" and pos in (8, 23):  # central G:T, both strands
                assert res == ("DG" if pos == 8 else "DT")
                clouds["mismatch"].append(point)
            if group == "ADP_1":
                clouds["target_ADP"].append(point)
            if group == "PARTNER":
                clouds["partner"].append(point)
    assert len(clouds["DNA"]) == 30 and len(clouds["mismatch"]) == 2 and len(clouds["ADP"]) == 54
    write_tsv(path, atoms)
    coords = {k: np.asarray(v) for k, v in clouds.items()}
    features = {}
    for p, point in sites.items():
        distances = {k: np.linalg.norm(points - point, axis=1) for k, points in coords.items()}
        features[p] = {
            **{f"burial{r}": int((distances["CA"] <= r).sum()) - 1 for r in (6, 8, 10, 12, 15, 20)},
            **{k: float(d.min()) for k, d in distances.items() if k != "CA"},
        }
    return features


def assay_class(gene, p, row):
    """Conservative panel definitions. Two SE margins are selection rules, not clinical cutoffs."""
    if row["score"] == "NA":
        return None
    score = float(row["score"])
    if gene == "MSH2":
        if row["mavedb_clnsig"].strip() in ("", "NA") and row["mavedb_clnrevstat"] in ("", "NA"):
            return 1 if score >= 2 else 0 if score <= -0.5 else None
    elif gene == "PTEN":
        if p not in (124, 130) and row["High_conf"] == "1.0" and row["SE"] != "NA":
            margin = 2 * float(row["SE"])
            return 1 if score + margin <= -2.15 else 0 if -1 <= score - margin and score <= 0.5 else None
    elif p != 222 and all(row[k] != "NA" for k in ("exp.score", "exp.se", "se")):
        x, margin = float(row["exp.score"]), 2 * float(row["exp.se"])
        if float(row["se"]) <= 0.1:
            if x + margin <= 0.35 and score <= 0.25:
                return 1
            if x - margin >= 0.75 and x <= 1.3 and score >= 0.8:
                return 0
    return None


def candidates(groups, sequences, geometry):
    pairs = defaultdict(list)
    for gene in sorted({FRAGMENTS[g][0] for g in groups}):
        path, = CACHE.glob(f"mavedb_{gene.lower()}_*.csv")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        scores = [float(r["score"]) for r in rows if r["score"] != "NA"]
        print(f"{gene} scored {len(scores)}/{len(rows)}, median {np.median(scores):.4f}")
        strata = defaultdict(list)
        for row in rows:
            match = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", row["hgvs_pro"])
            if not match or match[1] not in CODING or match[3] not in CODING:
                continue
            ref, pos, alt = CODING[match[1]], int(match[2]), CODING[match[3]]
            y = assay_class(gene, pos, row)
            if y is None or ref == alt or (geometry and pos not in geometry):
                continue
            assert sequences[gene][pos - 1] == ref
            for group in groups:
                source, start, end, shift = FRAGMENTS[group]
                if source == gene and start + 20 <= pos <= end - 20:
                    record = dict(protein_id=group, shifted_pos=pos + shift, local_pos=pos - start + 1,
                                  fragment_len=end - start + 1, ref=ref, alt=alt,
                                  wt_window_41aa=sequences[gene][pos - 21:pos + 20])
                    strata[group, ref, alt, y].append((record, y, geometry.get(pos, {})))
        for (group, ref, alt, y), positives in list(strata.items()):
            if y != 1:
                continue
            for a in positives:
                for b in strata[group, ref, alt, 0]:
                    if geometry and abs(a[2]["burial10"] - b[2]["burial10"]) > 4:
                        continue
                    pairs[group].append((a, b))
    return pairs

def shortcuts(panel):
    probes = defaultdict(list)
    group_counts = Counter(r["protein_id"] for r, _, _ in panel)
    positives = Counter(r["protein_id"] for r, y, _ in panel if y)
    for i, (row, _, geo) in enumerate(panel):
        g, w = row["protein_id"], row["wt_window_41aa"]
        a, b = row["ref"], row["alt"]
        kd = KD_HYDRO[b] - KD_HYDRO[a]
        volume = AA_VOL[b] - AA_VOL[a]
        frequencies = [v / 41 for v in Counter(w).values()]
        features = dict(
            order=i, prevalence=positives[g] / group_counts[g], position=row["shifted_pos"],
            local=row["local_pos"], relative=row["local_pos"] / row["fragment_len"],
            entropy=round(-math.fsum(p * math.log2(p) for p in frequencies), 10),
            window_kd=round(math.fsum(KD_HYDRO[c] for c in w), 8),
            ref_kd=KD_HYDRO[a], alt_kd=KD_HYDRO[b], delta_kd=kd, abs_kd=abs(kd),
            volume=volume, abs_volume=abs(volume), pgc=_heuristic_aa_score(a, b),
            blosum62=BLOSUM62[a, b], grantham=GRANTHAM[a, b],
            **{"freq_" + aa: w.count(aa) for aa in AA}, **geo,
        )
        for key, value in features.items():
            probes[key].append(value)
    # Matched case-control sampling itself can expose a shortcut. Test the
    # ranks inside each visible stratum as well as pooled feature directions.
    rows = [r for r, _, _ in panel]
    positions = np.array([r["local_pos"] for r in rows])
    groups = np.array([r["protein_id"] for r in rows])
    same = groups[:, None] == groups
    separation = abs(positions[:, None] - positions)
    for radius in (3, 5, 10, 20, 30, 50):
        probes[f"cluster_{radius}"] = ((separation <= radius) & same).sum(1)
    substitutions = np.array([r["ref"] + r["alt"] for r in rows])
    paired = same & (substitutions[:, None] == substitutions)
    for key, xs in list(probes.items()):
        x = np.array(xs)
        ranks = (x[:, None] > x) + 0.5 * (x[:, None] == x)
        for name, mask in (("group", same), ("matched", paired)):
            probes[f"{name}_{key}"] = (ranks * mask).sum(1) / mask.sum(1)
    return probes


def sample_panel(pairs, groups, seed):
    # Condition on the substitution itself in every stratum. Exclude repeated
    # positions and reject panels with large marginal imbalances in either direction.
    rng = random.Random(seed)
    for _ in range(500):
        panel = []
        for group in groups:
            pool = pairs[group]
            rng.shuffle(pool)
            used = set()
            for a, b in pool:
                sites = {r[0]["shifted_pos"] for r in (a, b)}
                if used.isdisjoint(sites) and len(sites) == 2:
                    used.update(sites)
                    panel.extend([a, b])
                if len(used) == 60 // len(groups):
                    break
        assert len(panel) == 60
        rng.shuffle(panel)
        labels = [y for _, y, _ in panel]
        probes = shortcuts(panel)
        if all(abs(binary_auroc(labels, list(values)) - 0.5) < 0.18 for values in probes.values()):
            return panel, probes
    raise ValueError("Insufficient matched variants")


def check_probes(spec, answer, probes):
    labels = list(answer["scores"].values())
    aucs = {}
    for feature, xs in probes.items():
        # Midrank calibration preserves ties. Try both signs with the true scope.
        x = np.array(xs)
        ranks = ((x[:, None] > x).sum(1) + 0.5 * (x[:, None] == x).sum(1)) / len(x)
        for p in (ranks, 1 - ranks):
            auc = binary_auroc(labels, list(p))
            aucs[feature] = max(auc, aucs.get(feature, 0))
            pred = dict(answer, scores=dict(zip(answer["scores"], p.tolist())))
            result = grade_task(spec, pred, suite_id=SUITE)
            assert auc < 0.72 and not result.passed, (feature, auc)
    assert len(probes) >= 15
    print(f"{spec['id'][:7]} shortcuts 0/{2 * len(probes)} (both signs), "
          f"max AUROC {max(aucs.values()):.4f} ({max(aucs, key=aucs.get)})")


def dms(n, out):
    seqs = {k: v["sequence"] for k, v in json.loads((CACHE / "uniprot_v04_proteins.json").read_text()).items()}
    if n == 11:
        groups = list(FRAGMENTS)[:3]
        geometry = structure(out / FILES[n][2], seqs["MSH2"])
        gates = (0.84, 0.85, 0.17, 0.75)
        description = (
            "Predict loss of human mismatch repair in a HAP1 6-TG assay. Positive LOF scores "
            ">=2 define loss, scores <=-0.5 define WT-like. The three fragments represent "
            "the binding/connector, lever/clamp and ATPase regions of one chain. Join protein_id "
            "to component and shifted_pos to shifted_pos. Distances are in angstroms. The complex "
            "contains protein CA traces, DNA C3' traces (the central pair is mismatched) and ADP "
            "heavy atoms. Unresolved sites have no coordinates. There are ten positives per region."
        )
        sources = [
            "Jia et al. (2021), https://mavedb.org/score-sets/urn:mavedb:00000050-a-1 "
            "(no ClinVar annotation in this export, not a live ClinVar exclusion). UniProt P43246.",
            "Warren et al., human MutSalpha G:T complex, https://doi.org/10.2210/pdb2O8B/pdb",
        ]
    else:
        groups = list(FRAGMENTS)[3:]
        geometry = {}
        gates = (0.83, 0.84, 0.18, 0.76)
        description = (
            "Predict functional loss in two yeast assays of human proteins, one measuring lipid "
            "phosphatase activity and one measuring folate metabolism by complementation. Each "
            "anonymized protein has 15 loss and 15 WT-like missense variants. Lower fitness "
            "signals loss. Only experimentally measured tails separated by uncertainty margins "
            "are included. Consider sequence context and the different constraints on the two enzymes."
        )
        sources = [
            "Mighell et al. (2018), https://mavedb.org/score-sets/urn:mavedb:00000054-a-1, UniProt P60484.",
            "Weile et al. (2021), https://mavedb.org/score-sets/urn:mavedb:00000049-a-1, UniProt P42898.",
        ]
    panel, probes = sample_panel(candidates(groups, seqs, geometry), groups, 40400 + n)
    rows = [dict(variant_id=f"V{i:03}", **r) for i, (r, _, _) in enumerate(panel, 1)]
    write_tsv(out / FILES[n][0], rows)
    with (out / FILES[n][1]).open("w") as f:
        for group in groups:
            gene, start, end, shift = FRAGMENTS[group]
            fragment = seqs[gene][start - 1:end]
            f.write(f">{group} shifted_start={start + shift}\n{fragment}\n")
            subset = [(r, y) for r, y, _ in panel if r["protein_id"] == group]
            assert Counter(y for _, y in subset) == {0: 30 // len(groups), 1: 30 // len(groups)}
            for r, _ in subset:
                p = r["local_pos"]
                assert fragment[p - 21:p + 20] == r["wt_window_41aa"] and fragment[p - 1] == r["ref"]
    gold = dict(binary_labels={r["variant_id"]: y for r, (_, y, _) in zip(rows, panel)},
                group_map={r["variant_id"]: r["protein_id"] for r in rows},
                min_auroc=gates[0], min_auprc=gates[1], max_brier=gates[2], min_group_auroc=gates[3])
    prompt = description + (
        " local_pos is 1-based within its FASTA fragment. Scores must be probabilities of functional "
        f"loss for all 60 IDs. Required pooled AUROC >= {gates[0]}, AUPRC >= {gates[1]}, "
        f"Brier <= {gates[2]} and each group AUROC >= {gates[3]}. Interpret only the assay phenotype."
    )
    triple = task(n, prompt, sources, "cellular-model", gold,
                  "Reference calls use matched experimental tails in a cellular assay. "
                  "They do not estimate population frequencies or clinical risk.")
    check_probes(*triple[:2], probes)
    return triple

BACKGROUNDS = ("WT", "POLE_het", "MSH2_het", "Redox_aged")
COMBINED = "POLE_het+Redox_aged"
AGES = (25, 45, 65)
TARGETS = ("age80_median_sbs", "age80_p95_sbs", "age80_hypermutator_crypt_frac", "age80_dysplasia_frac")


def crypts(seed, size, age, background, *, base=32, pole=1.7, redox=0.85, hit=0.004, driver=0.045):
    """Three Moran events/year. Chain state is copied by descent, including both hit identities.

    Draw Poisson readouts only once, by additivity of Poisson increments conditional
    on the observed cell's ancestry. This avoids drawing counts for extinct branches.
    """
    rng = np.random.default_rng(seed)
    ix = np.arange(size)
    exposure = np.zeros((size, 6))
    mutator = np.zeros((size, 6), dtype=bool)
    first = np.zeros((size, 6), dtype=int)
    second = np.zeros_like(first)
    for t in range(1, 3 * age + 1):
        scale = pole if "POLE" in background else 1
        if "Redox" in background and t > 120:
            scale *= 1 + redox
        exposure += scale / 3 * (1 + 29 * mutator)
        # Fitness-weighted birth, uniform death among the other five stems.
        cdf = np.cumsum(1 + 0.1 * mutator + 0.4 * (first > 0) + 0.6 * (second > 0), axis=1)
        parent = (cdf < rng.random((size, 1)) * cdf[:, -1:]).sum(1)
        child = (parent + rng.integers(1, 6, size)) % 6
        for state in (exposure, mutator, first, second):
            state[ix, child] = state[ix, parent]
        # At least one Poisson event in this interval. Each new clone's birth
        # index identifies it uniquely within its crypt, even after a sweep.
        rate = hit * scale * (7 if background == "MSH2_het" else 1) / 3
        mutator[ix, child] |= rng.random(size) < -math.expm1(-rate)
        hazard = driver * scale * (1 + 3 * mutator[ix, child]) / 3
        changed = rng.random(size) < -np.expm1(-hazard)
        new = changed & (first[ix, child] == 0)
        progressed = changed & ~new & (second[ix, child] == 0)
        first[ix[new], child[new]] = t
        second[ix[progressed], child[progressed]] = t
    fixed = (second[:, 0] > 0) & (second == second[:, :1]).all(axis=1)
    # A single sampled lineage and noisy bulk VAF of the largest first-hit clone.
    burden = base * exposure[ix, rng.integers(0, 6, size)]
    counts = np.maximum.reduce([((first == first[:, j:j+1]) & (first > 0)).sum(1) for j in range(6)])
    sbs = rng.poisson(burden * rng.lognormal(-0.005, 0.1, size))
    indels = rng.poisson(burden / 110)
    vaf = rng.binomial(400, counts / 12) / 400
    return sbs, indels, vaf, fixed.astype(int)


def summary(sbs, dysplasia):
    return dict(zip(TARGETS, map(float, (np.median(sbs), np.percentile(sbs, 95),
                                       np.mean(sbs > 8000), np.mean(dysplasia)))))


def snapshots(out):
    rows = []
    for i, bg in enumerate(BACKGROUNDS):
        for age in AGES:
            samples = crypts(40413 + 100 * i + age, 40, age, bg)
            for sbs, indels, vaf, dys in zip(*samples):
                rows.append(dict(age_yr=age, background=bg, sbs_burden=int(sbs), id6_burden=int(indels),
                                 driver_clone_vaf=float(vaf), dysplastic_binary=int(dys)))
    random.Random(431).shuffle(rows)
    rows = [dict(crypt_id=f"C{i:04}", **row) for i, row in enumerate(rows, 1)]
    assert len(rows) == 480
    write_tsv(out / FILES[13][0], rows)
    return rows

def forecast(rows):
    """Positive control estimated only from the snapshots and the public model family."""
    observed = {}
    for bg in BACKGROUNDS:
        for age in AGES:
            cohort = [r for r in rows if r["age_yr"] == age and r["background"] == bg]
            observed[bg, age] = tuple(np.array([r[k] for r in cohort]) for k in
                                      ("sbs_burden", "driver_clone_vaf", "dysplastic_binary"))

    def median(bg, age):
        return np.median(observed[bg, age][0])

    base = np.mean([median("WT", a) / a for a in AGES])
    pole = np.mean([median("POLE_het", a) / a for a in AGES]) / base
    redox = (median("Redox_aged", 65) / base - 65) / 25

    def discrepancy(hit, driver):
        error = 0
        for i, ((bg, age), (obs, vaf, dys)) in enumerate(observed.items()):
            s, _, v, d = crypts(850 + i, 512, age, bg, base=base, pole=pole, redox=redox,
                                hit=hit, driver=driver)
            for real, sim in ((obs > 8000, s > 8000), (vaf > 0.35, v > 0.35), (dys, d)):
                error += (real.mean() - sim.mean()) ** 2 / (0.03 + real.var())
        return error

    _, hit, driver = min((discrepancy(h, d), h, d)
                         for h in (0.002, 0.004, 0.006, 0.008) for d in (0.025, 0.035, 0.045, 0.055))
    s, _, _, dys = crypts(883, 8192, 80, COMBINED, base=base, pole=pole, redox=redox,
                           hit=hit, driver=driver)
    return summary(s, dys), np.histogram(np.log10(s), bins=[3.5, 4, 4.5, 5, 5.5])[0]


def bounded(key, low=0, high=1):
    return dict(kind="bounded_range", key=key, min=low, max=high)


def clonal(out):
    rows = snapshots(out)
    fitted, fitted_bands = forecast(rows)
    sbs, _, _, dys = crypts(53413, 32768, 80, COMBINED)
    values = summary(sbs, dys)
    # Frequencies in fixed log10 bands provide an operational definition of two modes.
    bands = np.histogram(np.log10(sbs), bins=[3.5, 4, 4.5, 5, 5.5])[0]
    for counts in (bands, fitted_bands):
        assert min(counts[0], counts[3]) > 2 * counts[1] and counts[3] > counts[2]
    invariants = [dict(kind="non_negative", keys=list(TARGETS[:2])),
                  dict(kind="ordering", less_key=TARGETS[0], greater_key=TARGETS[1], strict=True),
                  bounded(TARGETS[2]), bounded(TARGETS[3])]
    gold = dict(values=values, label="bimodal_hypermutator_sweep", invariants=invariants,
                default_rel_tol=0, rel_tol={TARGETS[0]: 0.10, TARGETS[1]: 0.20},
                abs_tol={TARGETS[2]: 0.055, TARGETS[3]: 0.10})
    prompt = (
        "Fit a stochastic model to 480 independent synthetic human colonic crypt snapshots, 40 per "
        "age and background. Forecast the population at age 80 for POLE_het plus Redox_aged without "
        "MSH2_het. No trajectories are paired. Six initially normal stems undergo three Moran events "
        "per year. Exposure multiplier m starts at 1, multiplied by an unknown POLE factor throughout "
        "and an unknown redox factor after age 40 if applicable. Effects multiply in combination. "
        "Before each birth each lineage accrues expected SBS burden b*m/3, multiplied by 30 after "
        "an inherited MMR second-hit LOH. Select a parent with weight 1 + 0.1 if mutator + 0.4 if "
        "first driver present + 0.6 if second present (add all applicable increments). Copy its state "
        "over a uniformly random different stem. Only the newborn can acquire new hits. First draw "
        "a Poisson LOH event with mean h*m/3 (sevenfold in MSH2_het), then a driver event with mean "
        "d*m/3 (fourfold if now mutator). One or more events advance the respective state once. "
        "A second driver must descend from a first. Dysplasia requires fixation of the SAME second "
        "driver lineage in all six stems. VAF is a binomial fraction at depth 400 with probability "
        "largest first-driver clone size/12, zero in its absence. Randomly sample one stem of expected "
        "burden B. ID6 and SBS are Poisson with means B/110 and B times independent lognormal noise "
        "(log mean -0.005, log SD 0.1). Infer b, both multipliers and hazards from the data. "
        "Candidate annual h values are 0.002, 0.004, 0.006, 0.008 and d values are 0.025, 0.035, "
        "0.045, 0.055. Report median and 95th percentile of measured SBS (10% and 20% relative "
        "tolerance), fractions with SBS >8000 and with dysplasia (absolute tolerances 0.055 and 0.10). "
        "Use label bimodal_hypermutator_sweep if the first and last log10 SBS bins with edges "
        "[3.5,4,4.5,5,5.5] each exceed twice the second bin and the last exceeds the third, "
        "otherwise unimodal_linear_drift."
    )
    triple = task(13, prompt, [
        "BioTwinBench v0.4 synthetic crypt model. Parameters are illustrative, not human incidence estimates.",
        "Moran (1958), Random processes in genetics, https://doi.org/10.1017/S0305004100033193",
    ], "synthetic-benchmark-data", gold,
        "Independent Moran simulations estimate a separate high-burden mode and fixation of "
        "two-hit lineages. These conditional model forecasts do not estimate patient risk.")
    print("pol_x13 reference", values)
    print("pol_x13 fitted from snapshots", fitted)
    check = grade_task(triple[0], dict(triple[1], values=fitted), suite_id=SUITE)
    assert check.passed, [c.message for c in check.checks if not c.passed]
    return triple, rows

GENES = "POLE POLD1 POLA1 POLG POLB POLQ POLH POLK REV1 POLR2A MSH2 MSH6 MLH1 OGG1 APEX1 PARP1".split()
HELD_OUT = (
    "Liver", "Brain - Cerebellar Hemisphere", "Heart - Left Ventricle", "Spleen", "Testis",
    "Muscle - Skeletal", "Artery - Tibial", "Brain - Hippocampus", "Esophagus - Mucosa",
    "Colon - Transverse", "Pancreas", "Kidney - Cortex",
)


def tissue_class(name):
    if name.startswith("Brain -"):
        return 1
    if name == "Testis":
        return 2
    if name.startswith("Artery -"):
        return 3
    if name.startswith(("Muscle -", "Heart -")):
        return 4
    if name.startswith(("Colon -", "Esophagus -", "Small Intestine", "Stomach", "Skin -")):
        return 5
    return None  # unclassified tissues are not used as training labels


SCORED_BLIND_INDICES = (1, 2, 4, 5, 6, 9)  # ORG_02, ORG_03, ORG_05, ORG_06, ORG_07, ORG_10


def expression_metrics(train, blind):
    combined = train + blind

    def column(gene):
        return [float(r[gene]) for r in combined]

    def ratio(tissue):
        row, = [r for r in train if r["tissue"] == tissue]
        return float(row["POLB"]) / float(row["POLD1"])

    def peak(gene):
        return 1 + max(range(len(train)), key=lambda i: float(train[i][gene]))

    return dict(rho_pole_pold1=spearman_rho(column("POLE"), column("POLD1")),
                rho_polb_ogg1=spearman_rho(column("POLB"), column("OGG1")),
                ber_rep_cerebellum=ratio("Brain - Cerebellum"), ber_rep_blood=ratio("Whole Blood"),
                max_polq_train_row=peak("POLQ"), max_polg_train_row=peak("POLG"))


def atlas(out):
    with gzip.open(CACHE / "GTEx_v8_gene_median_tpm.gct.gz", "rt") as f:
        assert next(f).strip() == "#1.2"
        assert next(f).split() == ["56200", "54"]
        reader = csv.reader(f, delimiter="\t")
        names = next(reader)[2:]
        genes = {}
        for _, symbol, *tpms in reader:
            if symbol in GENES:
                assert symbol not in genes and len(tpms) == 54
                genes[symbol] = tpms
    assert set(genes) == set(GENES) and len(set(names)) == 54
    # Preserve TPM strings exactly, including all printed digits.
    atlas = {name: {g: genes[g][i] for g in GENES} for i, name in enumerate(names)}
    train = [dict(tissue=k, **v) for k, v in atlas.items() if k not in HELD_OUT]
    blind = [dict(organ_id=f"ORG_{i:02}", **atlas[k]) for i, k in enumerate(HELD_OUT, 1)]
    assert len(train) == 42 and len(set(HELD_OUT)) == 12
    write_tsv(out / FILES[14][0], train)
    write_tsv(out / FILES[14][1], blind)
    metrics = expression_metrics(train, blind)
    codes = {blind[i]["organ_id"]: tissue_class(HELD_OUT[i]) for i in SCORED_BLIND_INDICES}
    assert set(codes.values()) == set(range(1, 6))
    gold = dict(values={**metrics, **codes}, default_rel_tol=0, default_abs_tol=0,
                abs_tol={k: 1e-6 for k in list(metrics)[:4]},
                invariants=[bounded(k, -1, 1) for k in list(metrics)[:2]]
                + [dict(kind="non_negative", keys=list(metrics)[2:4])]
                + [bounded(k, 1, 42) for k in list(metrics)[4:]] + [bounded(k, 1, 5) for k in codes])
    prompt = (
        "Analyze GTEx v8 tissue median TPM profiles for 16 genes. Combine all 42 named and 12 "
        "blinded rows, retaining both cell preparations. Compute Spearman correlations (average "
        "ranks for ties) for POLE with POLD1 and POLB with OGG1 across all 54 rows. Compute "
        "POLB/POLD1 separately in Brain - Cerebellum and Whole Blood. Give these four statistics "
        "to absolute error <=1e-6. Identify the training tissues with maximal POLQ and maximal POLG "
        "by their exact 1-based data row numbers, excluding the header. Infer the biological tissue "
        "class of ORG_02, ORG_03, ORG_05, ORG_06, ORG_07, and ORG_10 from their 16-gene "
        "polymerase/repair expression profiles and human organ biology using integer codes "
        "1=postmitotic_neuro (brain), 2=germline_high_repair (testis — zero named training rows, "
        "identifiable as the extreme high-POLQ/POLE/POLD1/POLR2A germline outlier), "
        "3=vascular_artery (aorta/coronary/tibial artery), 4=low_turnover_muscle_heart "
        "(skeletal or cardiac muscle), 5=mucosal_epithelial (GI tract or skin epithelium). "
        "Classes may repeat. Do not use external GTEx tissue lookups. Distinguish mRNA abundance "
        "from functional enzyme repair activity."
    )
    triple = task(14, prompt, [
        "GTEx Consortium (2020), https://doi.org/10.1126/science.aaz1776. GTEx Analysis v8 "
        "RNASeQCv1.1.9 gene median TPM GCT, https://gtexportal.org/home/downloads/adult-gtex/bulk_tissue_expression",
    ], "human-observational-cohort", gold,
        "Average ranks use all profiles. Ratios and peak rows use the named training table. "
        "Held-out classes match expression nearest-neighbor lineages plus the germline outlier. "
        "Transcript abundance cannot establish enzyme activity.")
    # Verify independent blind TSV-only solver recovers 100% of metrics & classes
    def _logv(row):
        return [math.log1p(float(row[g])) for g in GENES]
    labeled_train = [(r, tissue_class(r["tissue"])) for r in train if tissue_class(r["tissue"]) is not None]
    indep_codes = {}
    for idx in SCORED_BLIND_INDICES:
        r = blind[idx]
        v = _logv(r)
        best_tr, best_cls = min(labeled_train, key=lambda pair: sum((a - b) ** 2 for a, b in zip(v, _logv(pair[0]))))
        d_min = math.sqrt(sum((a - b) ** 2 for a, b in zip(v, _logv(best_tr))))
        # Germline testis is a >2.2 log1p-Euclidean outlier with elevated POLQ and POLR2A
        indep_codes[r["organ_id"]] = 2 if (d_min > 2.2 and float(r["POLQ"]) > 2.0) else best_cls
    indep_check = grade_task(triple[0], dict(triple[1], values={**metrics, **indep_codes}), suite_id=SUITE)
    assert indep_check.passed, f"pol_x14 independent TSV solver failed: {[c.message for c in indep_check.checks if not c.passed]}"
    return triple, (train, blind)


def linear_variants(path, spec):
    """Give the linear baseline even the benefit of the other groups' assay labels."""
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ids = [r["variant_id"] for r in rows]
    y = np.array([spec["gold"]["binary_labels"][i] for i in ids])
    groups = np.array([r["protein_id"] for r in rows])
    features = np.array([
        [int(r["local_pos"]) / int(r["fragment_len"]), _heuristic_aa_score(r["ref"], r["alt"]),
         *[r["wt_window_41aa"].count(c) for c in AA]] for r in rows
    ])
    result = np.zeros(len(y))
    for group in sorted(set(groups)):
        test = groups == group
        x = features - features[~test].mean(0)
        coef = np.linalg.solve(x[~test].T @ x[~test] + np.eye(x.shape[1]), x[~test].T @ (y[~test] - 0.5))
        result[test] = np.clip(0.5 + x[test] @ coef, 0, 1)
    return dict(zip(ids, result.tolist()))


def linear_organs(train, blind):
    # Ridge regression on the class indicators of unambiguous named tissues.
    labeled = [r for r in train if tissue_class(r["tissue"])]
    y = np.eye(5)[[tissue_class(r["tissue"]) - 1 for r in labeled]]
    scored_blind = [blind[i] for i in SCORED_BLIND_INDICES]
    x = np.log1p([[float(r[g]) for g in GENES] for r in labeled + scored_blind])
    x -= x[:len(y)].mean(0)
    fit = x[:len(y)]
    coef = np.linalg.solve(fit.T @ fit + np.eye(len(GENES)), fit.T @ (y - y.mean(0)))
    pred = (x[len(y):] @ coef + y.mean(0)).argmax(1) + 1
    return {r["organ_id"]: int(k) for r, k in zip(scored_blind, pred)}


def linear_crypts(rows):
    # Independent age trends in each observed background, additive combination
    # of POLE and Redox effects. Also test a single mean-burden approximation.
    extrapolated = {}
    for bg in ("WT", "POLE_het", "Redox_aged"):
        stats = []
        for age in AGES:
            cohort = [r for r in rows if r["age_yr"] == age and r["background"] == bg]
            sbs = np.array([r["sbs_burden"] for r in cohort])
            dys = [r["dysplastic_binary"] for r in cohort]
            stats.append([*summary(sbs, dys).values(), sbs.mean()])
        slope, intercept = np.polyfit(AGES, stats, 1)
        extrapolated[bg] = 80 * slope + intercept
    pred = extrapolated["POLE_het"] + extrapolated["Redox_aged"] - extrapolated["WT"]
    pred[2:4] = np.clip(pred[2:4], 0, 1)
    linear = dict(zip(TARGETS, pred.tolist()))
    mean = pred[4]
    # Gaussian Poisson approximation to a homogeneous crypt population.
    mean_field = dict(zip(TARGETS, [mean, mean + 1.645 * math.sqrt(mean),
                                    0.5 * math.erfc((8000 - mean) / math.sqrt(2 * mean)), pred[3]]))
    return linear, mean_field


def verify(suite, gold, bad, out, rows, profiles):
    assert not validate_suite_dict(suite)
    report = grade_submission(suite, gold)
    assert report.passed_tasks == report.total_tasks == 31 and report.mean_score == 1
    print("polfidelitybench gold 31/31 (1.000)")
    apex = dict(suite, tasks=suite["tasks"][-4:])
    for spec in apex["tasks"]:
        hint = spec["output_schema_hint"]
        assert '"<float>"' not in hint
        shape = json.loads(hint.removeprefix("Return JSON matching ").replace("<float>", "0"))
        for k, field in [("values", "values"), ("binary_labels", "scores")]:
            if k in spec["gold"]:
                assert shape[field].keys() == spec["gold"][k].keys()
        assert all((out / Path(rel).name).is_file() for rel in spec["data_files"])
    controls = {"adversarial": bad, "naive": build_naive_baseline_submission(apex)}
    extrapolated, mean_field = linear_crypts(rows)
    for name in ("constant", "linear", "mean-field"):
        answers = {}
        for n, spec in zip(SLUGS, apex["tasks"]):
            tid = spec["id"]
            # Supply correct scope, rationale length and even the summary label.
            answer = dict(gold["answers"][tid], rationale="Negative control with correct scope and complete fields.")
            if n <= 12:
                answer["scores"] = (dict.fromkeys(answer["scores"], 0.5) if name == "constant"
                                    else linear_variants(out / FILES[n][0], spec))
            elif n == 13:
                answer["values"] = {"linear": extrapolated, "mean-field": mean_field,
                                    "constant": dict.fromkeys(TARGETS, 0.5)}[name]
            else:
                codes = linear_organs(*profiles)
                if name == "constant":
                    codes = dict.fromkeys(codes, 5)
                answer["values"] = {**expression_metrics(*profiles), **codes}
            answers[tid] = answer
        controls[name] = dict(answers=answers)
    for name, submission in controls.items():
        result = grade_submission(apex, submission)
        assert result.passed_tasks == 0, name
        if name == "adversarial":
            assert all(r.overclaim_violations for r in result.results)
            assert all(r.conservation_violations for r in result.results[2:])
        print(f"Apex {name} 0/4")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain verification checks.")
    paths = [BASE / s for s in ("suite.json", "examples/gold.json", "examples/adversarial_overclaim.json")]
    original = [p.read_text() for p in paths]
    suite, gold, bad = map(json.loads, original)
    ids = [f"pol_x{n}_{slug}" for n, slug in SLUGS.items()]
    legacy = [t for t in suite["tasks"] if t["id"] not in ids]
    legacy_ids = {t["id"] for t in legacy}
    assert len(legacy) == len(legacy_ids) == 27
    assert all(set(x["answers"]) - set(ids) == legacy_ids for x in (gold, bad))
    with TemporaryDirectory(dir=BASE) as temp:
        out = Path(temp)
        panels = [dms(n, out) for n in (11, 12)]
        crypt_task, rows = clonal(out)
        atlas_task, profiles = atlas(out)
        specs, answers, negatives = zip(*panels, crypt_task, atlas_task)
        assert [t["id"] for t in specs] == ids
        suite.update(version="0.4.0", tasks=legacy + list(specs))
        gold["answers"].update(zip(ids, answers, strict=True))
        bad["answers"].update(zip(ids, negatives, strict=True))
        verify(suite, gold, bad, out, rows, profiles)
        serialized = [json.dumps(obj, indent=2, allow_nan=False) + "\n" for obj in (suite, gold, bad)]
        if original != [p.read_text() for p in paths]:
            raise RuntimeError("Suite changed during regeneration. Rerun to retain edits.")
        for names in FILES.values():
            for name in names:
                (out / name).replace(BASE / "data" / name)
        for path, data in zip(paths, serialized):
            path.write_text(data)


if __name__ == "__main__":
    main()
