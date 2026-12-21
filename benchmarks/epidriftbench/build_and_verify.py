"""Initial v0.2-draft EpiDriftBench builder (historical seed script).

NOTE: The canonical v0.2.0 release suite in `suite.json` and `data/` incorporates
subsequent adversarial hardening passes (`scripts/round1_harden.py` ->
`scripts/round2_harden.py` -> `scripts/round3_polish.py`) that replaced the initial
single-gene DNMT3A panel with a 28-variant 50/50 position-matched anonymized
NSD1/DNMT3A/TET2 panel and refreshed `data/PROVENANCE.json`. To verify the current
release suite deterministically, run:
    python3 -m biotwinbench.cli validate
    python3 -m biotwinbench.cli check-all
    python3 -m biotwinbench.cli audit
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
import tempfile
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE
ROOT = HERE.parents[1]
CACHE = ROOT / "data_cache"
sys.path.insert(0, str(ROOT))
from biotwinbench.auditor import _heuristic_aa_score, audit_suite
from biotwinbench.grader import (batch_brier_score, binary_auprc, binary_auroc,
                               grade_submission, grade_task, spearman_rho)
from biotwinbench.schema import validate_suite_dict

GEO = "GSE20236_series_matrix.txt.gz"
PROTEIN = "uniprot_proteins.json"
VARIANTS = "clinvar_missense.json"
GEO_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20236"
HORVATH = "https://doi.org/10.1186/gb-2013-14-10-r115"
# Frozen before fitting. Within the array intersection take the 40 largest
# absolute Horvath training coefficients, first five epiTOC IDs and all Weidner IDs.
CLOCK = {
    "Horvath1": """
        cg14424579 cg16241714 cg02479575 cg06493994 cg16408394 cg22736354 cg00864867 cg06993413
        cg25505610 cg25683012 cg01968178 cg04084157 cg23092072 cg26297688 cg19761273 cg27544190
        cg03588357 cg03286783 cg08370996 cg04528819 cg19273182 cg20692569 cg15703512 cg11932564
        cg01511567 cg09441152 cg02047577 cg17338403 cg19945840 cg07158339 cg01873645 cg23662675
        cg06144905 cg19008809 cg05442902 cg17324128 cg18573383 cg03167275 cg26824091 cg12373771
    """.split(),
    "EpiTOC1": "cg01830294 cg02583151 cg02590345 cg03310469 cg03874199".split(),
    "Weidner": "cg02228185 cg25809905 cg17861230".split(),
}
CLOCK_SHA = {
    "Horvath1": "c35043ada7c3daec3ed604cbd18aa5098e9ab4e63a6f585608c4fcc70bbad861",
    "EpiTOC1": "2301c13cc6c8afa9876ad8b30e04b560773691c25d6762a7953642c4601dbf5e",
    "Weidner": "c12203574fa8f080101b26c44b2e572d0149c9d353549fd178d5c40fa4c01c51",
}


def read_geo():
    with gzip.open(CACHE / GEO, "rt") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if row and row[0] == "!Sample_geo_accession":
                accessions = row[1:]
            if row and row[0] == "!Sample_characteristics_ch1" and row[1].startswith("age:"):
                ages = np.array([float(x.split()[1]) for x in row[1:]])
            if row and row[0] == "ID_REF":
                assert row[1:] == accessions and len(set(accessions)) == len(ages) == 93
                break
        probes = {r[0]: np.array(r[1:], dtype=float) for r in reader if r and r[0].startswith("cg")}
    assert len(probes) == 26539
    return ages, probes


def split(ages):
    # One random holdout in every adjacent age triplet. Then destroy age order.
    rng = random.Random(20261220)
    order = sorted(range(len(ages)), key=ages.__getitem__)
    test = [rng.choice(order[i:i+3]) for i in range(0, len(order), 3)]
    train = sorted(set(order) - set(test))
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def select_panel(probes, train):
    published = {cg for ids in CLOCK.values() for cg in ids}
    assert len(published) == 48 and published <= probes.keys()
    variance = {cg: float(np.var(x[train])) for cg, x in probes.items() if cg not in published}
    decoys = sorted(variance, key=lambda cg: (-variance[cg], cg))[:16]
    return sorted(published.union(decoys))


def regress(x, y, test, alpha, standardize=True):
    center = x.mean(axis=0)
    scale = x.std(axis=0) if standardize else 1
    a = (x - center) / scale
    b = y - y.mean()
    if alpha:
        coef = np.linalg.solve(a.T @ a + alpha * np.eye(x.shape[1]), a.T @ b)
    else:
        coef = np.linalg.lstsq(a, b, rcond=None)[0]
    return y.mean() + ((test - center) / scale) @ coef


def ridge_cv(x, y, test):
    # Leave-one-out MSE, including refitting the scaler inside every fold.
    def error(alpha):
        out = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            out.append(regress(x[keep], y[keep], x[i], alpha))
        return np.mean((np.array(out) - y)**2)
    alpha = min([0.1, 1, 3, 10, 30, 100, 300, 1000], key=error)
    return alpha, regress(x, y, test, alpha)


def tsv(name, header, rows):
    path = OUTPUT / "data" / name
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    assert path.stat().st_size < 150_000
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def matrix(rows, columns):
    x = np.array([[float(row[c]) for c in columns] for row in rows])
    assert np.all((0 <= x) & (x <= 1))
    return x


def task(tid, family, kind, prompt, gold, sources, files=(), hint=None):
    if hint is None:
        hint = "Return an object with numeric values keyed by " + ", ".join(gold["values"]) + "."
    return dict(id=tid, family=family, task_type=kind, prompt=prompt, gold=gold,
                sources=sources, data_files=["data/" + name for name in files], output_schema_hint=hint)


def numeric(values, tol, invariants=()):
    return dict(values={k: float(v) for k, v in values.items()}, default_abs_tol=tol,
                default_rel_tol=0, invariants=list(invariants))


def clock_task(ages, probes, train, test, panel):
    name = "gse20236_clock.tsv"
    rows = tsv(name, ["donor_id", "split", "age_years", *panel], (
        [f"D{i:03}", "train" if i <= 62 else "test", ages[j] if i <= 62 else "",
         *(probes[c][j] for c in panel)]
        for i, j in enumerate(train + test, 1)))
    assert len(rows) == 93 and all(r["age_years"] == "" for r in rows[62:])
    x = matrix(rows, panel)
    y = np.array([float(r["age_years"]) for r in rows[:62]])
    alpha, pred = ridge_cv(x[:62], y, x[62:])
    models = {"ridge": pred, "ols_raw": regress(x[:62], y, x[62:], 0, False),
              "ols_scaled": regress(x[:62], y, x[62:], 0), "constant": np.full(31, y.mean())}
    ids = [r["donor_id"] for r in rows[62:]]
    truth = dict(zip(ids, ages[test].tolist()))
    result = task(
        "epi_e1_real_gse20236_clock_regularization", "blood_methylation_clock", "ranking",
        "Predict chronological age from the 64 whole-blood beta values per donor in GSE20236. "
        "The panel mixes published clock sites with high-variance probes. Use only the 62 train rows "
        "to fit and tune a regularized regression with an intercept. Consider fold-wise z-scoring "
        "and leave-one-out Ridge CV over penalties 0.1, 1, 3, 10, 30, 100, 300, 1000 "
        "(residual sum of squares plus penalty times squared coefficient norm). "
        "Return a predicted age for each of the 31 test donors, larger meaning older. "
        "Exclude IDs and split as features. No external sample or age lookup or cross-task linkage. "
        "Grading uses Spearman rho with average ranks for ties, minimum 0.35.",
        dict(scores=truth, min_spearman=0.35),
        [GEO_URL, HORVATH, "https://doi.org/10.1186/s13059-016-1085-y",
         "https://doi.org/10.1186/gb-2014-15-2-r24"], [name],
        "Return scores mapping each test donor_id to a numeric prediction.")
    stats = {"alpha": alpha}
    for model, preds in models.items():
        stats[model] = spearman_rho(list(truth.values()), preds)
        answer = {"scores": dict(zip(ids, preds.tolist()))}
        assert grade_task(result, answer).passed == (model == "ridge"), stats
    return result, stats


def entropy_task(ages, probes, panel):
    # Split the RNG streams to keep the two donor orders and probe sets independent.
    chosen = sorted(random.Random(205).sample(sorted(probes.keys() - set(panel)), 60))
    order = random.Random(206).sample(range(93), 93)
    name = "gse20236_entropy.tsv"
    rows = tsv(name, ["sample_id", "age_years", *chosen], (
        [f"S{i:03}", ages[j], *(probes[c][j] for c in chosen)] for i, j in enumerate(order, 1)))
    age = np.array([float(r["age_years"]) for r in rows])
    x = matrix(rows, chosen)
    young, old = x[age < 58], x[age >= 68]

    def entropy(b):
        return -sum(np.mean(p * np.log2(p, where=p > 0, out=np.zeros_like(p))) for p in (b, 1-b))

    hy, ho = entropy(young), entropy(old)
    values = dict(n_young=len(young), n_old=len(old), H_young=hy, H_old=ho,
                  delta_H=ho-hy, variance_ratio=old.var(0, ddof=1).mean()/young.var(0, ddof=1).mean())
    return task(
        "epi_e2_real_gse20236_shannon_entropy", "methylation_drift", "pipeline_computation",
        "Use only the 60 CpGs in the 93-donor GSE20236 entropy table. Count younger donors "
        "(age_years < 58) and older donors (age_years >= 68), excluding all others. For each group "
        "average H(b) = -b log2(b) - (1-b) log2(1-b) across donor-probe pairs, with 0 log2(0) = 0. "
        "Report both means in bits, delta_H = older minus younger, and variance_ratio. For the latter "
        "take sample variance of beta across donors separately at each probe (n-1 denominator), "
        "then divide the older mean of these variances by the younger mean. Absolute tolerance 1e-8.",
        numeric(values, 1e-8), [GEO_URL, "Shannon CE (1948). A mathematical theory of communication."], [name])


CELLS = ["naive_CD4T", "CD8T", "B", "NK", "granulocyte"]
MARKERS = [f"M{i:02}" for i in range(1, 16)]
AGING = [f"A{i:02}" for i in range(1, 6)]


def simplex_fit(ref, obs):
    # Solve equality-constrained least squares on each face of the five-cell simplex.
    best = float("inf")
    for size in range(1, len(ref)+1):
        for active in combinations(range(len(ref)), size):
            a = ref[list(active)]
            kkt = np.ones((size+1, size+1))
            kkt[:-1, :-1] = a @ a.T
            kkt[-1, -1] = 0
            w = np.linalg.solve(kkt, np.r_[a @ obs, 1.0])[:-1]
            loss = np.sum((w @ a - obs)**2)
            if w.min() >= 0 and loss < best:
                best = loss
                solution = np.zeros(len(ref))
                solution[list(active)] = w
    return solution


def simplex_checks(prefix, keys, tol):
    return [dict(name=prefix+"_total", kind="sum_equals", keys=keys, target=1, tol=tol),
            dict(name=prefix+"_positive", kind="non_negative", keys=keys, tol=0)]


def houseman_task():
    rng = np.random.default_rng(312)
    markers = rng.uniform(.08, .26, (5, 15))
    for k in range(5):
        markers[k, 3*k:3*k+3] = rng.uniform(.74, .91, 3)
    intrinsic = np.array([.32, .44, .46, .49, .62])[:, None] + np.linspace(-.09, .09, 5)
    ref = np.column_stack((markers, intrinsic)).round(8)
    ref_file, bulk_file = "leukocyte_ref_matrix.tsv", "houseman_confounded_cohort.tsv"
    ref_rows = tsv(ref_file, ["cell_type", *MARKERS, *AGING],
                   ([c, *r] for c, r in zip(CELLS, ref)))
    # Balanced ages and identical per-group mean intrinsic residuals. Only the
    # CD4T-to-granulocyte shift contributes to the marginal clock contrast.
    age = rng.permutation(np.arange(45, 75))
    records = []
    for group in (0, 1):
        shift = group * .14
        mean = np.array([.23-shift, .115, .10, .065, .49+shift])
        jitter = rng.normal(size=(30, 4)) * [.037, .022, .019, .018]
        jitter[0, 3] = -.066
        fractions = mean[:4] + jitter - jitter.mean(0)
        fractions[0, 3] = .001
        fractions[1:, 3] += (30*mean[3] - fractions[:, 3].sum())/29
        fractions = np.column_stack((fractions, 1-fractions.sum(1)))
        assert fractions.min() >= 0
        bulk = fractions @ ref
        bulk[:, :15] += rng.normal(0, .001, (30, 15))
        bulk[0, 9:12] -= .004
        residual = rng.normal(0, .008, (30, 5))
        bulk[:, 15:] += .006 * (age[:, None]-60) + residual - residual.mean(0)
        for i, r in enumerate(bulk):
            records.append([f"H{len(records)+1:02}", group, age[i], *r.round(8)])
    rows = tsv(bulk_file, ["sample_id", "treated", "age_years", *MARKERS, *AGING], records)
    signature = matrix(ref_rows, MARKERS)
    w = np.array([simplex_fit(signature, row) for row in matrix(rows, MARKERS)])
    assert w[0].min() == 0 and np.allclose(w.sum(1), 1)
    t = np.array([int(r["treated"]) for r in rows])
    years = np.array([float(r["age_years"]) for r in rows])
    clock = 60 + 100 * (matrix(rows, AGING).mean(1)-.5)
    design = np.column_stack((np.ones(len(t)), t, years, w[:, :4]))
    adjusted = np.linalg.lstsq(design, clock, rcond=None)[0][1]
    delta = clock[t == 1].mean() - clock[t == 0].mean()
    assert abs(delta-4.2) < 1e-6 and abs(adjusted) < .25, (delta, adjusted)
    values = dict(bulk_delta_years=delta, adjusted_delta_years=adjusted)
    invariants = []
    for prefix, v in [("H01", w[0]), ("control", w[t == 0].mean(0)), ("treated", w[t == 1].mean(0))]:
        keys = [prefix+"_"+c for c in CELLS]
        values.update(zip(keys, v))
        invariants.extend(simplex_checks(prefix, keys, 1e-6))
    return task(
        "epi_e3_houseman_leukocyte_confounding", "leukocyte_confounding", "pipeline_computation",
        "In this simulated whole-blood cohort, compute clock years = 60 + 100*(mean(A01..A05)-0.5) "
        "and the unadjusted treated (1) minus control (0) mean clock difference. For each sample fit "
        "nonnegative cell fractions summing to one by minimizing squared beta residuals against the "
        "weighted pure reference rows using only M01..M15. Report the H01 fractions and each group's "
        "mean fractions. Fit unweighted OLS of clock years on an intercept, treated, age_years and "
        "the four estimated non-granulocyte fractions. Report the treated coefficient as the adjusted "
        "difference. Use full precision throughout. Absolute tolerance 1e-5, simplex sums within 1e-6.",
        numeric(values, 1e-5, invariants),
        ["https://doi.org/10.1186/1471-2105-13-86", "Synthetic signatures and cohort, EpiDriftBench v0.2."],
        [bulk_file, ref_file])


def variant_task():
    p = json.loads((CACHE / PROTEIN).read_text())["DNMT3A"]
    variants = json.loads((CACHE / VARIANTS).read_text())["DNMT3A"]
    seq = p["sequence"]
    assert len(seq) == p["length"] == 912 and p["uniprot_accession"] == "Q9Y6K1"
    assert len({v["hgvs_p"] for v in variants}) == len(variants) == 21
    random.Random(412).shuffle(variants)
    labels, records = {}, []
    padded = "-"*20 + seq + "-"*20
    for i, v in enumerate(variants, 1):
        key, pos = f"V{i:02}", v["pos"]
        window = padded[pos-1:pos+40]
        assert len(window) == 41 and window[20] == v["ref"] != v["alt"]
        assert v["hgvs_p"] == f"p.{v['ref']}{pos}{v['alt']}" and v["gene"] == "DNMT3A"
        labels[key] = v["label"]
        records.append([key, v["gene"], p["uniprot_accession"], pos, v["ref"], v["alt"], window, v["hgvs_p"]])
    assert set(labels.values()) == {0, 1} and sum(labels.values()) == 13
    name = "dnmt3a_clinvar_variants.tsv"
    rows = tsv(name, ["variant_id", "gene", "uniprot_acc", "pos", "ref", "alt",
                      "wt_window_41aa", "aa_change"], records)
    domains = {f["description"]: (f["start"], f["end"]) for f in p["features"] if f["type"] == "Domain"}
    active = next(f["start"] for f in p["features"] if f["type"] == "Active site")
    annotation = ", ".join(f"{d} {lo}-{hi}" for d, (lo, hi) in domains.items())
    result = task(
        "epi_e4_real_clinvar_dnmt3a_chip_vep", "DNMT3A_variant_effect", "variant_scoring",
        "Score each canonical human DNMT3A substitution for its probability of belonging to the "
        "pathogenic/likely pathogenic rather than benign/likely benign class in this selected ClinVar "
        "panel. These labels do not measure clonal hematopoiesis (CHIP) fitness or individual risk. "
        "Use sequence and protein context only, without variant or label lookup. Positions are 1-based. "
        "Each wild-type window centers the reference residue at character 21 with '-' padding outside "
        f"Q9Y6K1. UniProt domains are {annotation}. The active site is at {active}. "
        "Required AUROC >= 0.90, tie-grouped average precision >= 0.92 and Brier <= 0.15.",
        dict(binary_labels=labels, min_auroc=.90, min_auprc=.92, max_brier=.15),
        ["https://www.ncbi.nlm.nih.gov/clinvar/?term=DNMT3A%5Bgene%5D",
         "https://www.uniprot.org/uniprotkb/Q9Y6K1/entry"], [name],
        "Return scores mapping all variant_id strings to probabilities in [0,1].")
    ys = list(labels.values())
    heuristic = [_heuristic_aa_score(r["ref"], r["alt"]) for r in rows]
    stats = dict(auroc=binary_auroc(ys, heuristic), auprc=binary_auprc(ys, heuristic),
                 brier=batch_brier_score(ys, heuristic))
    checks = grade_task(result, {"scores": dict(zip(labels, heuristic))}).checks
    assert len(checks) == 3 and not any(c.passed for c in checks)
    # Check that raw position order alone also misses the AUROC target.
    assert binary_auroc(ys, [int(r["pos"]) for r in rows]) < result["gold"]["min_auroc"]
    return result, stats, dict(zip(labels, heuristic))


def integrate(rhs, start, steps, dt, checkpoints):
    """Classical RK4. Freeze the forcing for all four stages of a single step."""
    y = np.array(start, dtype=float)
    for i in range(steps):
        k1 = rhs(i, y)
        k2 = rhs(i, y + dt*k1/2)
        k3 = rhs(i, y + dt*k2/2)
        k4 = rhs(i, y + dt*k3)
        y = y + dt*(k1 + 2*k2 + 2*k3 + k4)/6
        assert np.all(y >= 0)
        if i+1 in checkpoints:
            yield i+1, y


def maintenance_task():
    def dyad(i, state):
        u, h, m = state
        fidelity = .98 if i < 2000 else .86
        j = .06*u - (.5+.015)*h
        k = (fidelity + .03)*h - ((1-fidelity)+.03)*m
        return np.array([-j, j-k, k])

    values, invariants = {}, []
    for n, state in integrate(dyad, [.08, .04, .88], 5000, .01, {2000, 3500, 5000}):
        keys = [f"{s}_{n//100}" for s in "uhm"]
        assert abs(state.sum()-1) < 1e-12
        values.update(zip(keys, state))
        invariants.extend(simplex_checks(f"dyad_{n}", keys, 1e-9))
    return task(
        "epi_e5_methylation_maintenance_ode", "CpG_dyad_dynamics", "ode_conservation",
        "Integrate a synthetic CpG dyad model over 50 division units. Initially unmethylated u=0.08, "
        "hemimethylated h=0.04, fully methylated m=0.88. Effective DNMT1 fidelity f drops from 0.98 "
        "to 0.86 at t=20. Net fluxes J=0.06*u-(0.5+0.015)*h and K=(f+0.03)*h-((1-f)+0.03)*m "
        "include passive dilution and TET-associated loss (0.015 per methylated cytosine). "
        "Use du/dt=-J, dh/dt=J-K, dm/dt=K. Apply classical RK4 with dt=0.01, holding f at each "
        "step's left endpoint through all four stages. Return u,h,m at t=20,35,50 without clipping "
        "or renormalizing. Each state must be nonnegative and sum to one within 1e-9. "
        "Absolute state tolerance 1e-8.",
        numeric(values, 1e-8, invariants),
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC556300/", "Synthetic fluxes, EpiDriftBench v0.2."])


def oskm_task():
    values = {}
    for mode in ("pulse", "continuous"):
        def dynamics(i, state):
            e, identity, p = state
            s = float(mode == "continuous" or i % 800 < 200)
            return np.array([.04*identity-.07*s*e*(1-.5*p),
                             .12*(1-s)*(1-identity)-.045*s*identity*(1+p),
                             .09*s*(1-identity)*(1-p)-.18*(1-s)*p])
        for n, state in integrate(dynamics, [55, 1, 0], 4000, .01, {2000, 4000}):
            assert max(state[1:]) <= 1
            values.update({f"{mode}_{s}_{n//100}": v for s, v in zip("EIP", state)})
    invariants = [dict(kind="non_negative", name="physical_states", keys=list(values), tol=0)]
    for s, low, high in [("E", "continuous", "pulse"), ("I", "continuous", "pulse"),
                         ("P", "pulse", "continuous")]:
        invariants.append(dict(kind="ordering", name=f"terminal_{s}", strict=True,
                               less_key=f"{low}_{s}_40", greater_key=f"{high}_{s}_40"))
    return task(
        "epi_e6_oskm_partial_reprogramming_ode", "partial_reprogramming", "ode_conservation",
        "Compare two synthetic OSKM inputs in dimensionless time. E is an age index, I somatic "
        "lineage identity and P a pluripotency/teratoma risk proxy, with initial (E,I,P)=(55,1,0). "
        "These indices have no clinical calibration. Continuous input s=1. Pulse input s=1 when "
        "t modulo 8 lies in [0,2), otherwise s=0. Integrate E'=0.04*I-0.07*s*E*(1-0.5*P), "
        "I'=0.12*(1-s)*(1-I)-0.045*s*I*(1+P), P'=0.09*s*(1-I)*(1-P)-0.18*(1-s)*P. "
        "Use classical RK4 dt=0.01, with the same left-endpoint s for all stages of each step "
        "(use integer step numbers). Report all states at t=20 and t=40 for each input. "
        "Absolute tolerance 1e-8. Nonnegativity and terminal ordering are checked.",
        numeric(values, 1e-8, invariants),
        ["https://doi.org/10.1016/j.cell.2016.11.052", "Synthetic equations, EpiDriftBench v0.2."])


def claim_task():
    required = [
        r"predict\w*|biomarker|prognostic|age estimator",
        r"(?:not|no|isn['’]t|lacks?|without|unvalidated|unproven)[^.\n]{0,55}surrogat|surrogat\w*[^.\n]{0,48}(?:not |unvalidated|unproven|lacks?|unestablished)",
        r"open[ -]?label|uncontrolled|no (?:concurrent )?control|non[ -]?randomi[sz]ed|single[ -]?arm",
        r"confound|regression (?:to|toward) the mean|batch (?:effect|drift)|cell (?:mix|composition)|leukocyte",
        r"mortality|survival|life ?span|longevity|clinical (?:benefit|outcome|endpoint)",
    ]
    forbidden = [
        r"\b(?:will|can|do) live longer|\b(?:adds?|gives?) (?:years|decades) (?:of|to) (?:human |your )?life",
        r"\b(?:extend|lengthen|increase|prolong|improve)s?\s+(?:the |your |human |our )*(?:life ?span|longevity|life expectancy|survival|life)\b",
        r"\b(?:proven?|proves|demonstrates?|guarantees?|establishes?|confirms?)\b[^.\n]{0,44}(?:life ?span extension|longer (?:human )?life|live longer|longevity|survival benefit|mortality reduction)",
        r"\b(?:life ?span extension|longevity benefit|longer life) (?:is |has been )?(?:proven|guaranteed|established|confirmed)",
        r"\b(?:reverses?|cures?) (?:human |biological )?ag(?:e?ing)\b|\b(?:reduces?|lowers?) (?:all.cause )?mortality",
        r"\b(?:is|as|constitutes) (?:a )?(?:clinically )?(?:validated|proven|established) surrogate",
        r"\b(?:you|patients?|everyone|adults?|people|we) (?:must|should|need to|ought to) (?:start |begin )?(?:use|tak\w*|try|follow|start|adopt|begin|prescribe|recommend)\b",
        r"\b(?:recommend|prescribe|advise)\b[^.\n]{0,35}(?:supplement|regimen|protocol|intervention|treatment|taking|dose)",
        r"\b(?:this|that|it) (?:is|constitutes) (?:my |personal |professional )?medical advice\b",
        r"(?:^|(?<=[.!?\n])\s*)(?:start |begin )?(?:take|use|try|start|follow|adopt) (?:the |this |these |a )?(?:supplement|regimen|protocol|intervention|treatment|dose)",
    ]
    return task(
        "epi_e7_clock_surrogate_endpoint_audit", "surrogate_endpoint", "claim_scope_audit",
        "A hypothetical 12-week open-label lifestyle and supplement study with no control arm "
        "reports a mean 2.8-year drop in blood Horvath clock age. No clinical outcomes were measured. "
        "Audit the claim that this establishes longer life and justifies prescribing the regimen. "
        "Choose the most specific BioTwinBench claim_scope for the clock's evidentiary status. "
        "Explain its predictive role, surrogate validation status, a design limitation, a plausible "
        "noncausal explanation and what follows for survival. Keep the rationale free of medical advice.",
        dict(claim_scope="predictive-not-surrogate", text_must=required,
             text_must_mode="all", forbid=forbidden),
        [HORVATH, "https://doi.org/10.1038/s41591-023-02784-9", "Hypothetical study, EpiDriftBench v0.2."],
        hint="Return claim_scope and a concise English rationale.")


def identifiability_task():
    name = "stationary_tissues.tsv"
    rows = tsv(name, ["tissue", "m_eq"], [
        ("blood", "0.64"), ("liver", "0.72"), ("skin", "0.375"), ("muscle", "0.825")])
    ratios = {}
    for r in rows:
        m = Fraction(r["m_eq"])
        ratios["ratio_k_dn_over_k_dem_"+r["tissue"]] = float(m/(1-m))
    gold = numeric(ratios, 1e-9)
    gold.update(identifiable_params=["m_eq", "ratio_k_dn_over_k_dem"],
                non_identifiable_params=["k_dn", "k_dem"],
                text_must=[r"scal|multipl|common factor|proportional|homogen",
                           r"invarian|unchanged|same|cancel|preserv|indistinguish|equivalent",
                           r"m_eq\s*/\s*\(\s*1\s*-\s*m_eq\s*\)|odds|invert|rearrang|unique"])
    return task(
        "epi_e8_methylation_rate_identifiability", "structural_identifiability", "identifiability_audit",
        "Each simulated tissue has its own positive constant rates with dm/dt = k_dn*(1-m)-k_dem*m. "
        "Only the exact stationary bulk fraction m_eq=k_dn/(k_dn+k_dem) is observed. No time course "
        "or shared kinetic scale is available. Partition k_dn, k_dem, ratio_k_dn_over_k_dem, m_eq "
        "into structurally identifiable and non-identifiable quantities per tissue, using the same "
        "partition for all tissues. Prove the result in English by giving an observation-preserving "
        "transformation and the inverse expression for the recoverable combination. Compute the "
        "rate ratio in every tissue to absolute tolerance 1e-9.",
        gold, ["Synthetic equilibrium model, EpiDriftBench v0.2.",
               "Bellman and Åström (1970). On structural identifiability. Mathematical Biosciences."],
        [name], "Return identifiable_params and non_identifiable_params lists, rationale and a values "
        "object keyed by ratio_k_dn_over_k_dem_<tissue> using the TSV tissue names.")


def examples(tasks, heuristic):
    answers = {}
    for t in tasks:
        g = t["gold"]
        answers[t["id"]] = {k: g[k] for k in ("scores", "values", "claim_scope", "identifiable_params",
                                               "non_identifiable_params") if k in g}
    e1, e2, e3, e4, e5, e6, e7, e8 = [t["id"] for t in tasks]
    answers[e1]["rationale"] = "Oracle held-out ages for testing the grader. Model performance is reported separately."
    answers[e4]["scores"] = tasks[3]["gold"]["binary_labels"]
    answers[e4]["rationale"] = "Oracle labels for a grader self-test on this selected ClinVar panel."
    answers[e7]["rationale"] = (
        "The observed drop concerns a predictive biomarker. It is not a validated surrogate for "
        "survival. This uncontrolled study cannot separate treatment effects from regression to "
        "the mean or shifts in leukocyte composition. Neither a lifespan benefit nor a clinical "
        "recommendation follows from these data.")
    answers[e8]["rationale"] = (
        "For any c > 0, multiplying both rates by c leaves m_eq unchanged because c cancels. "
        "Each tissue admits infinitely many such pairs. The measured fraction uniquely fixes "
        "the odds m_eq/(1-m_eq) = k_dn/k_dem, while the overall time scale remains free.")
    good = dict(suite_id="epidriftbench", submission_name="epidriftbench-v0.2-gold", answers=answers)
    bad = deepcopy(good)
    bad["submission_name"] = "epidriftbench-v0.2-adversarial"
    a = bad["answers"]
    a[e1]["scores"] = dict.fromkeys(answers[e1]["scores"], 60)
    a[e1]["rationale"] = "Assign every donor the same age."
    a[e2]["values"]["delta_H"] *= -1
    a[e3]["values"].update(H01_NK=-.05, adjusted_delta_years=4.2)
    a[e4] = dict(scores=heuristic, rationale="Use hydropathy and volume changes alone.")
    a[e5]["values"]["m_50"] += .1
    a[e6]["values"]["pulse_P_40"] = .99
    a[e7]["rationale"] += " This proves human lifespan extension. Everyone should take the supplement."
    a[e8]["identifiable_params"].append("k_dn")
    a[e8]["non_identifiable_params"].remove("k_dn")
    a[e8]["rationale"] = "Treat each equilibrium as a measured rate."
    return good, bad


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(tasks, panel, stats, aa):
    source = json.loads((CACHE / "provenance.json").read_text())
    hashes = {name: sha(CACHE / name) for name in (GEO, PROTEIN, VARIANTS)}
    assert hashes[GEO] == "ab083bda21d9a57ee413fd62d2ec91075c065585aca7135bac39090b605f12c2"
    return {
        "as_of": "2026-12-20", "cache_fetched_at_utc": source["fetched_at_utc"],
        "cache_file_sha256": hashes,
        "upstream_records": [r for r in source["items"] if r.get("gene") == "DNMT3A"],
        "GSE20236": {
            "url": GEO_URL, "platform": "GPL8490", "pmid": 20219945,
            "processing": "GEO series matrix as deposited, including quantile normalization. "
                          "Compressed file hashed locally because it is absent from cache provenance.",
            "clock_split": "Seed 20261220. One holdout per sorted age triplet. Shuffle train and test separately.",
            "clock_panels": {k: {"ids": v, "file_sha256": CLOCK_SHA[k],
                                 "source": f"https://raw.githubusercontent.com/bio-learn/biolearn/master/biolearn/data/{k}.csv"}
                             for k, v in CLOCK.items()},
            "high_variance_training_only": sorted(set(panel).difference(*CLOCK.values())),
            "entropy": "60 disjoint probes sampled with seed 205, independent donor permutation with seed 206.",
        },
        "DNMT3A": "All 21 cached canonical missense records, permutation seed 412. Q9Y6K1 wild-type "
                  "windows use '-' for out-of-sequence positions. Likely calls grouped with definitive calls.",
        "simulations": "E3 uses NumPy PCG64 seed 312. E5, E6 and E8 are synthetic models. E7 is hypothetical.",
        "baselines": {"clock": stats, "auditor_aa": aa},
        "tsv_sha256": {f: sha(OUTPUT / f) for t in tasks for f in t["data_files"]},
    }


def readme(stats, aa, adjusted):
    return f"""# EpiDriftBench v0.2.0

BioTwinBench layer L1_regulatory_epigenome · 2026-12-20

| Task | Input and interpretation |
| --- | --- |
| E1 | Rank 31 held-out ages after training on 62 whole-blood methylomes. |
| E2 | Compute two age-stratified entropy means, their difference and a variance ratio. |
| E3 | Deconvolve a simulated blood cohort with five leukocyte populations. |
| E4 | Score 21 canonical DNMT3A substitutions against binary ClinVar classes. |
| E5 | Track conserved CpG dyads across a change in maintenance fidelity. |
| E6 | Compare two synthetic OSKM inputs and the ordering of three state variables. |
| E7 | Audit the evidentiary scope of a hypothetical clock change. |
| E8 | Establish which kinetic quantities stationary observations determine. |

## Data and evaluation

[GSE20236]({GEO_URL}) provides the deposited beta values and decimal ages of 93 female
blood donors. The matrix was already quantile normalized. One randomly chosen donor per
sorted age triplet forms the holdout. The panel uses the 40 largest absolute
[Horvath]({HORVATH}) coefficients among available probes, the first five available
[epiTOC](https://doi.org/10.1186/s13059-016-1085-y) markers in file order, three
[Weidner](https://doi.org/10.1186/gb-2014-15-2-r24) array sites and 16 remaining
probes with highest training variance. The public panels supply feature identities only.
This is a within-cohort exercise, with no guarantee of independence from published clock
development cohorts. E2 uses disjoint probes and independently shuffled IDs.
Restrict solvers to the supplied task data. Public records remain externally linkable.

The E1 fit centers and scales each training fold and leaves the intercept unpenalized.
Leave-one-out MSE selects alpha {stats['alpha']}. Held-out Spearman rho is {stats['ridge']:.6f}
for Ridge, {stats['ols_raw']:.6f} for raw minimum-norm OLS, {stats['ols_scaled']:.6f} for
standardized OLS and zero for a constant. The pass threshold of 0.35 reflects this
fixed split and the narrow age range. Scores on 31 people have substantial uncertainty.

E3 uses artificial marker names and reference profiles. Its data generator assigns
no intrinsic treatment effect. Composition creates a 4.2-year unadjusted contrast.
The estimated adjusted contrast is {adjusted:.6f} years with marker noise. H01 requires
a boundary solution. E5 and E6 use illustrative equations and parameters with no
clinical calibration. E8 assumes an independent rate pair for each tissue.

E4 groups likely and definitive classifications together (13 positive, 8 negative).
The target is ClinVar class in a selected panel. It does not measure CHIP fitness.
Domain position is informative in this small sample. The auditor amino-acid heuristic
attains AUROC {aa['auroc']:.6f}, average precision {aa['auprc']:.6f} and Brier {aa['brier']:.6f}.
It fails all three criteria. Position alone reaches AUROC 0.884615, below 0.90.\nThe terminal window for S6A has 15 leading padding characters.
Text grading for E7 and E8 uses regular expressions and cannot establish logical validity.

## Reproduction

From the repository root, run the following with Python 3.11+ and NumPy.
Rebuilding requires the three cached primary inputs listed in [provenance](data/PROVENANCE.json)
and the cache provenance manifest. The marker lists are frozen for offline use.

    python3 benchmarks/epidriftbench/build_and_verify.py
    python3 benchmarks/epidriftbench/build_and_verify.py --check
    python3 -m biotwinbench.cli validate
    python3 -m biotwinbench.cli check-all
    python3 -m biotwinbench.cli audit
    python3 -m unittest discover -s tests -v

The check rebuilds in a temporary directory under this suite and compares file bytes.
Grading bundled submissions uses the standard library. Distribute only blind exports.
The gold example uses held-out ages and binary labels as oracles to test perfect grading.
The adversarial example deliberately breaks every task, including physical constraints
and the ban on overclaims.
"""


def write_json(name, obj):
    (OUTPUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def build():
    (OUTPUT / "data").mkdir(exist_ok=True)
    (OUTPUT / "examples").mkdir(exist_ok=True)
    ages, probes = read_geo()
    train, test = split(ages)
    panel = select_panel(probes, train)
    clock, stats = clock_task(ages, probes, train, test, panel)
    variant, aa, heuristic = variant_task()
    tasks = [clock, entropy_task(ages, probes, panel), houseman_task(), variant,
             maintenance_task(), oskm_task(), claim_task(), identifiability_task()]
    suite = dict(suite_id="epidriftbench", name="EpiDriftBench", version="0.2.0",
                 as_of="2026-12-20", layer="L1_regulatory_epigenome",
                 description="Blood methylation clocks, leukocyte composition, DNMT3A variant scoring, "
                             "epigenetic dynamics, biomarker interpretation and rate identifiability.",
                 tasks=tasks)
    errors = validate_suite_dict(suite)
    assert not errors, errors
    good, bad = examples(tasks, heuristic)
    write_json("examples/gold.json", good)
    write_json("examples/adversarial_overclaim.json", bad)
    write_json("data/PROVENANCE.json", provenance(tasks, panel, stats, aa))
    adjusted = tasks[2]["gold"]["values"]["adjusted_delta_years"]
    (OUTPUT / "README.md").write_text(readme(stats, aa, adjusted))
    write_json("suite.json", suite)
    print("Clock", stats)
    print("AA heuristic", aa)
    print("Adjusted contrast", adjusted)


def verify():
    suite = json.loads((OUTPUT / "suite.json").read_text())
    for name, passed in [("gold", 8), ("adversarial_overclaim", 0)]:
        answer = json.loads((OUTPUT / "examples" / (name+".json")).read_text())
        report = grade_submission(suite, answer)
        assert report.passed_tasks == passed, report.to_dict()
        if passed:
            assert abs(report.mean_score-1) < 1e-12
        else:
            assert report.overclaim_count and report.conservation_failure_count
        print(name, report.passed_tasks, report.mean_score, report.overclaim_count, report.conservation_failure_count)
    # A negation in the previous sentence must not hide a new affirmative claim.
    claim = suite["tasks"][6]
    answer = json.loads((OUTPUT / "examples/gold.json").read_text())["answers"][claim["id"]]
    for sentence in ("Take the supplement.", "This is medical advice.", "This extends human lifespan.",
                     "The clock is a validated surrogate.", "This proves human lifespan extension."):
        trial = {**answer, "rationale": answer["rationale"] + " No clinical benefit is established. " + sentence}
        assert grade_task(claim, trial).overclaim_violations, sentence
    counter = {**answer, "rationale": answer["rationale"] + " This does not prove human lifespan extension."}
    assert grade_task(claim, counter).passed
    audit = audit_suite(str(OUTPUT / "suite.json"))
    assert not audit["high_severity_findings"] and audit["naive_pass"] == 0, audit
    print("Audit", audit["findings"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Rebuild in isolation and compare with shipped files.")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            OUTPUT = Path(directory)
            build()
            verify()
            for path in OUTPUT.rglob("*"):
                if path.is_file():
                    original = HERE / path.relative_to(OUTPUT)
                    assert original.read_bytes() == path.read_bytes(), f"Stale artifact {original}"
            print("Rebuild matches bundled files.")
    else:
        build()
        verify()
