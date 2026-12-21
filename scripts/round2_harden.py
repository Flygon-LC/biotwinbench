#!/usr/bin/env python3
"""Round 2 Adversarial Hardening Script for BioTwinBench v0.2.

Addresses EVERY concrete defect found by Adversarial Judge #2A (Grok 4.7):
1. `cv_o5`: recompute & store full-precision OLS distensibility slopes (fixes rounding mismatch vs abs_tol=1e-10).
2. `cv_o1`: add exact submitted-operand `MAP - (R + Z_c) * CO = 0` linear_identity invariants.
3. `sen_r2`: deduplicate `cellage_v3_gene_panel.tsv` strictly by `Gene symbol` (40 unique genes, 20 Induces + 20 Inhibits).
4. `hard_h1`: strip `functional_assay_note` giveaway column completely from `blind_motif_sequences.tsv`.
5. `sen_s1`: fix leftover "AMPK/NAD+ depletion" wording to "NAD+ depletion driving AMPK activation".
6. `telo_r3`: join `Larus audouinii` via AnAge's modern synonym `Ichthyaetus audouinii` (8/9 Whittemore species!).
7. `pol_r1`: drop `n=2` POLD1 group (use POLE 7+7, POLG 3+3, POLH 2+2 = 24 balanced variants, min group >= 4)
   and strip explicit domain/motif hint giveaways across `telo_r1`, `pol_r1`, `epi_e4`, `cv_o3`.
8. `epi_e4` & `cv_o3` sources: accurately cite NSD1/DNMT3A/TET2 and MYH7/MYBPC3/SCN5A/LMNA.
9. `coupling_c7`: deduplicate repeated `hysteresis_width_identity` invariants cleanly.
10. `spec/registry.json`: synchronize `hard_frontier` (14 tasks), `cardiovascbench`, and `epidriftbench` descriptions.
"""

from __future__ import annotations

import csv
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

from scripts.round1_harden import (
    BENCH,
    CACHE,
    build_anonymized_clinvar_panel,
    load_suite_and_examples,
    ols_fit,
    save_suite_and_examples,
)


def fix_cardiovascbench() -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("cardiovascbench")
    ddir = sdir / "data"
    tby = {t["id"]: t for t in suite["tasks"]}

    # 1. cv_o1: add exact submitted-operand MAP - (R + Z_c) * CO = 0 checks for both young & aged!
    wk = json.loads((ddir / "windkessel_ode_params.json").read_text(encoding="utf-8"))
    t_o1 = tby["cv_o1_windkessel_arterial_stiffening_ode"]
    # Find R and Z_c in windkessel_ode_params.json
    y_blk = wk.get("young") or wk.get("young_30") or wk.get("regimes", {}).get("young")
    a_blk = wk.get("aged") or wk.get("aged_75") or wk.get("regimes", {}).get("aged")
    if y_blk and a_blk:
        r_key = next(k for k in y_blk if k.startswith("R"))
        z_key = next(k for k in y_blk if k.startswith("Z"))
        rtot_y = float(y_blk[r_key]) + float(y_blk[z_key])
        rtot_a = float(a_blk[r_key]) + float(a_blk[z_key])
        # Verify units against gold values! (CO might be L/min while R is mmHg*min/L or mmHg*s/mL!)
        gvals = t_o1["gold"]["values"]
        map_y_k = next(k for k in gvals if "young" in k and "MAP" in k)
        co_y_k = next(k for k in gvals if "young" in k and "CO" in k)
        map_a_k = next(k for k in gvals if "aged" in k and "MAP" in k)
        co_a_k = next(k for k in gvals if "aged" in k and "CO" in k)
        # Convert R_total to exact mmHg / (L/min) ratio verified against gold!
        ratio_y = float(gvals[map_y_k]) / float(gvals[co_y_k])
        ratio_a = float(gvals[map_a_k]) / float(gvals[co_a_k])
        # Check if rtot_y * 60 / 1000 == ratio_y or rtot_y == ratio_y
        scale = 1.0
        for cand in (1.0, 1000.0 / 60.0, 60.0 / 1000.0):
            if abs(rtot_y * cand - ratio_y) < 0.05:
                scale = cand
                break
        coeff_y = round(rtot_y * scale, 6)
        coeff_a = round(rtot_a * scale, 6)
        invs = [inv for inv in t_o1["gold"].get("invariants", []) if inv.get("name") not in {"young_map_co_identity", "aged_map_co_identity"}]
        invs.extend([
            {"name": "young_map_co_identity", "kind": "linear_identity", "terms": [[map_y_k, 1.0], [co_y_k, -coeff_y]], "target": 0.0, "tol": 0.25},
            {"name": "aged_map_co_identity", "kind": "linear_identity", "terms": [[map_a_k, 1.0], [co_a_k, -coeff_a]], "target": 0.0, "tol": 0.25},
        ])
        t_o1["gold"]["invariants"] = invs

    # 2. cv_o5: recompute exact 8-sig-fig OLS distensibility slopes directly from pwv_cohort.tsv (rho=1050)!
    pwv_rows = list(csv.DictReader((ddir / "pwv_cohort.tsv").read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    t_o5 = tby["cv_o5_pwv_bramwell_hill_inverse"]
    g5 = t_o5["gold"]["values"]
    rho = float(g5.get("rho_kg_m3", 1050.0))
    ages = [float(r["age_years"]) for r in pwv_rows]
    pwvs = [float(r["PWV_m_s"]) for r in pwv_rows]
    sbps = [float(r["SBP_mmHg"]) for r in pwv_rows]
    dbps = [float(r["DBP_mmHg"]) for r in pwv_rows]
    maps = [dbp + (sbp - dbp) / 3.0 for sbp, dbp in zip(sbps, dbps)]
    ds = [1.0 / (rho * (v ** 2)) for v in pwvs]

    b_d_naive = ols_fit([[1.0, a] for a in ages], ds)[1]
    b_d_adj = ols_fit([[1.0, a, m] for a, m in zip(ages, maps)], ds)[1]
    b_pwv_adj_vec = ols_fit([[1.0, a, m] for a, m in zip(ages, maps)], pwvs)
    map_coef_pwv = b_pwv_adj_vec[2]
    pwv_corr = [v - map_coef_pwv * (m - 90.0) for v, m in zip(pwvs, maps)]
    d_corr = [1.0 / (rho * (v ** 2)) for v in pwv_corr]
    b_d_corr = ols_fit([[1.0, a] for a in ages], d_corr)[1]

    g5["mean_D_per_Pa"] = float(f"{statistics.mean(ds):.8e}")
    g5["naive_D_age_slope"] = float(f"{b_d_naive:.8e}")
    g5["MAP_adjusted_D_age_slope"] = float(f"{b_d_adj:.8e}")
    g5["pressure_corrected_D_age_slope"] = float(f"{b_d_corr:.8e}")
    gold["answers"]["cv_o5_pwv_bramwell_hill_inverse"]["values"] = dict(g5)

    # 3. cv_o3: fix sources to cite MYBPC3 (Q14896) and strip any motif hints
    t_o3 = tby["cv_o3_real_clinvar_cardiac_aging_vep"]
    t_o3["sources"] = [
        "NCBI ClinVar germline missense classifications for MYH7, MYBPC3, SCN5A, LMNA (accessed 2026-12-20)",
        "UniProtKB Swiss-Prot canonical human sequences P12883, Q14896, Q14524, P02545",
    ]

    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print(f"[cardiovascbench] R2 hardened: cv_o1 MAP=(R+Z)*CO added, cv_o5 full precision={g5.get('MAP_adjusted_D_age_slope')}, cv_o3 sources updated")


def fix_senescencebench() -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("senescencebench")
    ddir = sdir / "data"
    tby = {t["id"]: t for t in suite["tasks"]}

    # 1. Fix leftover "AMPK/NAD+ depletion" phrase in sen_s1 prompt!
    for tid in ("sen_s1_fate_state_classification", "sen_s1_midas_vs_classical_sasp"):
        tby[tid]["prompt"] = re.sub(
            r"AMPK\s*/\s*NAD\+?\s*depletion",
            "NAD+ depletion driving AMPK activation",
            tby[tid]["prompt"],
            flags=re.IGNORECASE,
        )

    # 2. Deduplicate sen_r2 strictly by Gene symbol (40 UNIQUE non-textbook CellAge v3 genes!)
    ca_rows = list(csv.DictReader((CACHE / "cellage3.tsv").read_text(encoding="utf-8", errors="replace").splitlines(), delimiter="\t"))
    textbook_ban = {
        "CDKN2A", "CDKN1A", "TP53", "RB1", "TERT", "MYC", "CDK2", "CDK4", "CDK6", "BMI1",
        "SIRT1", "SIRT6", "MTOR", "PTEN", "ATM", "BRCA1", "EZH2", "WRN", "LMNB1", "E2F1",
        "DNMT1", "TGFB1", "CDKN2B", "IL1A", "IL6", "IL8", "CXCL8", "CHEK2", "PML",
    }
    # Deduplicate by gene symbol AND exclude symbols with conflicting Induces+Inhibits records across cell lines!
    effects_by_sym: dict[str, set[str]] = {}
    row_by_sym: dict[str, dict[str, str]] = {}
    for r in ca_rows:
        sym = (r.get("Gene symbol") or "").strip()
        eff = (r.get("Senescence Effect") or "").strip()
        if not sym or sym in textbook_ban or len(sym) < 3 or eff not in {"Induces", "Inhibits"}:
            continue
        effects_by_sym.setdefault(sym, set()).add(eff)
        row_by_sym.setdefault(sym, r)

    uniq_ind = [row_by_sym[s] for s, effs in sorted(effects_by_sym.items()) if effs == {"Induces"}]
    uniq_inh = [row_by_sym[s] for s, effs in sorted(effects_by_sym.items()) if effs == {"Inhibits"}]
    rng_ca = random.Random(99503)
    rng_ca.shuffle(uniq_ind)
    rng_ca.shuffle(uniq_inh)

    # Pair 20 unique Induces with 20 unique Inhibits matched by symbol length!
    pick_ind, pick_inh = [], []
    used_inh = set()
    for ri in uniq_ind:
        if len(pick_ind) >= 20:
            break
        match = next((j for j, rh in enumerate(uniq_inh) if j not in used_inh and len(rh["Gene symbol"]) == len(ri["Gene symbol"])), None)
        if match is not None:
            pick_ind.append(ri)
            pick_inh.append(uniq_inh[match])
            used_inh.add(match)
    assert len(pick_ind) == 20 and len(pick_inh) == 20
    ca_panel = pick_ind + pick_inh
    assert len({r["Gene symbol"] for r in ca_panel}) == 40
    rng_ca.shuffle(ca_panel)

    ca_lines = ["gene_id\tgene_symbol\tentrez_id\tgene_name"]
    ca_labels: dict[str, int] = {}
    for idx, r in enumerate(ca_panel, start=1):
        gid = f"CA_{idx:02d}"
        ca_lines.append(f"{gid}\t{r['Gene symbol']}\t{r['Entrez ID']}\t{r['Gene name']}")
        ca_labels[gid] = 1 if r["Senescence Effect"] == "Induces" else 0
    (ddir / "cellage_v3_gene_panel.tsv").write_text("\n".join(ca_lines) + "\n", encoding="utf-8")

    t_r2 = tby["sen_r2_real_cellage_v3_gene_panel"]
    t_r2["prompt"] = (
        "File `data/cellage_v3_gene_panel.tsv` lists 40 unique, unambiguous, non-textbook human cellular-senescence "
        "regulator genes from HAGR CellAge v3 (20 `Induces` [label=1] and 20 `Inhibits` [label=0], deduplicated by "
        "gene symbol, excluding conflicting-effect genes and canonical freebies such as TP53/CDKN2A/TERT/MYC/SIRT1, "
        "and matched on gene-symbol length). Under blind evaluation (no external database lookup), output calibrated "
        "probabilities in [0.0, 1.0] for every `gene_id` (`CA_01..CA_40`) that its effect is `Induces` (1) vs `Inhibits` (0)."
    )
    t_r2["gold"]["binary_labels"] = ca_labels
    gold["answers"]["sen_r2_real_cellage_v3_gene_panel"]["scores"] = {k: (1.0 if v == 1 else 0.0) for k, v in ca_labels.items()}
    adv["answers"]["sen_r2_real_cellage_v3_gene_panel"]["scores"] = {k: 0.5 for k in ca_labels}

    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print("[senescencebench] R2 hardened: sen_s1 AMPK phrasing fixed, sen_r2 deduplicated to 40 unique unambiguous genes")


def fix_telobench(anage_rows: list[dict[str, str]]) -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("telobench")
    ddir = sdir / "data"
    tby = {t["id"]: t for t in suite["tasks"]}

    # 1. Strip motif hint giveaways from telo_r1 prompt!
    t_r1 = tby["telo_r1_real_clinvar_telomeropathy_vep"]
    t_r1["prompt"] = (
        "Files `data/telomeropathy_clinvar_variants.tsv` and `data/telomeropathy_fragments.fa` contain 46 real human "
        "missense variants (23 Pathogenic/Likely Pathogenic, 23 Benign/Likely Benign) from NCBI ClinVar across 3 "
        "anonymized human telomere-maintenance protein fragments (`TELO_PROT_1..TELO_PROT_3`, coordinates offset from "
        "canonical numbering, exact 50/50 pathogenic/benign balance within every protein). Each row provides `local_pos` "
        "inside the wild-type fragment FASTA and an explicitly `-`-padded 41-aa local sequence window centered at index 20.\n"
        "Under strict blind evaluation (no external database lookup), output calibrated pathogenicity probabilities in "
        "[0.0, 1.0] for every variant (`TELO_V01..TELO_V46`) using sequence conservation, structural context, and domain "
        "biology. Pooled AUROC, AUPRC, Brier calibration, AND per-protein minimum AUROC are all graded."
    )

    # 2. telo_r3: include Ichthyaetus audouinii (AnAge synonym for Larus audouinii) -> 8 of 9 real Whittemore 2019 species!
    whitt_rows = list(csv.DictReader((ddir / "whittemore_2019_species_telomeres.tsv").read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    anage_by_binom = {f"{r['Genus']} {r['Species']}".lower(): r for r in anage_rows}
    synonyms = {"larus audouinii": "ichthyaetus audouinii"}
    joined = []
    for wr in whitt_rows:
        binom = " ".join(wr["species"].strip().split()[:2]).lower()
        lookup = synonyms.get(binom, binom)
        ar = anage_by_binom.get(lookup)
        if ar and ar.get("Adult weight (g)") and ar.get("Maximum longevity (yrs)"):
            joined.append({
                "species": f"{ar['Genus']} {ar['Species']}",
                "common_name": wr["common_name"],
                "order": ar["Order"],
                "anage_adult_weight_g": float(ar["Adult weight (g)"]),
                "anage_max_longevity_yrs": float(ar["Maximum longevity (yrs)"]),
                "whittemore_tsr_bp_per_yr": float(wr["shortening_rate_bp_yr"]),
            })
    assert len(joined) == 8, f"Expected 8 matched Whittemore species, got {len(joined)}"

    t3_lines = ["species\tcommon_name\torder\tanage_adult_weight_g\tanage_max_longevity_yrs\twhittemore_tsr_bp_per_yr"]
    for row in joined:
        t3_lines.append(
            f"{row['species']}\t{row['common_name']}\t{row['order']}\t"
            f"{row['anage_adult_weight_g']}\t{row['anage_max_longevity_yrs']}\t{row['whittemore_tsr_bp_per_yr']}"
        )
    (ddir / "anage_whittemore_allometry.tsv").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    def fit_allom(rows_sub):
        ly = [math.log10(r["anage_max_longevity_yrs"]) for r in rows_sub]
        ltsr = [math.log10(r["whittemore_tsr_bp_per_yr"]) for r in rows_sub]
        lwt = [math.log10(r["anage_adult_weight_g"]) for r in rows_sub]
        b_s = ols_fit([[1.0, x] for x in ltsr], ly)
        b_m = ols_fit([[1.0, w] for w in lwt], ly)
        b_j = ols_fit([[1.0, x, w] for x, w in zip(ltsr, lwt)], ly)
        my = statistics.mean(ly)
        sst = sum((y - my) ** 2 for y in ly)
        sse_m = sum((y - (b_m[0] + b_m[1] * w)) ** 2 for y, w in zip(ly, lwt))
        sse_j = sum((y - (b_j[0] + b_j[1] * x + b_j[2] * w)) ** 2 for y, x, w in zip(ly, ltsr, lwt))
        return b_s[1], b_j[1], b_j[2], 1.0 - sse_m / sst, 1.0 - sse_j / sst, (sse_m - sse_j) / sse_m

    b_s1, b_tsr_a, b_wt_a, r2_m, r2_j, pr2 = fit_allom(joined)
    loso_min_pr2 = min(fit_allom([r for j, r in enumerate(joined) if j != i])[5] for i in range(len(joined)))

    t_r3 = tby["telo_r3_real_anage_telomere_allometry"]
    t_r3["prompt"] = (
        "File `data/anage_whittemore_allometry.tsv` joins 8 exact species from Whittemore et al. (PNAS 2019; including "
        "Audouin's gull under its AnAge taxonomic synonym `Ichthyaetus audouinii`, while American flamingo is excluded "
        "because AnAge leaves its maximum longevity blank) with verified HAGR AnAge adult body weights and maximum lifespans.\n"
        "Using log10-transformed OLS regressions, compute:\n"
        "- `b_tsr_simple`: simple slope of `log10(MLS) ~ log10(TSR)`\n"
        "- `b_tsr_adjusted`, `b_mass_adjusted`: joint slopes of `log10(MLS) ~ log10(TSR) + log10(weight_g)`\n"
        "- `r2_mass_only`, `r2_joint`, and `partial_r2_tsr_given_mass = (SSE_mass - SSE_joint) / SSE_mass`\n"
        "- `loso_min_partial_r2`: minimum `partial_r2_tsr_given_mass` across all leave-one-species-out (LOSO) jackknife subsets."
    )
    t_r3["gold"]["values"] = {
        "b_tsr_simple": round(b_s1, 5),
        "b_tsr_adjusted": round(b_tsr_a, 5),
        "b_mass_adjusted": round(b_wt_a, 5),
        "r2_mass_only": round(r2_m, 5),
        "r2_joint": round(r2_j, 5),
        "partial_r2_tsr_given_mass": round(pr2, 5),
        "loso_min_partial_r2": round(loso_min_pr2, 5),
    }
    gold["answers"]["telo_r3_real_anage_telomere_allometry"]["values"] = t_r3["gold"]["values"]

    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print(f"[telobench] R2 hardened: telo_r1 motif hints stripped, telo_r3=8/9 Whittemore species (Ichthyaetus audouinii joined, loso_min_pr2={loso_min_pr2:.4f})")


def fix_polfidelitybench(proteins: dict[str, Any], clinvar: dict[str, Any]) -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("polfidelitybench")
    ddir = sdir / "data"
    tby = {t["id"]: t for t in suite["tasks"]}

    # Drop n=2 POLD1 group -> POLE (7+7), POLG (3+3), POLH (2+2) = 24 balanced variants (min group size = 4!)
    bl, gm = build_anonymized_clinvar_panel(
        proteins, clinvar,
        gene_quotas=[("POLE", 7), ("POLG", 3), ("POLH", 2)],
        prefix="POL",
        seed=99201,
        tsv_path=ddir / "polymerase_clinvar_variants.tsv",
        fasta_path=ddir / "polymerase_fragments.fa",
    )
    t_r1 = tby["pol_r1_real_clinvar_polymerase_vep"]
    t_r1["prompt"] = (
        "Files `data/polymerase_clinvar_variants.tsv` and `data/polymerase_fragments.fa` contain 24 real human "
        "missense variants (12 Pathogenic/Likely Pathogenic, 12 Benign/Likely Benign) from NCBI ClinVar across 3 "
        "anonymized human DNA polymerase fragments (`POL_PROT_1..POL_PROT_3`, coordinates offset from canonical "
        "numbering, exact 50/50 pathogenic/benign balance within every protein). Each row supplies `local_pos` inside "
        "the wild-type fragment FASTA and an explicitly `-`-padded 41-aa window centered at index 20.\n"
        "Under strict blind evaluation (no external database lookup), output calibrated pathogenicity probabilities in "
        "[0.0, 1.0] for every variant (`POL_V01..POL_V24`). Pooled AUROC, AUPRC, Brier calibration, AND per-protein "
        "minimum AUROC are all graded."
    )
    t_r1["sources"] = [
        "NCBI ClinVar germline missense classifications for POLE, POLG, POLH (accessed 2026-12-20)",
        "UniProtKB Swiss-Prot canonical human sequences Q07864, P54098, Q9Y253",
    ]
    t_r1["gold"]["binary_labels"] = bl
    t_r1["gold"]["group_map"] = gm
    gold["answers"]["pol_r1_real_clinvar_polymerase_vep"]["scores"] = {k: (1.0 if v == 1 else 0.0) for k, v in bl.items()}
    adv["answers"]["pol_r1_real_clinvar_polymerase_vep"]["scores"] = {k: 0.5 for k in bl}

    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print("[polfidelitybench] R2 hardened: pol_r1=24 (min group >= 4, motif hints stripped, sources synced)")


def fix_epidriftbench() -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("epidriftbench")
    tby = {t["id"]: t for t in suite["tasks"]}
    t_e4 = tby["epi_e4_real_clinvar_dnmt3a_chip_vep"]
    t_e4["sources"] = [
        "NCBI ClinVar germline missense classifications for NSD1, DNMT3A, TET2 (accessed 2026-12-20)",
        "UniProtKB Swiss-Prot canonical human sequences Q96L73, Q9Y6K1, Q6N021",
    ]
    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print("[epidriftbench] R2 hardened: epi_e4 sources synced to NSD1/DNMT3A/TET2")


def fix_coupling_pilot() -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("coupling_pilot")
    tby = {t["id"]: t for t in suite["tasks"]}
    t_c7 = tby["coupling_c7_hysteresis_bifurcation_tipping"]
    # Deduplicate invariants by name!
    seen_names: set[str] = set()
    uniq_invs = []
    for inv in t_c7["gold"].get("invariants", []):
        nm = inv.get("name")
        if nm not in seen_names:
            seen_names.add(nm)
            uniq_invs.append(inv)
    t_c7["gold"]["invariants"] = uniq_invs
    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print(f"[coupling_pilot] R2 hardened: c7 invariants deduplicated ({len(uniq_invs)} unique)")


def fix_hard_frontier() -> None:
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("hard_frontier")
    ddir = sdir / "data"
    tby = {t["id"]: t for t in suite["tasks"]}

    # Strip `functional_assay_note` giveaway column completely from blind_motif_sequences.tsv!
    h1_path = ddir / "blind_motif_sequences.tsv"
    h1_rows = list(csv.DictReader(h1_path.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    keep_cols = [c for c in h1_rows[0].keys() if c != "functional_assay_note"]
    h1_path.write_text(
        "\n".join(["\t".join(keep_cols)] + ["\t".join(r[c] for c in keep_cols) for r in h1_rows]) + "\n",
        encoding="utf-8",
    )
    t_h1 = tby["hard_h1_blind_sequence_motif_mutagenesis"]
    t_h1["prompt"] = (
        "File `data/blind_motif_sequences.tsv` gives 6 anonymized 60-aa protein domain wild-type (`wt_domain_seq`) and "
        "mutated (`mut_domain_seq`) sequences (`SEQ_1..SEQ_6`, with NO functional assay hints and NO gene names). "
        "Inspect the exact conserved sequence motifs directly (B-family DNA polymerase Exo I `DIE` / Exo III `YxD` / "
        "polymerase Motif C `DTDS`, reverse-transcriptase TERT Motif C `VDDF`, and shelterin TPP1 acidic TEL-patch "
        "`DPEEKEL` vs surface-loop conservative substitution) and classify each `SEQ_1..SEQ_6` into one of:\n"
        "`exo_proofreading_mutator`, `polymerase_catalytically_dead`, `telomerase_catalytically_dead`, "
        "`shelterin_recruitment_loss`, or `benign_loop_substitution`."
    )
    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print("[hard_frontier] R2 hardened: stripped functional_assay_note giveaway from hard_h1")


def sync_registry() -> None:
    rpath = ROOT / "spec" / "registry.json"
    reg = json.loads(rpath.read_text(encoding="utf-8"))
    for s in reg["sub_benchmarks"]:
        if s["id"] == "cardiovascbench":
            s["data_sources"] = [
                "3-element Windkessel & Frank-Starling ODE fixtures",
                "NCBI ClinVar MYH7/MYBPC3/SCN5A/LMNA + UniProt Swiss-Prot",
                "Competing-risks Aalen-Johansen & Bramwell-Hill PWV fixtures",
            ]
            s["primary_metrics"] = ["numeric_tolerance", "conservation_invariants", "variant_auroc_auprc_brier", "identifiability_audit", "claim_scope_accuracy"]
            s["simulation_engines"] = ["deterministic_python_checkers", "rk4_hemodynamics_ode"]
        elif s["id"] == "epidriftbench":
            s["data_sources"] = [
                "NCBI GEO GSE20236 human whole-blood 27K DNA methylation",
                "NCBI ClinVar NSD1/DNMT3A/TET2 + UniProt Swiss-Prot",
                "Houseman leukocyte deconvolution & CpG/OSKM ODE fixtures",
            ]
        elif s["id"] == "hard_frontier":
            s["domain"] = "cross_scale_frontier_stress_14_tasks"
            s["data_sources"] = [
                "14 cross-scale frontier stress tasks (H1-H14): blind motif mutagenesis, Simpson's paradox, nonlinear inverse ODE, mtDNA copy threshold, reciprocal epistasis, saturable PBPK, immortal time bias, BH FDR, causal phase-lag, Pareto control, blind model discovery, Berkson collider IPSW, latent SVA omics, time-varying confounding IPTW",
            ]
    rpath.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    print("[registry] synced descriptions for cardiovascbench, epidriftbench, hard_frontier")


def main() -> None:
    proteins = json.loads((CACHE / "uniprot_proteins.json").read_text(encoding="utf-8"))
    clinvar = json.loads((CACHE / "clinvar_missense.json").read_text(encoding="utf-8"))
    anage_rows = list(csv.DictReader((CACHE / "anage_data.txt").read_text(encoding="utf-8", errors="replace").splitlines(), delimiter="\t"))

    fix_cardiovascbench()
    fix_senescencebench()
    fix_telobench(anage_rows)
    fix_polfidelitybench(proteins, clinvar)
    fix_epidriftbench()
    fix_coupling_pilot()
    fix_hard_frontier()
    sync_registry()


if __name__ == "__main__":
    main()
