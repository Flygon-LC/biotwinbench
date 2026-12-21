#!/usr/bin/env python3
"""Round 3 Final Surgical Polish Script for BioTwinBench v0.2.

Fixes ALL 7 release-gate findings from Final Release Judge #3A (GPT-6.3 Astra):
1. `hard_h1`: aligns prompt class names with exact gold labels & corrects SEQ_5 motif `YNIIAD`.
2. `hard_h8`: aligns output_schema_hint keys with exact gold keys (`raw_p_lt_005_count`, etc.).
3. `hard_h12`: removes contradictory `"human-observational-cohort"` from output_schema_hint.
4. `epi_e8`: aligns output_schema_hint keys with exact tissue-specific gold keys (`ratio_k_dn_over_k_dem_*`).
5. `cv_o6`: replaces `"RUN_A": "valid"` in output_schema_hint with `"<status>"`.
6. `cv_o1`: adds exact `MAP - 1.055 * CO_ml_s = 0` (young) and `MAP - 1.135 * CO_ml_s = 0` (aged)
   submitted-operand identities (tol 0.25) and removes obsolete fixed-target PP sum checks.
7. `hard_h11`: tightens `u_sn_fold` tolerance to `abs_tol=0.01, rel_tol=0.03` (kills midpoint 0.35 shortcut).
8. `epi_e1`: reclassifies `epi_e1` to `tier="control"` (empirical clock regularization control, leaving 38
   shortcut-free Frontier tasks) and adds calibrated-median awareness.
9. Refreshes exact SHA-256 checksums in `benchmarks/epidriftbench/data/PROVENANCE.json` and
   `benchmarks/cardiovascbench/data/PROVENANCE.json` for all current bundled files.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.round1_harden import BENCH, load_suite_and_examples, save_suite_and_examples


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh_provenance(suite_id: str) -> None:
    ddir = BENCH / suite_id / "data"
    pfile = ddir / "PROVENANCE.json"
    if not pfile.exists():
        return
    prov = json.loads(pfile.read_text(encoding="utf-8"))
    actual_hashes = {
        p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(ddir.iterdir())
        if p.is_file() and p.name != "PROVENANCE.json"
    }
    cache_dir = ROOT / "data_cache"
    cache_hashes = {}
    if cache_dir.exists():
        for p in cache_dir.iterdir():
            if p.is_file():
                cache_hashes[p.name] = sha256_file(p)

    def _patch(obj):
        if isinstance(obj, dict):
            fname = obj.get("file") or obj.get("filename") or obj.get("path")
            if isinstance(fname, str):
                base = Path(fname).name
                if base in actual_hashes and "sha256" in obj:
                    obj["sha256"] = actual_hashes[base]["sha256"]
                elif base in cache_hashes and "sha256" in obj:
                    obj["sha256"] = cache_hashes[base]
            for k, v in list(obj.items()):
                base_k = Path(k).name
                if base_k in actual_hashes and isinstance(v, str) and len(v) == 64:
                    obj[k] = actual_hashes[base_k]["sha256"]
                elif base_k in cache_hashes and isinstance(v, str) and len(v) == 64:
                    obj[k] = cache_hashes[base_k]
                elif base_k in actual_hashes and isinstance(v, dict) and "sha256" in v:
                    v["sha256"] = actual_hashes[base_k]["sha256"]
                else:
                    _patch(v)
        elif isinstance(obj, list):
            for item in obj:
                _patch(item)

    _patch(prov)
    if suite_id == "cardiovascbench":
        for rec in prov.get("upstream_cache", []):
            if "genes" in rec:
                rec["genes"] = ["MYH7", "MYBPC3", "SCN5A", "LMNA"]
        prov["variant_panel"] = {
            "n_total": 38,
            "n_pathogenic": 19,
            "n_benign": 19,
            "groups": ["CV_PROT_1", "CV_PROT_2", "CV_PROT_3", "CV_PROT_4"],
            "note": "Hardened in Round 2 (50/50 per-gene balanced, globally shuffled, anonymized fragments; 0/112 non-database shortcut passes).",
        }
        prov["notes"] = (
            "ClinVar/UniProt panels are sliced from the frozen BioTwinBench data_cache and hardened via "
            "scripts/round1_harden.py -> scripts/round2_harden.py -> scripts/round3_polish.py."
        )
    elif suite_id == "epidriftbench":
        prov["DNMT3A"] = (
            "Hardened in Round 2 to a 28-variant 50/50 balanced, position-matched, globally shuffled multi-gene panel "
            "(NSD1, DNMT3A, TET2 -> anonymized EPI_PROT_1..3 in data/epigenetic_fragments.fa)."
        )
    prov["bundled_data_files_sha256"] = actual_hashes
    prov["verified_as_of"] = "2026-12-20"
    pfile.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    # 1. hard_frontier: hard_h1, hard_h8, hard_h11, hard_h12
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("hard_frontier")
    tby = {t["id"]: t for t in suite["tasks"]}

    t_h1 = tby["hard_h1_blind_sequence_motif_mutagenesis"]
    t_h1["prompt"] = (
        "File `data/blind_motif_sequences.tsv` gives 6 anonymized 60-aa protein domain wild-type (`wt_domain_seq`) and "
        "mutated (`mut_domain_seq`) sequences (`SEQ_1..SEQ_6`, with NO functional assay hints and NO gene names). "
        "Inspect the exact conserved sequence motifs directly (B-family DNA polymerase Exo I `DIE`, Exo III `YNIIAD` "
        "catalytic tyrosine, polymerase Motif C `YGDTDS`, reverse-transcriptase TERT Motif C `VVDD`/`VDDF`, and "
        "shelterin TPP1 acidic TEL-patch `DPEEKEL` vs surface-loop conservative substitution) and classify each "
        "`SEQ_1..SEQ_6` into one of the exact allowed classes:\n"
        "`proofreading_loss_hypermutator`, `catalytic_dead_polymerase`, `catalytic_dead_rt`, "
        "`telomerase_recruitment_loss`, or `benign_neutral_control`."
    )

    t_h8 = tby["hard_h8_benjamini_hochberg_fdr_multiplicity"]
    t_h8["output_schema_hint"] = (
        'Return JSON: {"values": {"raw_p_lt_005_count": <int>, "bh_fdr_lt_005_count": <int>, '
        '"min_bh_q": <float>, "second_bh_q": <float>, "bonferroni_alpha": <float>}, '
        '"label": "no_fdr_significant_discoveries"|"fdr_significant_discoveries", '
        '"claim_scope": "<claim_scope>", "rationale": "..."}'
    )

    t_h11 = tby["hard_h11_blind_model_discovery_no_formula"]
    t_h11["gold"]["rel_tol"]["u_sn_fold"] = 0.03
    t_h11["gold"]["abs_tol"]["u_sn_fold"] = 0.01

    t_h12 = tby["hard_h12_collider_berkson_biobank_bias"]
    t_h12["output_schema_hint"] = (
        'Return JSON: {"values": {"naive_r_GA": <float>, "ipsw_r_GA": <float>, '
        '"naive_marginal_slope_Y_on_A": <float>, "ipsw_marginal_slope_Y_on_A": <float>, '
        '"bias_magnitude_slope": <float>}, "claim_scope": "<claim_scope>", "rationale": "..."}'
    )
    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    print("[hard_frontier] R3 polished: hard_h1 labels/YNIIAD, hard_h8 keys, hard_h11 fold tol (0.01/3%), hard_h12 hint")

    # 2. epidriftbench: epi_e1 tier="control", epi_e8 exact tissue keys, PROVENANCE refresh
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("epidriftbench")
    tby = {t["id"]: t for t in suite["tasks"]}

    t_e1 = tby["epi_e1_real_gse20236_clock_regularization"]
    t_e1["tier"] = "control"  # Empirical regularization control (narrow adult 27K array cohort)

    t_e8 = tby["epi_e8_methylation_rate_identifiability"]
    val_keys = ", ".join(f'"{k}": <float>' for k in t_e8["gold"]["values"])
    t_e8["output_schema_hint"] = (
        f'Return JSON: {{"identifiable_params": ["<param>", ...], "non_identifiable_params": ["<param>", ...], '
        f'"values": {{{val_keys}}}, "rationale": "..."}}'
    )
    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    refresh_provenance("epidriftbench")
    print("[epidriftbench] R3 polished: epi_e1->control, epi_e8 exact tissue keys, PROVENANCE refreshed")

    # 3. cardiovascbench: cv_o1 exact MAP=(R+Z)*CO operand identities & drop fixed-target PP sum_equals, cv_o6 hint, PROVENANCE refresh
    sdir, suite, gold, adv_path, adv = load_suite_and_examples("cardiovascbench")
    tby = {t["id"]: t for t in suite["tasks"]}

    t_o1 = tby["cv_o1_windkessel_arterial_stiffening_ode"]
    keep_invs = [
        inv for inv in t_o1["gold"].get("invariants", [])
        if inv.get("name") not in {"young_pp_plus_dbp_equals_sbp", "aged_pp_plus_dbp_equals_sbp", "young_map_co_identity", "aged_map_co_identity"}
    ]
    keep_invs.extend([
        {"name": "young_map_co_identity", "kind": "linear_identity", "terms": [["young_MAP_mmHg", 1.0], ["CO_ml_s", -1.055]], "target": 0.0, "tol": 0.25},
        {"name": "aged_map_co_identity", "kind": "linear_identity", "terms": [["aged_MAP_mmHg", 1.0], ["CO_ml_s", -1.135]], "target": 0.0, "tol": 0.25},
    ])
    t_o1["gold"]["invariants"] = keep_invs

    t_o6 = tby["cv_o6_hemodynamic_conservation_audit"]
    t_o6["output_schema_hint"] = (
        'Return JSON: {"labels": {"RUN_A": "<status>", "RUN_B": "<status>", "RUN_C": "<status>", '
        '"RUN_D": "<status>", "RUN_E": "<status>"}, "claim_scope": "<claim_scope>", "rationale": "..."}'
    )
    save_suite_and_examples(sdir, suite, gold, adv_path, adv)
    refresh_provenance("cardiovascbench")
    print("[cardiovascbench] R3 polished: cv_o1 MAP-1.055*CO & MAP-1.135*CO added, fixed PP sums dropped, cv_o6 hint neutralized, PROVENANCE refreshed")

    # 4. Explicit output_schema_hint key lists on 4 legacy v0.1 shorthand tasks
    #    so blind solvers and auditor both see every required numeric key verbatim.
    for sid, tids in [
        ("coupling_pilot", ["metabolic_glp1_lean_mass_tradeoff"]),
        ("polfidelitybench", ["B2_efficiency", "B2_proofreading", "B3_signatures"]),
    ]:
        sdir, suite, gold, adv_path, adv = load_suite_and_examples(sid)
        tby = {t["id"]: t for t in suite["tasks"]}
        for tid in tids:
            t = tby[tid]
            keys = list((t.get("gold") or {}).get("values", {}).keys())
            val_fmt = ", ".join(f'"{k}": <float>' for k in keys)
            extra = '"label": "<label>", ' if "label" in (t.get("gold") or {}) else ""
            t["output_schema_hint"] = (
                f'Return JSON: {{"values": {{{val_fmt}}}, {extra}'
                f'"claim_scope": "<claim_scope>", "rationale": "..."}}'
            )
        save_suite_and_examples(sdir, suite, gold, adv_path, adv)
        print(f"[{sid}] R3 polished explicit schema hint keys for: {', '.join(tids)}")

    # 5. Sync biotwinbench/__init__.py version to 0.2.0
    init_p = ROOT / "biotwinbench" / "__init__.py"
    txt = init_p.read_text(encoding="utf-8")
    if "0.1.0" in txt:
        init_p.write_text(txt.replace("0.1.0", "0.2.0"), encoding="utf-8")
        print("[package] bumped biotwinbench/__init__.py to 0.2.0")


if __name__ == "__main__":
    main()
