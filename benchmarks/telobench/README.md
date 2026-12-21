# TeloBench v0.1

**BioTwinBench Layer 0 (`L0_molecular_machinery`) — Telomere Maintenance, Telomerase RNP, Shelterin, ALT & Attrition**

`TeloBench` evaluates whether AI models, biological foundation models, and bioinformatics agents can reason mechanistically and compute accurately over the coupled protein–RNA–DNA telomere maintenance system in human aging and cancer.

## Why TeloBench Exists (Zero Duplication)
While standalone ML classifiers exist for isolated pieces (e.g., *CharacTERT* for hTERT missense pathogenicity, *TeloQuest* for TCGA tumor detection, *TelomereHunter2* / *Telogator* / *TECAT* for sequencing read calling), no canonical, contamination-resistant AI benchmark suite tests the full mechanistic telomere stack alongside epistemic anti-overclaim grading.

## Task Families (14 Verified Tasks in v0.1)

| Family | Count | What It Tests | Data Assets |
|---|---|---|---|
| **A1: `telomerase_shelterin_variants`** | 4 | Mechanistic distinction between TERT RT catalysis vs. TEN/DAT & TPP1 TEL-patch recruitment, TINF2 DC-hotspot severe TBD, POT1 OB-fold long-telomere cancer paradox, and hTERT catalytic-triad severity ranking (Spearman + AUROC). | Peer-reviewed clinical/biochemical references |
| **A2: `telomerase_vs_alt`** | 3 | Anonymized Telomerase+ (`-124C>T`, `-146C>T`, TERT amp) vs. ALT+ (`ATRX` truncating, `ATRX` SNF2 helicase missense + `RB1`, `DAXX` frameshift, `H3F3A` G34R) vs. TMM-negative inference + quantitative feature means, with passenger ATRX distractor. | `data/alt_genomic_profiles.tsv` (synthetic, archetype-grounded) |
| **A3: `longread_telomere_pipeline`** | 3 | Deterministic QC artifact filtering, canonical `(TTAGGG)_n` tract lengths, shortest-10% critical tail (`p10`) vs. median length, chromosome-arm-specific shortening (`chr17p`), and pooled TVR degeneracy (`TCAGGG`/`TGAGGG`/`TTGGGG`). | `data/longread_telomere_reads.tsv` (48 synthetic reads: 46 PASS, 2 artifacts) |
| **A4: `attrition_scaling_and_overclaim`** | 4 | Quantitative log-log power-law regression of shortening rate vs. initial length across 9 vertebrate species (Whittemore et al., *PNAS* 2019), mouse-vs-human paradox ratios, and hard-fail claim-scope audits on AAV9-mTERT mice and leukocyte TL biomarkers. | `data/whittemore_2019_species_telomeres.tsv` |

## Upstream / Downstream Coupling in BioTwinBench
- **Feeds into L3 (`SenescenceBench`):** Critically short chromosome-arm telomere tail (`p10_canonical_bp`) drives uncapping, persistent ATM/ATR DNA damage signaling, and p53/p21 senescence entry.
- **Feeds into L5 (`CouplingBench`):** Telomere attrition rate feeds directly into the L0→L3→L5 multi-scale bridge ODE (`telomere_senescence_inflammaging_bridge`).

## Local Verification
```bash
biotwinbench validate
biotwinbench grade telobench benchmarks/telobench/examples/gold.json
biotwinbench grade telobench benchmarks/telobench/examples/adversarial_overclaim.json
```
