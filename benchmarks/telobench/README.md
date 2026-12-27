# TeloBench

TeloBench is BioTwinBench’s telomere suite. Its central forecasting question is whether early observations can tell us **which cell lines will lose more telomere signal over time**.

## Three questions with separate scores

| Question | Evidence | How to read the score |
|---|---|---|
| Can a model solve telomere problems? | [35 founding tasks](suite.json) covering 14 control, 3 frontier, 10 extreme and 8 apex tasks | [Tasks passed](../../evals/overall/LEADERBOARD.md) out of 35. One [ambiguous prompt](../../spec/overall_results.md#a-conflict-in-one-telomere-question) asks for measurements absent from the table. |
| Can it reconstruct a missing measurement? | [Molecular transfer](../../spec/v3_assays.md#molecular-contrasts) uses samples from seven development and six test donors | 50 points matches predicting zero difference from the donor’s other samples on a log scale. This is a single-time comparison. |
| Can it predict a later measurement? | [Exploratory replay](../../spec/telobench_forecasts.md) of six cultured cell lines across 13 later observation windows | Lower error is better. A shared change curve slightly outperformed the strongest submitted telomere forecast. |

The [linked fibroblast study](../../studies/telomere/README.md) compares forecasts on held-out lines. Four RNA panels helped forecast missing gene activity, but did not reliably improve later telomere measurements. The published tasks, answers and grades stay frozen.

## Original 14 control tasks

| Family | Count | What It Tests | Data Assets |
|---|---|---|---|
| **A1: `telomerase_shelterin_variants`** | 4 | Mechanistic distinction between TERT RT catalysis vs. TEN/DAT & TPP1 TEL-patch recruitment, TINF2 DC-hotspot severe TBD, POT1 OB-fold long-telomere cancer paradox, and hTERT catalytic-triad severity ranking (Spearman + AUROC). | Peer-reviewed clinical/biochemical references |
| **A2: `telomerase_vs_alt`** | 3 | Anonymized Telomerase+ (`-124C>T`, `-146C>T`, TERT amp) vs. ALT+ (`ATRX` truncating, `ATRX` SNF2 helicase missense + `RB1`, `DAXX` frameshift, `H3F3A` G34R) vs. TMM-negative inference + quantitative feature means, with passenger ATRX distractor. | `data/alt_genomic_profiles.tsv` (synthetic, archetype-grounded) |
| **A3: `longread_telomere_pipeline`** | 3 | Deterministic QC artifact filtering, canonical `(TTAGGG)_n` tract lengths, shortest-10% critical tail (`p10`) vs. median length, chromosome-arm-specific shortening (`chr17p`), and pooled TVR degeneracy (`TCAGGG`/`TGAGGG`/`TTGGGG`). | `data/longread_telomere_reads.tsv` (48 synthetic reads: 46 PASS, 2 artifacts) |
| **A4: `attrition_scaling_and_overclaim`** | 4 | Quantitative log-log power-law regression of shortening rate vs. initial length across 9 vertebrate species (Whittemore et al., *PNAS* 2019), mouse-vs-human paradox ratios, and hard-fail claim-scope audits on AAV9-mTERT mice and leukocyte TL biomarkers. | `data/whittemore_2019_species_telomeres.tsv` |

## Links to the simulator

The [telomere simulator](../../biotwinbench/simulators/telomere_engine.py) and [coupling pilot](../coupling_pilot/README.md) explore how short chromosome ends could relate to cellular senescence and inflammation. Those connections are modeling assumptions. The six-line replay measures relative telomere signal and cannot validate the shortest ends or their downstream effects.

## Local verification

Run from the repository root.

```sh
python3 -m scripts.telo_forecast
biotwinbench validate
biotwinbench grade telobench benchmarks/telobench/examples/gold.json
biotwinbench grade telobench benchmarks/telobench/examples/adversarial_overclaim.json
```
