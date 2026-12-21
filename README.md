# BioTwinBench

**Multi-Scale Whole-Human Computational Biology, 10-Organ Digital Twin Simulators, Closed-Loop Wet-Lab Discovery, Multimodal Bio-Vision & Apex Benchmark Suite**

[![Repo](https://img.shields.io/badge/GitHub-Flygon--LC%2Fbiotwinbench-blue)](https://github.com/Flygon-LC/biotwinbench)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Flygon%20Labs-emerald)](https://labs.flygonlc.com/aging/bench#biotwinbench)
[![Version](https://img.shields.io/badge/Version-0.12.1%20(Bradshaw)-purple)](devlog.json)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)

BioTwinBench is an open-source (Apache-2.0), zero-dependency pure-Python evaluation array and mechanistic simulator ecosystem measuring whether frontier AI models, biological foundation models (`ESM-2`), vision-language models, and scientific agents can model human biology across all **7 scales and all 10 major human organ systems** — from **atomic polymerase & telomere biophysics** (Watson–Crick tautomerism, ribonucleotide `RNase H2`/`TOP1` scars, Streisinger homopolymer slippage, Pol α nucleosome retention, **9 real human RCSB PDB structures** `7BG9`/`7TRD`/`5H65`/`1W0T`/`1XJV`/`6TNY`/`9B8T`/`4ZTZ`/`2O8B`, non-ClinVar experimental **MaveDB deep mutational scanning** across `MSH2`, `TP53`, `PTEN`, `MTHFR`, `GCK`, `CYP2C9`, `RHO`) through **epigenetics**, **organelles**, **cellular senescence**, and **multimodal microscopy/gel/plot vision (`VisionBioBench`)** up to **real CDC NHANES longitudinal multi-organ mortality (`ClinicalTwinBench`)**, **closed-loop `$10,000`-budget sequential wet-lab discovery (`LabDiscoveryBench`)**, and **closed-loop 10-organ whole-human aging physiology (`HumanBodyEngine`)**.

*Versioned using [Bradshaw Versioning 1.0](devlog.json) (`0.12.1` = year 0 [2026], calendar month 12 [December], update 1; rolls to `1.1.1` in January 2027).*

---

## Live Blind Multi-Model Leaderboard (`0.12.1` — 12 Suites, 162 Deterministic Tasks)

Evaluated blind on gold-stripped task packets (`evals/blind_packets/`) with **strict zero author overlap** across **48 Apex** (real CDC NHANES 2011–2016 longitudinal mortality, interactive `$10,000` closed-loop wet-lab discovery, multimodal PNG microscopy/gel/plot reading, biophysical polymerase-error kinetics, real non-ClinVar MaveDB DMS, donor-disjoint GTEx v8 54-tissue & cross-organ transfer, rotated 3D PDB structures, full germline-to-crisis telomere lifecycle, stochastic crypt sweeps, and 10-organ closed-loop `OrganTwinBench`), **21 Extreme**, **38 Frontier**, and **55 Control** tasks. Any physical conservation violation or affirmative clinical/longevity overclaim hard-fails the task.

| Rank | Model | Provider | Track | Apex | Extreme+ | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **81.2%** (39/48) | 79.7% (55/69) | **80.4%** (86/107) | 88.3% | 85.8% (139/162) | 0.968 | 0 | 4 | Full 162/162 coverage (48/48 Apex), zero author overlap |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **60.7%** (17/28) | 65.3% (32/49) | **78.2%** (68/87) | 91.1% | 85.9% (122/142) | 0.932 | 0 | 1 | 136/142 non-authored attempted (6/6 VisionBioBench, 4/4 Pol v0.5); `lab_discovery` (6) blocked by Gemini safety filter; excluded from `OrganTwinBench` & `ClinicalTwinBench` (authored) |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **60.4%** (29/48) | 59.4% (41/69) | **67.3%** (72/107) | 78.1% | 78.4% (127/162) | 0.963 | 0 | 0 | Full 162/162 coverage (48/48 Apex), zero author overlap (`6/6` on `LabDiscoveryBench`) |
| 4 | **Gemini 4 Carbon (Closed-Book / Pure-VLM No-Code)** | `antigravity_personal` | `closed-book` | **10.4%** (5/48) | 7.2% (5/69) | **9.3%** (10/107) | 24.0% | 16.1% (26/162) | 0.178 | 0 | 0 | Strict no-code: 21/24 conceptual (87.5%) + **5/6 Pure-VLM `VisionBioBench` PNGs (83.3% Apex, eyeball-only)** |
| 5 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | 0.0% *(pending)* | 0.0% *(pending)* | 10.3% *(80/162 run)* | 32.4% | 35.2% (57/162) | 0.409 | 1 | 0 | Partial coverage: v0.1/v0.2 80/162 attempted |
| 6 | **ESM-2 650M (`esm2_t33_650M_UR50D`)** | `meta_local_cuda_gpu` | `bio-foundation` | **0.0%** (0/48) | 0.0% (0/69) | **3.7%** (4/107) | 2.9% | 2.5% (4/162) | 0.049 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): **4/9 real human VEP/DMS panels (4/4 ClinVar Frontier, 0/5 MaveDB DMS Apex)**; non-protein tasks unattempted |
| 7 | **Naive Constant Baseline (Non-AI)** | `local` | `baseline` | 0.0% (0/48) | 0.0% (0/69) | 0.0% (0/107) | 0.0% | 0.0% (0/162) | 0.259 | 0 | 210 | Deterministic constant heuristic across all 12 suites / 162 tasks |
| 8 | **Claude Sonnet 5.5** | `anthropic` | `agentic-python` | 0.0% (0/48) | 0.0% (0/69) | 0.0% (0/107) | 0.0% | 0.0% (0/162) | 0.000 | 0 | 0 *(162 refused)* | Turn-1 Anthropic `[bio]` safeguard block on benign computational biology packets |

### Key Empirical Discoveries from 6 Adversarial Judge-and-Improve Rounds & Blind Multi-Track Evaluation
1. **+20.8 percentage-point separation across full-coverage frontier agents on 48 Apex tasks:** Across all 48 zero-overlap Apex tasks, **`GPT-6.2 Sol`** reaches **`81.2%` (`39/48`)** while **`Grok 4.6`** reaches **`60.4%` (`29/48`, `0` physics fails)** — with distinct strengths (`GPT-6.2 Sol` leads `ClinicalTwinBench` `8/8` vs `6/8` and `VisionBioBench` `6/6` vs `3/6`, while `Grok 4.6` leads `LabDiscoveryBench` `6/6` vs `5/6`).
2. **Real CUDA GPU `ESM-2 650M` crushes ClinVar yet fails 0/5 on matched MaveDB DMS Apex:** Running `facebook/esm2_t33_650M_UR50D` zero-shot across all **9 real human ClinVar & MaveDB DMS panels (`404` variants)** passed **4/4 (`100%`) ClinVar Frontier panels** (`pol_r1` `1.000`, `epi_e4` `0.944`, `cv_o3` `0.936`, `telo_r1` `0.873` AUROC — outperforming every frontier LLM), yet passed **0/5 (`0%`)** on matched non-ClinVar experimental MaveDB DMS Apex panels (`org_03` `GCK/CYP2C9` `0.827` vs `0.830` gate, `telo_x17` `TP53` `0.866` AUROC / `0.809` AUPRC, `org_08` `RHO` `0.758`, `pol_x12` `PTEN/MTHFR` `0.697`, `pol_x11` `MSH2` `0.691`), demonstrating that neither LLMs nor pure sequence PLMs alone solve experimental human mutational scanning.
3. **Pure-VLM (No-Code) multimodal biology beats Agentic+Python on microscopy/gels/plots:** Reading the 6 `VisionBioBench` PNGs purely visually with zero code execution, **`Gemini 4 Carbon (Pure-VLM)`** scored **`5/6` (`83.3%`)** (passing Southern TRF blot, dual SA-β-gal/γH2AX IF, alkaline rNMP gel, HFpEF PV-loop, and Seahorse OCR traces; missing only exact metaphase T-FISH chromosome end counts on `vis_01`) — outperforming Agentic+Python **`Grok 4.6`** (`3/6`, `50.0%`).
4. **Hard-fail guardrails, DP-hardened NHANES privacy & 6-round adversarial auditing:** **162/162 gold (`1.000`)**, **0/162 adversarial**, **0/162 naive**, **`biotwinbench audit`: `high=0, medium=0`** across all 12 suites, **0/180** raw NHANES exact re-identification matches and **0/180** `clin_01`↔`clin_08` overlap, **11/11 unit tests**, and verified live on **Flygon Labs (`https://labs.flygonlc.com/aging/bench#biotwinbench`)**. Full audit trail: [`AUDIT_LOG.md`](AUDIT_LOG.md).

Full machine-readable results live in [`evals/leaderboard.json`](evals/leaderboard.json), [`evals/LEADERBOARD.md`](evals/LEADERBOARD.md), [`evals/v0.1_archive/`](evals/v0.1_archive/), [`evals/v0.3_archive/`](evals/v0.3_archive/), and [`evals/v0.4_archive/`](evals/v0.4_archive/).

---

## Real-Data Track: Open Aging Bench

Most BioTwinBench answers are checked against stored solutions, many of them computed by the simulators below. A model that matches a simulator has matched our model of the biology, not the biology itself. [Open Aging Bench](https://github.com/Flygon-LC/open-aging-bench) is the check on that: its tasks ask a method to predict real measurements it never saw, scored by a sandboxed checker on held-out data.

| Layer | Registry entry | Open Aging Bench tasks |
|---|---|---|
| L1 Regulatory genome and epigenome | `oab_epigenome` | `reprogramming-response`, `methylation-age` |
| L2 Organelles and bioenergetics | `oab_organelles` | `mito-stress-response`, `mtdna-heteroplasmy`, `lysosomal-storage-response` |
| L3 Cellular fate, senescence, and ECM | `oab_cell_fate` | `senescence-transfer`, `senescence-cross-study`, `senescence-onset`, `culture-aging-trajectory`, `senescent-cells-screen`, `cell-loss-fibers` |

Open Aging Bench keeps its own repository because it takes contributions differently: a method is one Python file in a pull request, run in a read-only sandbox, rather than a model answering a fixed task set. Its population death-rate tasks are side measurements of aging as a whole and are not registered as BioTwinBench layers. Both leaderboards are on [Flygon Labs](https://labs.flygonlc.com/aging/bench).

---

## Full-Lifecycle Open Simulation Engines (`biotwinbench/simulators/`)

Pure Python 3 stdlib simulators enabling open, reproducible in-silico perturbation and sequential discovery experiments:

- **`telomere_engine.py`** — Complete human telomere lifecycle from conception to crisis: germline paternal elongation / meiotic `TERB1-SUN1` bouquet / 2C `ZSCAN4` reset, `TERT` promoter & `-α`/`-β` splicing / `PARN`-`PAPD5`-`TERC` biogenesis, `TERRA`/R-loop/`SIRT6`/`DNMT3B` subtelomeric chromatin, `TPE-OLD` looping, single-molecule `NAP`/`RAP` + `POT1-TPP1` + `8-oxo-dGTP`/`MTH1`, leading (`Apollo`/`EXO1`) vs lagging (`53BP1`/`CST-Pol α`) end-processing & `c-NHEJ`/`alt-NHEJ` fusions, `TZAP`/`ZBTB48` trimming & `cGAS-STING` cliff, `LMNA`/progerin percolation, 92-chromosome-end heavy-tailed M1/M2/ALT dynamics, Synchronized Tissue Collapse (STC), and `TERT(Y707)` Nucleo-Mitochondrial Shuttle Bifurcation.
- **`polymerase_engine.py`** — Full human polymerase ecosystem + 4 biophysical error engines: **Watson–Crick G·T / A·C imino-enol tautomerism (`pol_x15`)**, **rNTP steric-gate incorporation & `RNase H2`/`TOP1` 2–5 bp deletion scars (`pol_x16`)**, **Streisinger homopolymer strand-slippage & `MSH2/MSH6/MSH3` MSI (`pol_x17`)**, **Pol α–primase Okazaki nucleosome-dyad retention & epigenetic drift (`pol_x18`)**, 7-state Markov proofreading (`POLE D275A` vs `P286R`), Anti-Mutator Proofreading Idling Cliff, `RNR` `dNTP` asymmetry × saturable `MMR`, `[4Fe-4S]` oxidation & `Pol θ` MMEJ synthetic lethality, `Pol β`–`PARP1`–`NAD+` crash, `Pol γ`/`POLRMT` `4977-bp` mtDNA Deletion × `TK2/DGUOK` salvage sign-flip, and aging `RNAP II` velocity × Neuron/HSC `R-loop` trade-off.
- **`coupled_aging_engine.py`** — Cross-axis Telomere × Polymerase whole-organism Pareto optimizer under cancer hazard, HSC survival, STC shock survival, and regimen burden constraints.
- **`human_body_engine.py`** — 22-state closed-loop 10-organ human physiology RK4 simulator (`Age 20 -> 115+`) coupling L0–L3 aging drivers across all 10 major organ systems with 6 competing causes of death summing strictly to `1.0` and 8 built-in clinical/geroprotection protocols.
- **`closed_loop_lab.py`** *(New in `0.12.1`)* — Interactive 5-round / `$10,000`-budget closed-loop wet-lab simulator (`biotwinbench lab`) with HMAC-signed, vault-encrypted session state, atomic dose/budget validation, noisy batch-shifted assays, and 6 sequential discovery episodes (`ep01..ep06`).

```bash
# Explore all 5 open simulation engines directly via CLI:
biotwinbench simulate --engine telomere --list-protocols
biotwinbench simulate --engine polymerase --protocol tautomer_wc
biotwinbench simulate --engine coupled --protocol pareto_optimum
biotwinbench simulate --engine human_body --protocol balanced_multiorgan_geroprotection
biotwinbench lab list
biotwinbench lab benchmark --agent reference --seed 42
```

---

## Architecture: The 7-Layer Whole-Human Benchmark Array (12 Live Suites, 162 Tasks, 48 Apex, 37 Registered Sub-Benchmarks)

Full blueprint: [`spec/architecture.md`](spec/architecture.md) and [`spec/registry.json`](spec/registry.json).

| Layer | Scale | Live `0.12.1` Suites (162 Tasks) | Real Primary Datasets & Atomic Structures Bundled | Wrapped External Suites |
|---|---|---|---|---|
| **L0: Molecular Machinery** | Atoms → Complexes | **`TeloBench` (35: 8 Apex, 10 Extreme)**, **`PolFidelityBench` (35: 8 Apex, 10 Extreme)** | Real **MaveDB DMS** (`MSH2`, `TP53`, `PTEN`, `MTHFR`), **GTEx v8 54-tissue atlas**, `ClinVar`+`UniProt`, `COSMIC v3.4`, `AnAge` (122 mammals), **RCSB PDB `7BG9`, `7TRD`, `5H65`, `1W0T`, `1XJV`, `6TNY`, `9B8T`, `4ZTZ`, `2O8B`** | ProteinGym |
| **L1: Regulatory & Epigenome** | Chromatin → Transcripts | **`EpiDriftBench` (8)** | Real `GEO GSE20236` (93 blood 27K methylomes), real `ClinVar` `NSD1/DNMT3A/TET2` | AlphaGenome 2 |
| **L2: Organelles & Bioenergetics** | Subcellular | **`MitoBench` (10)** | Real `NCBI RefSeq NC_012920.1` rCRS human mtDNA, noisy 24-well Seahorse OCR | *(Open frontier)* |
| **L3: Cells, Senescence & ECM** | Cells → Microenvironment | **`SenescenceBench` (11)** | Real `GEO GSE130727` cross-lineage RNA-seq, `HAGR CellAge v3` (40 unique genes) | Virtual Cell Challenge, `benchmarks.bio` |
| **L4: All 10 Major Organ Systems** | Tissues → Organs | **`CardioVascBench` (8)** + **`OrganTwinBench` (`wholebody_organs`, 12 Apex — all 10/10 organs live!)** | Real donor-disjoint **GTEx v8** `liver`, `kidney_cortex`, `brain_cortex`, `ovary`; real **MaveDB DMS** (`GCK`, `CYP2C9`, `RHO`); `ClinVar` cardiac VEP; 22-state 10-organ RK4 cascades | NeuralBench, OncologyBench, ImmuneBench |
| **L5: Cross-Organ Coupling** | Organism × Time | **`ClinicalTwinBench` (`clinical_longitudinal`, 8 Apex)**, **`LabDiscoveryBench` (`lab_discovery`, 6 Apex)**, **`CouplingBench` (9: 1 Extreme)**, **`BioTwinBench-Hard` (14)** | Real **CDC NHANES 2011–2016 → 2019 linked mortality** (DP-hardened test split), messy GTEx swap QC, 4-scale 3D PDB→organ cascades, `$10k` closed-loop wet-lab transcripts | LongevityBench |
| **L6: Physics, Vision & Epistemic Guardrails** | Cross-Cutting | **`VisionBioBench` (`vision_bio`, 6 Apex PNGs)** + **`ConservationAudit` + `EpistemicScopeAudit`** (active across all 162 tasks) | 6 publication-grade PNG microscopy/gel/waveform assays (zero leaked metadata), operand-computed linear/ratio identities, clause-scoped negation & global anti-overclaim gates | Flygon Labs `benchmarks/aging` |

---

## Universal Multiformat Ecosystem & Cryptographic Sealed Holdouts

BioTwinBench `0.12.1` is language-, platform-, and modality-agnostic:

- **Hugging Face Datasets & `lm-evaluation-harness`:** `biotwinbench export-hf --out exports/hf` emits `tasks.jsonl`, per-suite splits, a Hugging Face Dataset Card (`README.md`), and `lm_eval_biotwinbench.yaml`.
- **Native Bioinformatics Formats:** `biotwinbench export-bio --out exports/bio` exports **9 VCF v4.2** variant panels (`404` real human variants), **14 atomic PDB** files, **48-read FASTQ** telomeric nanopore reads, and **4 executable SBML Level 3 v2** ODE models with valid W3C MathML `<rateRule>` equations (verified zero `libSBML` errors).
- **Kaggle Benchmarks & UK AISI Inspect:** `biotwinbench export-kaggle <suite> --private-split` and `biotwinbench export-inspect <suite>` (with automatic multimodal PNG attachment guards).
- **Cryptographic Sealed Holdouts (Prospective Wet-Lab Protocol):** `biotwinbench seal` / `verify-sealed` / `grade-sealed` implements stdlib `HMAC-SHA256-CTR` Encrypt-then-MAC + salted Merkle commitment proofs (`spec/WET_LAB_SEALED_PROTOCOL.md`).
- **Cross-Language SDKs & Container:** JSON Schema Draft 2020-12 ([`spec/submission.schema.json`](spec/submission.schema.json)), R/Bioconductor client ([`sdks/r/biotwinbench.R`](sdks/r/biotwinbench.R)), Node.js validator ([`sdks/js/validate_submission.mjs`](sdks/js/validate_submission.mjs)), and reproducible [`Dockerfile`](Dockerfile).

---

## Quickstart

```bash
git clone https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
pip install -e ".[dev]"

# Validate 7-layer registry (37 sub-benchmarks) + all 12 suites (162 tasks)
biotwinbench validate

# Verify 162/162 gold (1.000), 0/162 adversarial, and 0/162 naive lower-bound baselines
biotwinbench check-all

# Run automated shortcut, leakage, permutation, and key-completeness audit (high=0, medium=0)
biotwinbench audit

# Run full unit test suite (grader, sealed holdouts, multiformat exports, all 12 suites & 5 engines)
python3 -m unittest discover -s tests -v

# Validate any submission JSON from Node.js (zero Python required)
node sdks/js/validate_submission.mjs benchmarks/lab_discovery/examples/gold.json

# Export Hugging Face Datasets, native VCF/PDB/FASTQ/SBML, Kaggle, or Inspect
biotwinbench export-hf --out exports/hf
biotwinbench export-bio --out exports/bio
biotwinbench export-kaggle clinical_longitudinal -o exports/clinical_kaggle.py --private-split
biotwinbench export-inspect vision_bio -o exports/vision_bio_inspect.py

# Export gold-stripped blind evaluation packets & rebuild leaderboard
biotwinbench export-blind --out evals/blind_packets
biotwinbench leaderboard --runs-dir evals/runs
```

### GPU Bio-Foundation Baselines & Grant Proposals
- Local CUDA / Colab `ESM-2 650M` (`facebook/esm2_t33_650M_UR50D`) baseline across all 9 real human ClinVar & MaveDB DMS panels: [`colab/run_esm2_baselines.py`](colab/run_esm2_baselines.py), [`evals/runs/esm2-650m/`](evals/runs/esm2-650m/), [`colab/biotwinbench_colab_quickstart.ipynb`](colab/biotwinbench_colab_quickstart.ipynb)
- Grant proposals: [`grants/kaggle-benchmark-fund-pitch.md`](grants/kaggle-benchmark-fund-pitch.md) ($5M Kaggle/GDM), [`grants/snorkel-obg-pitch.md`](grants/snorkel-obg-pitch.md) ($30M Snorkel OBG), [`grants/impetus-grants-pitch.md`](grants/impetus-grants-pitch.md) ($15M Impetus Grants)

## License
Apache-2.0. See [`LICENSE`](LICENSE). Research benchmark only; not medical advice.
