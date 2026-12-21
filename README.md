# BioTwinBench

**Multi-Scale Whole-Human Computational Biology, 10-Organ Digital Twin Simulators & Apex Mechanistic Benchmark Suite**

[![Repo](https://img.shields.io/badge/GitHub-Flygon--LC%2Fbiotwinbench-blue)](https://github.com/Flygon-LC/biotwinbench)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Flygon%20Labs-emerald)](https://labs.flygonlc.com/aging/bench#biotwinbench)
[![Version](https://img.shields.io/badge/Version-0.4.0-purple)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)

BioTwinBench is an open-source (Apache-2.0), zero-dependency pure-Python evaluation array and mechanistic simulator ecosystem measuring whether AI models, biological foundation models, and scientific agents can model human biology across all **7 scales and all 10 major human organ systems** — from **molecular telomere & polymerase machinery** (**9 real human RCSB PDB structures** `7BG9`/`7TRD`/`5H65`/`1W0T`/`1XJV`/`6TNY`/`9B8T`/`4ZTZ`/`2O8B`, non-ClinVar experimental **MaveDB deep mutational scanning** across `MSH2`, `TP53`, `PTEN`, `MTHFR`, `GCK`, `CYP2C9`, `RHO`, 7-state Markov proofreading, and germline-to-crisis 92-end telomere dynamics) through **epigenetics**, **organelles**, and **cellular senescence** up to **closed-loop 10-organ whole-human aging physiology (`HumanBodyEngine`) and safety-constrained multi-organ interventions**.

---

## Live Blind Multi-Model Leaderboard (v0.4.0 — 9 Suites, 138 Deterministic Tasks)

Evaluated blind on gold-stripped task packets (`evals/blind_packets/`) with **strict zero author overlap** across **24 Apex** (real non-ClinVar MaveDB DMS, donor-disjoint real GTEx v8 54-tissue & cross-organ transfer, rotated shelterin/MutSα 3D structures, full germline-to-crisis telomere lifecycle, stochastic Moran crypt sweeps, and 10-organ closed-loop `OrganTwinBench`), **21 Extreme**, **38 Frontier**, and **55 Control** tasks. Any physical conservation violation or affirmative clinical/longevity overclaim hard-fails the task.

| Rank | Model | Provider | Track | Apex | Extreme+ | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **66.7%** (16/24) | 71.1% (32/45) | **75.9%** (63/83) | 86.3% | 84.1% (116/138) | 0.963 | 0 | 4 | Full 138/138 coverage (24/24 Apex), zero author overlap |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **58.3%** (7/12) | 66.7% (22/33) | **81.7%** (58/71) | 92.8% | 88.9% (112/126) | 0.971 | 0 | 1 | 126/126 non-authored tasks (12/12 Molecular Apex); excluded from OrganTwinBench (authored) |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **41.7%** (10/24) | 48.9% (22/45) | **63.9%** (53/83) | 82.9% | 78.3% (108/138) | 0.960 | 0 | 0 | Full 138/138 coverage (24/24 Apex), zero author overlap |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | 0.0% *(pending)* | 0.0% *(pending)* | 13.2% *(80/138 run)* | 41.7% | 41.3% (57/138) | 0.480 | 1 | 0 | Partial coverage: v0.1/v0.2 80/138 attempted |
| 5 | **Gemini 4 Carbon (Closed-Book, No-Code)** | `antigravity_personal` | `closed-book` | 0.0% *(subset)* | 0.0% *(subset)* | 6.0% *(5/7 att.)* | 15.1% | 15.2% *(21/24 att. = 87.5%)* | 0.167 | 0 | 0 | Strict no-code conceptual subset |
| 6 | **Naive Constant Baseline** | `non-ai-reference` | `baseline` | 0.0% (0/24) | 0.0% (0/45) | 0.0% (0/83) | 0.0% | 0.0% (0/138) | 0.260 | 0 | 173 | Deterministic non-AI lower bound across all 138 tasks |
| 7 | **Claude Sonnet 5.5** | `claudeAgent` | `agentic-python` | 0.0% (0/24) | 0.0% (0/45) | 0.0% (0/83) | 0.0% | 0.0% (0/138) | 0.000 | 0 | 0 *(138 refused)* | Turn-1 Anthropic `[bio]` false-positive safeguard block |

### Key Empirical Discoveries from 5 Adversarial Judge-and-Improve Rounds & Blind Evaluation
1. **BioTwinBench-Apex cleanly breaks frontier saturation (+25 pp spread across top labs):** Even with full Python execution, **`GPT-6.2 Sol`** scores **`66.7%` (16/24)**, **`Gemini 4 Carbon`** scores **`58.3%` (7/12 Molecular Apex)**, and **`Grok 4.6`** scores **`41.7%` (10/24)** — down sharply from `90–96%` on v0.1/v0.2 tasks while maintaining **100% independent blind solvability** on every ODE, statistical, and structural task.
2. **Real wet-lab human deep mutational scanning remains an unsolved frontier for LLMs:** Across five strictly matched, non-ClinVar / non-hotspot MaveDB DMS panels (`pol_x11` `MSH2` + `2O8B` 3D, `pol_x12` `PTEN`/`MTHFR`, `telo_x17` `TP53` Nutlin-3, `org_03` `GCK`/`CYP2C9`, `org_08` `RHO`), **`pol_x11` is 0/3** (`0.558–0.718` AUROC), **`org_03` is 0/2** (`0.507–0.564`), and **`org_08` is 0/2** (`0.538–0.763`), while **`Gemini 4 Carbon`** is the sole model to pass `telo_x17` (`0.906`) and **`GPT-6.2 Sol`** is the sole model to pass `pol_x12`.
3. **Coupled stochastic & discontinuous telomere biology stays below 63%:** `TeloBench-Apex` (`telo_x11..x18`) holds every frontier agent to **`37.5%–62.5%`** (`Gemini 4` 5/8, `GPT-6.2` 4/8, `Grok 4.6` 3/8), with **0/3 models passing** `telo_x12` (TERRA/R-loop SIRT6/DNMT3B bifurcation), `telo_x14` (leading Apollo/EXO1 vs lagging 53BP1/LIG4/POLQ fusion spectra), and `telo_x15` (TZAP/ZBTB48 trimming & cGAS-STING cliff).
4. **Hard-fail guardrails & permanent adversarial auditing:** **138/138 gold (1.000)**, **0/138 adversarial** (`169` overclaims and `199` conservation failures caught), **`biotwinbench audit`: `high=0, medium=0`** (including permanent variant-ID modulo, row-to-ID double-permutation, and 2-feature hydropathy detectors), **10/10 unit tests**, and verified live on **Flygon Labs (`https://labs.flygonlc.com/aging/bench#biotwinbench`)**. Full audit history: [`AUDIT_LOG.md`](AUDIT_LOG.md).

Full machine-readable results live in [`evals/leaderboard.json`](evals/leaderboard.json), [`evals/LEADERBOARD.md`](evals/LEADERBOARD.md), [`evals/v0.1_archive/`](evals/v0.1_archive/), and [`evals/v0.3_archive/`](evals/v0.3_archive/).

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

Pure Python 3 stdlib simulators enabling open, reproducible in-silico perturbation experiments across molecular machinery and whole-human 10-organ physiology:

- **`telomere_engine.py`** — Complete human telomere lifecycle from conception to crisis: **germline paternal elongation / meiotic `TERB1-SUN1` bouquet / 2C `ZSCAN4` reset**, `TERT` promoter & `-α`/`-β` splicing / `PARN`-`PAPD5`-`TERC` biogenesis, **`TERRA`/R-loop/`SIRT6`/`DNMT3B` subtelomeric chromatin**, **`TPE-OLD` long-range chromosome looping**, single-molecule `NAP`/`RAP` + `POT1-TPP1` + `8-oxo-dGTP`/`MTH1`, **leading (`Apollo`/`EXO1`) vs lagging (`53BP1`/`CST-Pol α`) end-processing & `c-NHEJ`/`alt-NHEJ` fusions**, **`TZAP`/`ZBTB48` over-elongation trimming & `cGAS-STING` cliff**, **`LMNA`/progerin nuclear-lamina percolation**, 92-chromosome-end heavy-tailed M1/M2/ALT dynamics, **Synchronized Tissue Collapse (STC)**, and **`TERT(Y707)` Nucleo-Mitochondrial Shuttle Bifurcation**.
- **`polymerase_engine.py`** — Full human polymerase ecosystem: 7-state continuous-time kinetic proofreading Markov chain (`POLE D275A` vs `P286R`), **Anti-Mutator Proofreading Idling Cliff**, `RNR` `dNTP` pool asymmetry × saturable `MMR`, `[4Fe-4S]` cluster oxidation & `Pol θ` MMEJ synthetic lethality, `Pol β`–`PARP1`–`NAD+` crash, **`Pol γ`/`POLRMT` `4977-bp` mtDNA Deletion × `TK2/DGUOK` Salvage Sign-Flip**, and aging `RNAP II` velocity × Neuron/HSC `R-loop` trade-off.
- **`coupled_aging_engine.py`** — Cross-axis Telomere × Polymerase whole-organism Pareto optimizer under cancer hazard, HSC survival, STC shock survival, and regimen burden constraints.
- **`human_body_engine.py`** *(New in v0.4)* — **22-state closed-loop 10-organ human physiology RK4 simulator (`Age 20 -> 115+`)** coupling L0–L3 aging drivers across Cardiovascular, Neuro/Brain, Immune/Hematopoietic, Metabolic/Endocrine/Hepatic, Renal, Pulmonary, Musculoskeletal, GI/Microbiome, Integumentary/Sensory, and Reproductive systems with 6 competing causes of death summing strictly to `1.0` and 8 built-in clinical/geroprotection protocols.

```bash
# Explore all 4 open simulation engines directly via CLI:
biotwinbench simulate --engine telomere --list-protocols
biotwinbench simulate --engine polymerase --protocol idling
biotwinbench simulate --engine coupled --protocol pareto_optimum
biotwinbench simulate --engine human_body --protocol balanced_multiorgan_geroprotection
```

---

## Architecture: The 7-Layer Whole-Human Benchmark Array (138 Live Tasks, 34 Registered Sub-Benchmarks, All 10/10 Organ Systems Live)

Full blueprint: [`spec/architecture.md`](spec/architecture.md) and [`spec/registry.json`](spec/registry.json).

| Layer | Scale | Live v0.4 Suites (138 Tasks) | Real Primary Datasets & Atomic Structures Bundled | Wrapped External Suites |
|---|---|---|---|---|
| **L0: Molecular Machinery** | Atoms → Complexes | **`TeloBench` (35: 8 Apex, 10 Extreme)**, **`PolFidelityBench` (31: 4 Apex, 10 Extreme)** | Real **MaveDB DMS** (`MSH2`, `TP53`, `PTEN`, `MTHFR`), **GTEx v8 54-tissue atlas**, `ClinVar`+`UniProt`, `COSMIC v3.4`, `AnAge` (122 mammals), **RCSB PDB `7BG9`, `7TRD`, `5H65`, `1W0T`, `1XJV`, `6TNY`, `9B8T`, `4ZTZ`, `2O8B`** | ProteinGym |
| **L1: Regulatory & Epigenome** | Chromatin → Transcripts | **`EpiDriftBench` (8)** | Real `GEO GSE20236` (93 blood 27K methylomes), real `ClinVar` `NSD1/DNMT3A/TET2` | AlphaGenome 2 |
| **L2: Organelles & Bioenergetics** | Subcellular | **`MitoBench` (10)** | Real `NCBI RefSeq NC_012920.1` rCRS human mtDNA, noisy 24-well Seahorse OCR | *(Open frontier)* |
| **L3: Cells, Senescence & ECM** | Cells → Microenvironment | **`SenescenceBench` (11)** | Real `GEO GSE130727` cross-lineage RNA-seq, `HAGR CellAge v3` (40 unique genes) | Virtual Cell Challenge, `benchmarks.bio` |
| **L4: All 10 Major Organ Systems** | Tissues → Organs | **`CardioVascBench` (8)** + **`OrganTwinBench` (`wholebody_organs`, 12 Apex — all 10/10 organs live!)** | Real donor-disjoint **GTEx v8** `liver`, `kidney_cortex`, `brain_cortex`, `ovary`; real **MaveDB DMS** (`GCK`, `CYP2C9`, `RHO`); `ClinVar` cardiac VEP; 22-state 10-organ RK4 cascades | NeuralBench, OncologyBench, ImmuneBench |
| **L5: Cross-Organ Coupling** | Organism × Time | **`CouplingBench` (9: 1 Extreme)**, **`BioTwinBench-Hard` (14)** | Coupled Telomere×Polymerase Pareto, saddle-node hysteresis, latent SVA, collider IPSW, IPTW | LongevityBench |
| **L6: Physics & Epistemic Guardrails** | Cross-Cutting | **`ConservationAudit` + `EpistemicScopeAudit`** (active across all 138 tasks) | Operand-computed linear/ratio identities, clause-scoped negation & global anti-overclaim gates | Flygon Labs `benchmarks/aging` |

---

## Quickstart

```bash
git clone https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
pip install -e ".[dev]"

# Validate 7-layer registry (34 sub-benchmarks, all 10 L4 organs live) + all 9 suites (138 tasks)
biotwinbench validate

# Verify 138/138 gold (1.000), 0/138 adversarial, and 0/138 naive lower-bound baselines
biotwinbench check-all

# Run automated shortcut, leakage, permutation, and key-completeness audit (must report high=0, medium=0)
biotwinbench audit

# Run full unit test suite (grader, adapters, 138 tasks, and all 4 simulation engines)
python3 -m unittest discover -s tests -v

# Export Kaggle Benchmarks SDK (`kaggle b t push`-ready) or UK AISI Inspect scripts
biotwinbench export-kaggle wholebody_organs -o exports/wholebody_organs_kaggle.py
biotwinbench export-inspect wholebody_organs -o exports/wholebody_organs_inspect.py

# Export gold-stripped blind evaluation packets & rebuild leaderboard
biotwinbench export-blind -o evals/blind_packets
biotwinbench leaderboard --runs-dir evals/runs
```

### Colab GPU Baselines & Grant Proposals
- Colab notebook & `ESM-2` 650M GPU baseline across anonymized FASTA panels: [`colab/biotwinbench_colab_quickstart.ipynb`](colab/biotwinbench_colab_quickstart.ipynb), [`colab/run_esm2_baselines.py`](colab/run_esm2_baselines.py), [`colab/COLAB_MCP_SETUP.md`](colab/COLAB_MCP_SETUP.md)
- Grant proposals: [`grants/kaggle-benchmark-fund-pitch.md`](grants/kaggle-benchmark-fund-pitch.md) ($5M Kaggle/GDM), [`grants/snorkel-obg-pitch.md`](grants/snorkel-obg-pitch.md) ($30M Snorkel OBG), [`grants/impetus-grants-pitch.md`](grants/impetus-grants-pitch.md) ($15M Impetus Grants)

## License
Apache-2.0. See [`LICENSE`](LICENSE). Research benchmark only; not medical advice.
