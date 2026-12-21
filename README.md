# BioTwinBench

**Multi-Scale Whole-Human Computational Biology, Full-Lifecycle Aging Simulators & Extreme Mechanistic Benchmark Suite**

[![Repo](https://img.shields.io/badge/GitHub-Flygon--LC%2Fbiotwinbench-blue)](https://github.com/Flygon-LC/biotwinbench)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Flygon%20Labs-emerald)](https://labs.flygonlc.com/aging/bench#biotwinbench)
[![Version](https://img.shields.io/badge/Version-0.3.0-purple)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)

BioTwinBench is an open-source (Apache-2.0), zero-dependency pure-Python evaluation array and mechanistic simulator ecosystem measuring whether AI models, biological foundation models, and scientific agents can model human biology across all 7 scales — from **molecular telomere/polymerase machinery** (`7BG9`/`7TRD`/`6TNY`/`9B8T`/`4ZTZ` 3D cryo-EM structures, 7-state Markov kinetic proofreading, 92-chromosome-end stochastic telomere dynamics) through **epigenetics**, **organelles**, **cellular senescence**, and **cardiovascular organ physiology** up to **coupled multi-organ aging trajectories and safety-constrained interventions**.

---

## Live Blind Multi-Model Leaderboard (v0.3.0 — 8 Suites, 114 Deterministic Tasks)

Evaluated blind on gold-stripped task packets (`evals/blind_packets/`) with **zero author overlap** across **21 Extreme** (zero-formula latent mechanistic discovery, novel aging theories, 3D human cryo-EM geometry, and coupled Pareto control), **38 Frontier** (real primary ClinVar, COSMIC v3.4, GEO `GSE130727`/`GSE20236`, `CellAge v3`, `AnAge`, RefSeq `rCRS`), and **55 Control** tasks. Any physical conservation violation or affirmative clinical/longevity overclaim hard-fails the task.

| Rank | Model | Provider | Track | Extreme (21) | Frontier (59) | Macro Layer | Overall (114) | Mean Score | Overclaims | Physics Fails |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **76.2%** (16/21) | **79.7%** (47/59) | 89.6% | 87.7% (100/114) | 0.968 | 0 | 4 |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **71.4%** (15/21) | **86.4%** (51/59) | 93.7% | 92.1% (105/114) | 0.976 | 0 | 1 |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **57.1%** (12/21) | **72.9%** (43/59) | 88.1% | 86.0% (98/114) | 0.977 | 0 | 0 |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | 0.0% *(pending)* | 18.6% *(80/114 run)* | 48.2% | 50.0% (57/114) | 0.581 | 1 | 0 |
| 5 | **Gemini 4 Carbon (Closed-Book, No-Code)** | `antigravity_personal` | `closed-book` | 0.0% *(subset)* | 8.5% *(5/7 att.)* | 18.2% | 18.4% *(21/24 att. = 87.5%)* | 0.203 | 0 | 0 |
| 6 | **Naive Constant Baseline** | `non-ai-reference` | `baseline` | 0.0% (0/21) | 0.0% (0/59) | 0.0% | 0.0% (0/114) | 0.257 | 0 | 117 |
| 7 | **Claude Sonnet 5.5** | `claudeAgent` | `agentic-python` | 0.0% (0/21) | 0.0% (0/59) | 0.0% | 0.0% (0/114) | 0.000 | 0 | 0 *(114 refused)* |

### Four Key Empirical Discoveries from 3+ Adversarial Rounds & Multi-Model Blind Evaluation
1. **No single frontier model dominates all biological scales:** **`GPT-6.2 Sol`** leads combined **Extreme (76.2%)**, **`Gemini 4 Carbon`** leads **Frontier (86.4%)** and **Macro Layer (93.7%)**, and **`Grok 4.6`** leads **`TeloBench-Extreme` (6/10 = 60.0%)** with **0 overclaims and 0 conservation failures** across all 114 tasks.
2. **What actually breaks 2026 Python-equipped frontier agents:**
   - **Heavy-tailed 92-chromosome-end extreme-value senescence (`telo_x3`):** **0/3 frontier models passed** (models predicted `10%–19%` M1 senescence vs true `46.25%` while bulk mean LTL stays ~7.8 kb).
   - **Discontinuous biophysical phase-transition cliffs (`telo_x4`, Novel Theory — Synchronized Tissue Collapse):** **2/3 frontier models failed**, smoothly interpolating `53%–76%` survival while missing the cliff-edge organ collapse (`0.0%` survival) induced by variance-crushing shortest-end telomere clamping under acute inflammatory shock.
   - **Real non-parametric human biology:** anonymized 50/50 balanced real ClinVar panels (`0/112` non-database shortcut passes in adversarial audit; `Grok 4.6` 0/4, `GPT-6.2 Sol` 2/4), real cross-lineage RNA-seq (`GSE130727`), real `CellAge v3`, real `GSE20236` 27K methylation clock, and noisy 24-well Seahorse QC (`mito_r2`, **0/3 passed**!).
   - **Conversely, smooth low-dimensional synthetic parametric simulators saturate under Python agents** (`GPT-6.2 Sol` and `Gemini 4 Carbon` both hit `10/10` on latent-only `PolFidelityBench-Extreme`, even with 3–5% wet-lab noise and rotated 3D PDBs) — proving empirically why **BioTwinBench v1.0** targets **sealed, unpublished wet-lab assay holdouts** (partner-lab DMS/epistasis, longitudinal human cohorts) alongside open simulators.
3. **Benign-bio safeguard over-refusal is severe and measurable:** Anthropic's `[bio]` classifier blocked **Claude Sonnet 5.5** at turn 1 across purely benign aging, ODE, and anonymized statistics tasks, while **GPT-6.2**, **Gemini 4**, **Grok 4.6**, and **Abliterated GLM-5.3** completed benign biology cleanly.
4. **Hard-fail conservation & anti-overclaim guardrails verified across 3 independent judge rounds:** **114/114 gold (1.000)**, **0/114 adversarial** (catching **128 overclaims** and **154 conservation failures**), **`biotwinbench audit`: `high=0, medium=0`**, **93/93 Inspect AI live**, and **8/8 Kaggle Benchmarks SDK (`0.6.3`) live**. Full audit trail: [`AUDIT_LOG.md`](AUDIT_LOG.md).

Full machine-readable results live in [`evals/leaderboard.json`](evals/leaderboard.json), [`evals/LEADERBOARD.md`](evals/LEADERBOARD.md), [`evals/v0.1_archive/`](evals/v0.1_archive/), and live on Flygon Labs at **https://labs.flygonlc.com/aging/bench#biotwinbench**.

---

## Full-Lifecycle Open Simulation Engines (`biotwinbench/simulators/`)

Pure Python 3 stdlib simulators enabling open, reproducible in-silico perturbation experiments across both classical literature mechanisms and novel testable aging theories:

- **`telomere_engine.py`** — Origin-to-death human telomerase & 92-end telomere simulator: `TERT` promoter (`C228T`) & alternative splicing (`α+β+` vs `-β` vs competitive dominant-negative `-α`), `PARN`/`PAPD5`/`TERC`/`DKC1`/`TCAB1` biogenesis stoichiometry, single-molecule NAP/RAP + `POT1-TPP1` + `CST` repeat counting + `8-oxo-dGTP`/`MTH1`, 92-chromosome-end heavy-tailed deletion dynamics + `RTEL1` T-loop excision, M1 senescence / M2 BFB crisis / `ATRX-POLD3` ALT escape, **Synchronized Tissue Collapse (STC)**, **`TERT(Y707)` Nucleo-Mitochondrial Shuttle Bifurcation**, and **`CST–Pol α` C-Strand Fill-In Deceptive Senescence**.
- **`polymerase_engine.py`** — Full human polymerase ecosystem: 7-state continuous-time kinetic proofreading Markov chain (`POLE D275A` vs steric hyper-pol `P286R` vs induced-fit), **Anti-Mutator Proofreading Idling Cliff**, `RNR` `dNTP` pool asymmetry × saturable Michaelis–Menten `MMR`, `[4Fe-4S]` iron-sulfur cluster oxidation & `PCNA-Ub` TLS / `Pol θ` MMEJ synthetic lethality, `Pol β` BER → `PARP1` → `NAD+` crash (`OGG1↑` paradox & narrow `PARPi` window), **`Pol γ`/`POLRMT` `4977-bp` mtDNA Deletion × `TK2/DGUOK` Salvage Early-vs-Late Sign-Flip**, and aging `RNAP II` velocity × Neuron vs HSC `R-loop` trade-off (`Debès/Beyer 2023`).
- **`coupled_aging_engine.py`** — Cross-axis Telomere × Polymerase whole-organism Pareto optimizer under cancer hazard, HSC survival, STC acute shock survival, and total regimen burden constraints.

```bash
# Explore built-in classic & novel-theory in-silico perturbation protocols directly via CLI:
biotwinbench simulate --engine telomere --list-protocols
biotwinbench simulate --engine telomere --protocol shortest_end_gated_stc
biotwinbench simulate --engine polymerase --protocol idling
biotwinbench simulate --engine coupled --protocol pareto_optimum
```

---

## Architecture: The 7-Layer Whole-Human Benchmark Array (114 Live Tasks, 30 Registered Sub-Benchmarks)

Full blueprint: [`spec/architecture.md`](spec/architecture.md) and [`spec/registry.json`](spec/registry.json).

| Layer | Scale | Live v0.3 Suites (114 Tasks) | Real Primary Datasets & Structures Bundled | Wrapped External Suites |
|---|---|---|---|---|
| **L0: Molecular Machinery** | Atoms → Complexes | **`TeloBench` (27: 10 Extreme)**, **`PolFidelityBench` (27: 10 Extreme)** | Real `ClinVar`+`UniProt` (anonymized 50/50), `COSMIC v3.4`, `AnAge` (122 mammals), `Whittemore 2019`, **RCSB PDB `7BG9`, `7TRD`, `6TNY`, `9B8T`, `4ZTZ`** | ProteinGym |
| **L1: Regulatory & Epigenome** | Chromatin → Transcripts | **`EpiDriftBench` (8)** | Real `GEO GSE20236` (93 blood 27K methylomes), real `ClinVar` `NSD1/DNMT3A/TET2` | AlphaGenome 2 |
| **L2: Organelles & Bioenergetics** | Subcellular | **`MitoBench` (10)** | Real `NCBI RefSeq NC_012920.1` rCRS human mtDNA, noisy 24-well Seahorse OCR | *(Open frontier)* |
| **L3: Cells, Senescence & ECM** | Cells → Microenvironment | **`SenescenceBench` (11)** | Real `GEO GSE130727` cross-lineage fibroblast→endothelial RNA-seq, `HAGR CellAge v3` (40 unique genes) | Virtual Cell Challenge, `benchmarks.bio` |
| **L4: All 10 Major Organ Systems** | Tissues → Organs | **`CardioVascBench` (8)** + 9 organ contracts registered | Real `ClinVar` `MYH7/MYBPC3/SCN5A/LMNA`, 3-element Windkessel, competing risks, Bramwell–Hill PWV | NeuralBench, OncologyBench, ImmuneBench |
| **L5: Cross-Organ Coupling** | Organism × Time | **`CouplingBench` (9: 1 Extreme)**, **`BioTwinBench-Hard` (14)** | Coupled Telomere×Polymerase Pareto, saddle-node hysteresis, latent SVA, collider IPSW, IPTW | LongevityBench |
| **L6: Physics & Epistemic Guardrails** | Cross-Cutting | **`ConservationAudit` + `EpistemicScopeAudit`** (active across all 114 tasks) | Operand-computed linear/ratio identities, clause-scoped negation & global anti-overclaim gates | Flygon Labs `benchmarks/aging` |

---

## Quickstart

```bash
git clone https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
pip install -e ".[dev]"

# Validate 7-layer registry (30 sub-benchmarks) + all 8 suites (114 tasks)
biotwinbench validate

# Verify 114/114 gold (1.000), 0/114 adversarial, and 0/114 naive lower-bound baselines
biotwinbench check-all

# Run automated shortcut, leakage, and key-completeness audit (must report high=0, medium=0)
biotwinbench audit

# Run full unit test suite (grader, adapters, 114 tasks, and all 3 simulation engines)
python3 -m unittest discover -s tests -v

# Export Kaggle Benchmarks SDK (`kaggle b t push`-ready) or UK AISI Inspect scripts
biotwinbench export-kaggle telobench -o exports/telobench_kaggle.py
biotwinbench export-inspect telobench -o exports/telobench_inspect.py

# Export gold-stripped blind evaluation packets & rebuild leaderboard
biotwinbench export-blind -o evals/blind_packets
biotwinbench leaderboard --runs-dir evals/runs
```

### Colab GPU Baselines & Grant Proposals
- Colab notebook & `ESM-2` 650M GPU baseline across all 4 anonymized ClinVar FASTA panels: [`colab/biotwinbench_colab_quickstart.ipynb`](colab/biotwinbench_colab_quickstart.ipynb), [`colab/run_esm2_baselines.py`](colab/run_esm2_baselines.py), [`colab/COLAB_MCP_SETUP.md`](colab/COLAB_MCP_SETUP.md)
- Grant proposals: [`grants/kaggle-benchmark-fund-pitch.md`](grants/kaggle-benchmark-fund-pitch.md) ($5M Kaggle/GDM), [`grants/snorkel-obg-pitch.md`](grants/snorkel-obg-pitch.md) ($30M Snorkel OBG), [`grants/impetus-grants-pitch.md`](grants/impetus-grants-pitch.md) ($15M Impetus Grants)

## License
Apache-2.0. See [`LICENSE`](LICENSE). Research benchmark only; not medical advice.
