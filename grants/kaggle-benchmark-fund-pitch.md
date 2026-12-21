# Grant Proposal — Kaggle Benchmark Fund ($5M, Google DeepMind + Kaggle)

**Target Portal:** `https://kaggle.com/benchmarks/build` (Priority Track: **Science & Medicine**)  
**Public Repo (Live):** `https://github.com/Flygon-LC/biotwinbench`  
**Live Leaderboard:** `https://labs.flygonlc.com/aging/bench#biotwinbench`  
**Project:** BioTwinBench v0.3 (`TeloBench`, `PolFidelityBench`, `EpiDriftBench`, `MitoBench`, `SenescenceBench`, `CardioVascBench`, `CouplingBench`, `BioTwinBench-Hard`)  
**Date:** December 20, 2026

---

## 1. Executive Summary
Existing 2026 biology benchmarks evaluate static multi-omic clocks (*LongevityBench*, *OpenAge*), literature QA (*LABBench2*), and single-cell perturbations (*Virtual Cell Challenge*), yet **zero contamination-resistant benchmarks evaluate the coupled molecular-to-organ machinery of human aging** — telomere maintenance, polymerase fidelity, epigenetic drift, mitochondrial bioenergetics, cellular senescence, organ hemodynamics, and multi-organ conservation laws.

We have already built, open-sourced (Apache-2.0), and **adversarially audited across three independent judge-and-improve rounds** (`AUDIT_LOG.md`) **BioTwinBench v0.3**:
- **8 executable suites, 114 deterministic tasks** across **all 7 biological scale layers** (`L0`–`L6`, 30 registered sub-benchmarks covering all 10 major human organ systems).
- **Real primary public biology datasets & 5 real human atomic structures** (`ClinVar`+`UniProt` anonymized 50/50 panels with **0/112** non-database shortcut passes, `COSMIC v3.4`, `GEO GSE130727` & `GSE20236`, `HAGR CellAge v3` & `AnAge`, `NCBI RefSeq NC_012920.1`, plus **RCSB PDB `7BG9`, `7TRD`, `6TNY`, `9B8T`, `4ZTZ`**).
- **3 open full-lifecycle biophysical simulation engines** (`telomere_engine.py`, `polymerase_engine.py`, `coupled_aging_engine.py`, pure Python stdlib).
- **Native Kaggle Benchmarks SDK (`0.6.3`) verified live** (8/8 suites register and score `1.000` with local gold responses) and **UK AISI Inspect AI** verified live.

## 2. Empirical Blind Multi-Model Findings (114 Tasks, Zero Author Overlap)
Evaluating 3 frontier model families completely blind on all 114 tasks (+ closed-book, refusal, and naive controls) revealed decisive empirical separation:
- **GPT-6.2 Sol (`codex`):** **76.2% Extreme (16/21)** | 79.7% Frontier (47/59) | 87.7% Overall (100/114) — **50% on `TeloBench-Extreme`**
- **Gemini 4 Carbon (`antigravity`):** **71.4% Extreme (15/21)** | **86.4% Frontier (51/59)** | **92.1% Overall (105/114)** — **40% on `TeloBench-Extreme`**
- **Grok 4.6 (`cursor`):** **57.1% Extreme (12/21)** | 72.9% Frontier (43/59) | 86.0% Overall (98/114) — **60% on `TeloBench-Extreme`**, 0 overclaims, 0 conservation fails
- **Naive Constant Baseline:** 0/114 (`0.0%`, 117 conservation fails) | **Adversarial Suite:** 0/114 (128 overclaims + 154 conservation fails caught deterministically)
- **Claude Sonnet 5.5:** 0/114 — turn-1 false-positive Anthropic `[bio]` safeguard block on purely benign aging tasks.

**Why this empirical finding proves Kaggle Benchmark Fund support is essential:**
Our red-teaming proved that **even latent-only noisy synthetic parametric simulators saturate under late-2026 Python-equipped agents** (`GPT-6.2` and `Gemini 4` both solved `10/10` on `PolFidelityBench-Extreme` via Padé matrix exponentials & nonlinear optimization), whereas frontier models **still break sharply (0%–60%)** on: (1) heavy-tailed 92-end stochastic extremes (`telo_x3`, **0/3 passed**), (2) discontinuous phase-transition cliffs (`telo_x4` Synchronized Tissue Collapse), (3) real non-parametric human biology (anonymized ClinVar, cross-lineage `GSE130727`, `CellAge v3`, noisy Seahorse QC), and (4) un-memorized experimental ground truth.

## 3. BioTwinBench v1.0 Deliverables Under the Kaggle Benchmark Fund
- **Sealed Private Kaggle Test Split (250+ tasks):** Partner with wet-lab groups (Team Telomere / `TERT` & `TINF2` functional atlases, `PolED` / polymerase kinetics & DMS double-mutant labs, mitochondrial & senescence labs, and CellML/Pulse physiological teams) to host **unpublished / post-cutoff blind wet-lab holdouts** privately on Kaggle Benchmarks where pretraining memory and low-dimensional curve-fitting cannot succeed.
- **Closed-Book + Bio Foundation Model Tracks:** Benchmark `AlphaGenome 2`, `Evo 2`, `ESM-2`, and `TxGemma` alongside tool-using scientific agents (`colab/run_esm2_baselines.py` already wired for all 4 anonymized ClinVar panels).
- **L4 Organ System Expansion:** Expand beyond `CardioVascBench` into Renal, Metabolic/Hepatic, Immune/Hematopoietic, and Neuro/Brain organ sub-benchmarks coupled under hard mass/flow conservation laws.

## 4. Requested Support
- **Cash funding:** Blind wet-lab data partnerships, PhD domain double-verification, and L4 CellML/Pulse organ task engineering.
- **Google-scale compute:** Continuous containerized evaluation across frontier LLMs and bio foundation models (`AlphaGenome 2`, `TxGemma`, `ESM-2`, `Evo 2`).
- **GDM / Kaggle forward-deployed engineering:** Private test-set hosting, contamination audits, and automatic public leaderboard maintenance.
