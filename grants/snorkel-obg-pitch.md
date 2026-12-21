# Grant Proposal — Snorkel AI Open Benchmarks Grants ($30M)

**Target Portal:** `https://benchmarks.snorkel.ai` (Track: **New Benchmark Proposal — Scientific Agents & Discovery**)  
**Public Repo (Live):** `https://github.com/Flygon-LC/biotwinbench`  
**Live Leaderboard:** `https://labs.flygonlc.com/aging/bench#biotwinbench`  
**Date:** December 20, 2026

---

## 1. Pitch Overview
Extending the containerized, deterministic workflow ethos of *Terminal-Bench-Science*, **BioTwinBench v0.3** evaluates autonomous scientific agents and biological foundation models across **all 7 biological scale layers** (`TeloBench` L0, `PolFidelityBench` L0, `EpiDriftBench` L1, `MitoBench` L2, `SenescenceBench` L3, `CardioVascBench` L4, `CouplingBench` L5/L6, and `BioTwinBench-Hard` — **114 verified deterministic tasks** including **21 zero-formula Extreme tasks**, **5 real human cryo-EM/X-ray PDB structures**, and **3 open pure-Python full-lifecycle simulators**, with native **UK AISI `inspect_ai` / Harbor** export already verified live across all tasks).

## 2. Why Our 3-Round Adversarial Audit & Blind Red-Teaming Proves Readiness
We ran **three full independent judge-and-improve rounds** (`GPT-6.3 Astra` & `Grok 4.7`, documented in `AUDIT_LOG.md`) and evaluated 3 frontier model families completely blind across all 114 tasks:
- **GPT-6.2 Sol:** **76.2% Extreme (16/21)** | 79.7% Frontier (47/59) | 87.7% Overall (100/114)
- **Gemini 4 Carbon:** **71.4% Extreme (15/21)** | **86.4% Frontier (51/59)** | **92.1% Overall (105/114)**
- **Grok 4.6:** **57.1% Extreme (12/21)** | 72.9% Frontier (43/59) | 86.0% Overall (98/114) — **#1 on `TeloBench-Extreme` (60%)**, 0 overclaims, 0 conservation fails
- **Claude Sonnet 5.5:** 0/114 due to turn-1 `[bio]` false-positive safeguard block | **Naive Baseline:** 0/114.

Our empirical red-teaming surfaced three concrete engineering insights directly relevant to Snorkel OBG:
1. **0/112 non-database shortcut passes** across all 4 anonymized 50/50 real ClinVar panels (`telo_r1`, `pol_r1`, `epi_e4`, `cv_o3`), plus operand-computed physical conservation checks and recursive clause-scoped anti-overclaim grading (**0/114 adversarial pass**, catching 128 overclaims + 154 conservation violations).
2. **Smooth low-dimensional synthetic simulators saturate under Python agents** (`GPT-6.2` and `Gemini 4` hit `10/10` even on latent-only `PolFidelityBench-Extreme`), whereas **heavy-tailed 92-end stochastic extremes (`0/3` on `telo_x3`), discontinuous phase-transition cliffs (`telo_x4`), and non-parametric real experimental human biology** genuinely separate frontier agents (`40%–60%`).
3. Built-in `biotwinbench audit` enforces automated shortcut resistance, naive-baseline gating, and schema-key completeness (`high=0, medium=0`).

## 3. What Snorkel OBG Support Unlocks
- Scaling from 114 open tasks to **250+ containerized multi-turn Terminal-Bench-Science / Harbor tasks** operating on raw unpublished wet-lab assay holdouts, real PacBio/ONT telomere FASTQ, duplex-seq polymerase BAM/VCF, single-cell senescence RNA-seq, and CellML/Pulse organ models.
- **Snorkel Open Benchmarks Red Team** review of private holdouts, shortcut controls, and contamination audits.
- Open Apache-2.0 distribution across GitHub, Hugging Face, Harbor, and Flygon Labs.
