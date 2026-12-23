# BioTwinBench research preview

The current [results and limits](spec/personal_results.md) cover nine tests. The project is in development. The first formal benchmark release will be 1.0.

## Archived draft from an earlier experiment

The text below described an early design. Its counts, claims and release labels are obsolete. Keep it for historical context only.

---

### Tweet 1 (Hook)
AI for aging has plenty of blood-clock leaderboards — but ZERO open, deterministic benchmarks testing the full molecular-to-organ machinery of aging: telomere maintenance, polymerase fidelity, 3D cryo-EM active sites, cellular senescence, cardiovascular physiology, and cross-organ conservation.

Today we're open-sourcing **BioTwinBench v0.3** (Apache-2.0): **8 executable suites, 114 deterministic tasks across all 7 biological layers**, **3 full-lifecycle open biophysical simulators**, **5 real human cryo-EM/X-ray structures**, and a blind multi-model leaderboard:

Repo: https://github.com/Flygon-LC/biotwinbench
Live Leaderboard: https://labs.flygonlc.com/aging/bench#biotwinbench

🧵👇

---

### Tweet 2 (Zero Duplication — 7-Layer Whole-Human Array)
Before writing code, we mapped 2026 bio benchmarks so we don't duplicate existing work:
- Multi-omic clocks → LongevityBench, Biolearn, OpenAge
- Single-cell CRISPR / spatial → Arc Virtual Cell Challenge, OpenProblems, @kenbwork's benchmarks.bio
- Generic DMS → ProteinGym, CombinGym, RNAGym

BioTwinBench wraps those external suites and builds the missing 7-layer stack (30 registered sub-benchmarks across all 10 major human organ systems, with operand-computed physical conservation + anti-overclaim hard-fail gates).

---

### Tweet 3 (Going Obsessive on Telomerase & Polymerases — Origin to Death)
We built pure-Python full-lifecycle simulators + 21 **Extreme** zero-formula tasks (`TeloBench-Extreme`, `PolFidelityBench-Extreme`, `CouplingBench-Extreme`) testing both classic mechanisms and novel falsifiable aging theories:
- **Telomeres:** `TERT` splicing (`-α`/`-β`) + `PARN/PAPD5` stoichiometry, single-molecule RAP + `8-oxo-dGTP`, 92-chromosome-end heavy-tailed M1 senescence, **Synchronized Tissue Collapse (STC)** from variance-clamped `TERT`, **`TERT(Y707)` nucleo-mitochondrial shuttle bifurcation**, `CST–Pol α` deceptive long-G-strand `ATR` senescence, and real rotated **`7BG9`/`7TRD`** human telomerase cryo-EM 3D structures.
- **Polymerases:** 7-state Markov kinetic proofreading (`P286R` vs `D275A`), **Anti-Mutator Proofreading Idling Cliff**, `[4Fe-4S]` oxidation + `Pol θ` synthetic lethality, `Pol β`–`PARP1`–`NAD+` `OGG1↑` paradox, **`Pol γ`/`TK2` mtDNA deletion timing sign-flip**, aging `RNAP II` velocity vs HSC `R-loop` cytopenia, and real rotated **`6TNY`/`9B8T`/`4ZTZ`** human Pol δ/ε/γ 3D structures.

---

### Tweet 4 (Real Blind Multi-Model Results — Zero Saturation on TeloBench-Extreme!)
Evaluated blind across 114 tasks with zero author overlap (agentic Python allowed):
- **GPT-6.2 Sol:** **76.2% Extreme (16/21)** | 79.7% Frontier (47/59) | 87.7% Overall (100/114) — **50% on TeloBench-Extreme**
- **Gemini 4 Carbon:** **71.4% Extreme (15/21)** | **86.4% Frontier (51/59)** | **92.1% Overall (105/114)** — dropped from 98.3% (v0.1) to **40% on TeloBench-Extreme**!
- **Grok 4.6:** **57.1% Extreme (12/21)** | 72.9% Frontier (43/59) | 86.0% Overall (98/114) — **#1 on TeloBench-Extreme (60%)** with **0 overclaims & 0 physics fails**!
- **Naive Baseline:** 0/114 (0.0%, 117 physics fails)
- **Claude Sonnet 5.5:** 0/114 — blocked at turn 1 by Anthropic's `[bio]` false-positive safeguard on benign aging tasks.

---

### Tweet 5 (The Biggest Lesson for Every Bio-AI Benchmark Builder)
After 3 independent adversarial judge-and-improve rounds (`GPT-6.3 Astra` & `Grok 4.7`) + 114-task blind red-teaming, we proved empirically:
1️⃣ **Smooth low-dimensional synthetic ODEs saturate under 2026 Python agents** (even latent-only & noisy!) — `GPT-6.2` and `Gemini 4` both hit `10/10` on `PolFidelityBench-Extreme`.
2️⃣ **What STILL breaks frontier models:** heavy-tailed 92-end stochastic extremes (`0/3` passed `telo_x3`), discontinuous phase-transition cliffs (`telo_x4` STC), real non-parametric human biology (anonymized ClinVar, `GSE130727` cross-lineage RNA-seq, `CellAge v3`, noisy Seahorse QC), and sealed unpublished wet-lab holdouts!

---

### Tweet 6 (Call for Wet-Lab Holdouts, Organ Builders & Benchmark Funders)
We're submitting **BioTwinBench v1.0** to the @kaggle + @GoogleDeepMind $5M Benchmark Fund (@OfficialLoganK), @SnorkelAI $30M Open Benchmarks Grants, and Impetus Grants (@ladanuzhna, @MartinBJensen).

Every suite exports natively to **Kaggle Benchmarks SDK (`0.6.3` 8/8 verified)** and **UK AISI Inspect AI (`93/93` verified)**.
If you're a telomere, polymerase, mitochondrial, senescence, or organ-physiology lab with 50–200 unpublished assay points for a sealed v1.0 private split — DMs & PRs are wide open!

https://github.com/Flygon-LC/biotwinbench
https://labs.flygonlc.com/aging/bench#biotwinbench
