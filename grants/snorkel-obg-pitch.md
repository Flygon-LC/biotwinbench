# Grant Proposal Draft — Snorkel AI Open Benchmarks Grants ($30M)

**Target Portal:** `https://benchmarks.snorkel.ai` (Track: **New Benchmark Proposal** — Scientific Agents & Discovery)  
**Project:** BioTwinBench (`TeloBench` + `PolFidelityBench` + `CouplingBench`)  
**Date:** December 2026

---

## 1. Pitch Overview
Extending the containerized, deterministic research-workflow ethos of *Terminal-Bench-Science*, **BioTwinBench** tests whether autonomous AI agents and biological foundation models can execute verifiable, multi-step computational biology across the **genome-maintenance and multi-organ physiology stack of human aging**.

Whereas existing open benchmarks cover broad single-cell/spatial bioinformatics (`benchmarks.bio`, `BixBench3`) or static aging-clock regressions (*LongevityBench*), BioTwinBench targets three high-signal, uncrowded frontiers:
1. **`TeloBench`:** End-to-end long-read telomere tract/tail calling, Telomerase+ vs. ALT mechanistic inference, shelterin/telomerase RNP functional variant grading, and cross-species shortening-rate modeling.
2. **`PolFidelityBench`:** Replicative & mitochondrial polymerase (`POLE`/`POLD1`/`POLG`) proofreading vs. catalytic-dead classification, kinetic selectivity & multi-mutant epistasis modeling, and somatic mutational-signature decomposition.
3. **`CouplingBench` (Multi-Organ Pilot):** Coupled physiological ODE tasks (cardiorenal-RAAS, glucose-insulin-GLP-1, telomere-to-senescence-to-inflammaging, PBPK clearance) enforced by hard physical conservation invariants.

## 2. Anti-Benchmaxxing & Red-Team Readiness
- **100% deterministic verification** (pure Python checkers + Dockerized sandboxes; UK AISI `Inspect` / Harbor export built in).
- **Hard fail on epistemic overclaims** (penalizes upgrading biochemical/mouse results to human lifespan efficacy) and **physical impossibility** (negative concentrations, broken mass/flow balance).
- **Ideal for Snorkel's Open Benchmarks Red Team:** We welcome adversarial review of metadata-anonymized variant tasks, synthetic confounding traps, and held-out private test splits.

## 3. What Snorkel Support Unlocks
- Scaling from v0.1 (30+ verified seed tasks) to v1.0 (200+ containerized multi-turn Terminal-Bench-Science / Harbor tasks spanning Layers 0–6 of our 7-layer whole-human registry).
- Domain-expert double-verification by PhD telomere biologists, polymerase enzymologists, and computational physiologists.
- Open Apache-2.0 distribution via Hugging Face, GitHub, and Snorkel partner leaderboards.
