# Grant Proposal — Impetus Grants ($15M AI-Enabling Aging Datasets)

**Target Portal:** `https://norn.group` (Initiative: **AI-Enabling Datasets for Aging Research**)  
**Public Repo (Live):** `https://github.com/Flygon-LC/biotwinbench`  
**Live Leaderboard:** `https://labs.flygonlc.com/aging/bench#biotwinbench`  
**Date:** December 20, 2026

---

## 1. The Bottleneck
Aging biology now has multi-omic clock benchmarks (*LongevityBench*, *Biomarkers of Aging Challenge*, *OpenAge*), but still lacks **open, machine-readable, multi-scale datasets, open mechanistic simulators, and falsifiable benchmarks linking molecular genome maintenance (telomeres, polymerases, epigenome, mtDNA) to cellular senescence and multi-organ functional decline**.

## 2. What Is Already Live in BioTwinBench v0.3 (Zero Vaporware)
We built, adversarially audited across **three independent judge-and-improve rounds** (`AUDIT_LOG.md`), and open-sourced (Apache-2.0):
- A complete **7-layer, 30-sub-benchmark whole-human computational biology registry** (`spec/registry.json`, spanning all 10 major human organ systems while wrapping existing external suites to avoid duplication).
- **8 executable suites (114 deterministic tasks)** spanning **all 7 layers**: **`TeloBench` (27)**, **`PolFidelityBench` (27)**, **`EpiDriftBench` (8)**, **`MitoBench` (10)**, **`SenescenceBench` (11)**, **`CardioVascBench` (8)**, **`CouplingBench` (9)**, and **`BioTwinBench-Hard` (14)** — incorporating real primary public datasets (`ClinVar`, `UniProt`, `COSMIC v3.4`, `GEO GSE130727` & `GSE20236`, `HAGR CellAge v3` & `AnAge`, `NCBI rCRS`) and **5 real human cryo-EM/X-ray atomic structures (`7BG9`, `7TRD`, `6TNY`, `9B8T`, `4ZTZ`)**.
- **3 pure-Python full-lifecycle aging simulators** (`telomere_engine.py`, `polymerase_engine.py`, `coupled_aging_engine.py`) testing novel falsifiable theories including **Synchronized Tissue Collapse (STC)**, **`TERT(Y707)` Nucleo-Mitochondrial Shuttle Tipping**, **Anti-Mutator Proofreading Idling Cliff**, and **`Pol γ`/`TK2` mtDNA Deletion Timing Sign-Flip**.
- **Blind multi-model empirical benchmark (`GPT-6.2 Sol` 76.2% Extreme, `Gemini 4 Carbon` 71.4% Extreme / 86.4% Frontier, `Grok 4.6` 57.1% Extreme / 60% `TeloBench-Extreme`)** proving that heavy-tailed 92-end senescence (`0/3` passed), phase-transition cliffs, and real human experimental data remain wide open for frontier AI.

## 3. How Impetus Funding Accelerates Aging Research
- **Curate & release AI-ready unpublished/newly harmonized aging datasets** for **v1.0**: combinatorial `TERT`/`TERC`/shelterin DMS functional variant atlases, `POLE`/`POLD1`/`POLG` kinetic & double-mutant epistasis tables, single-fiber mtDNA deletion + COX histology cohorts, longitudinal senescence/SASP clearance kinetics, and multi-organ human aging trajectories.
- Keep **100% of open simulators, datasets, and deterministic conservation/anti-overclaim checkers Apache-2.0**, with sealed wet-lab holdouts so AI labs and longevity biotech teams can rigorously falsify interventions instead of scaling hype.
