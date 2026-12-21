# Grant Proposal — Impetus Grants ($15M AI-Enabling Aging Datasets)

**Target Portal:** `https://norn.group` (Initiative: **AI-Enabling Datasets for Aging Research**)  
**Public Repo (Live):** `https://github.com/Flygon-LC/biotwinbench`  
**Live Interactive Leaderboard:** `https://flygon-lc.github.io/biotwinbench/`  
**Date:** December 20, 2026

---

## 1. The Bottleneck
Aging biology now has multi-omic clock benchmarks (*LongevityBench*, *Biomarkers of Aging Challenge*, *OpenAge*), but still lacks **open, machine-readable, multi-scale datasets and falsifiable benchmarks linking molecular genome maintenance (telomeres, polymerases, mtDNA) to cellular senescence and multi-organ functional decline**.

## 2. What Is Already Live (Zero Vaporware)
We built and open-sourced **BioTwinBench v0.1** (Apache-2.0):
- A complete **7-layer, 30-sub-benchmark whole-human computational biology registry** (`spec/registry.json`, covering all 10 major organ systems and wrapping existing external suites so zero work is duplicated).
- **6 executable deterministic suites (60 verified tasks)** across 5 biological layers: **`TeloBench`** (L0), **`PolFidelityBench`** (L0), **`MitoBench`** (L2), **`SenescenceBench`** (L3), **`CouplingBench`** (L5/L6), and **`BioTwinBench-Hard`** (inverse ODEs, Simpson's paradox, immortal-time bias, BH-FDR multiplicity, saturable PBPK, constrained Pareto dosing).
- **Real 5-model blind pilot evaluation** showing that while Python-equipped frontier models ace clean explicit formulas (95–98%), they fail on sloppy biological inverse-identifiability (`hard_h3`), and benign aging tasks trigger 100% false-positive `[bio]` refusals on Claude Sonnet 5.5.

## 3. How Impetus Funding Accelerates Aging Research
- **Curate & harmonize open AI-ready aging datasets** for **v1.0**: unpublished/newly compiled `TERT`/`TERC`/shelterin functional variant atlases, `POLE`/`POLD1`/`POLG` kinetic & mutator tables, single-fiber mtDNA WT-copy-number + COX datasets, longitudinal senescence/SASP clearance kinetics, and coupled multi-organ human longitudinal trajectories.
- Keep **100% of datasets, baselines, and deterministic checkers open (Apache-2.0)** with sealed private holdouts so AI labs, bio foundation models (`AlphaGenome 2`, `Evo 2`, `ESM-2`, `TxGemma`), and longevity biotech teams can rigorously falsify predictions instead of accelerating snake oil.
