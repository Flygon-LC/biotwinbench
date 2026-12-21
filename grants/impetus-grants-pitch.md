# Grant Proposal Draft — Impetus Grants ($15M AI-Enabling Aging Datasets)

**Target Portal:** `https://norn.group` (Initiative: **AI-Enabling Datasets for Aging Research**)  
**Project:** BioTwinBench — Machine-Readable Genome-Maintenance & Multi-Organ Aging Benchmark Datasets  
**Date:** December 2026

---

## 1. The Bottleneck
AI for aging has plenty of hypothesis generators and blood/epigenetic clock regressions (*LongevityBench*, *Biolearn*, *OpenAge*), but lacks **machine-readable, cross-scale ground-truth datasets linking molecular genome maintenance to cellular senescence and multi-organ decline**. Without falsifiable, mechanistic benchmarks, AI accelerates plausible stories rather than testable longevity interventions.

## 2. What We Are Building
**BioTwinBench** is an open-source (Apache-2.0) multi-scale computational benchmark array designed to make human aging mechanisms quantitatively testable across 7 biological layers (molecular machinery → epigenome → organelles → cellular senescence → 10 organ systems → cross-organ coupling → epistemic/physical guardrails).

Our immediate dataset & benchmark deliverables fill two glaring gaps in aging biology:
1. **`TeloBench`:** Harmonized, ML-ready benchmark dataset of telomerase RNP (`TERT`/`TERC`) & shelterin (`POT1`/`TINF2`/`ACD`/`TRF1`/`TRF2`) functional variant effects, Telomerase+ vs. ALT genomic signatures, chromosome-end long-read telomere tail distributions, and cross-species shortening-rate scaling.
2. **`PolFidelityBench`:** Harmonized functional mutator & kinetic dataset covering human nuclear proofreading polymerases (`POLE`/`POLD1`), mitochondrial DNA polymerase gamma (`POLG`, the direct genetic driver of mtDNA mutator aging), RNA polymerase active-site epistasis, and cross-species mammalian somatic mutation accumulation.
3. **`CouplingBench` (Multi-Organ Bridge):** Standardized, conservation-checked longitudinal physiological datasets bridging molecular damage rates to senescence/inflammaging and coupled organ function (cardiorenal, metabolic/GLP-1, hepatic/renal PBPK).

## 3. Why Impetus Grants Is the Ideal Catalyst
- **Fast, open-science execution:** Working v0.1 harness, validator, Docker container, and 30+ verified seed tasks are already built and deterministically tested.
- **Zero duplication:** Explicitly maps and complements (rather than repeats) *LongevityBench*, *Biomarkers of Aging Challenge*, *SMaHT*, *PolED*, and *The Telomerase Database*.
- **Direct aging impact:** Establishes open, leak-resistant ground truth that lets every lab, bio foundation model (`AlphaGenome 2`, `Evo 2`, `ESM-2`), and AI scientist prove whether it actually understands telomere maintenance, polymerase fidelity, and multi-organ aging dynamics.
