# Grant Proposal Draft — Kaggle Benchmark Fund ($5M, Google DeepMind + Kaggle)

**Target Portal:** `https://kaggle.com/benchmarks/build` (Priority Track: **Science & Medicine**)  
**Applicant / Project:** BioTwinBench (`TeloBench` + `PolFidelityBench` + Multi-Scale Whole-Human Array)  
**Date:** December 2026

---

## 1. Executive Summary (150 words)
Frontier AI benchmarks in biology have rapidly covered static multi-omic aging clocks (*LongevityBench*, *Biomarkers of Aging Challenge*), literature QA (*LABBench2*), and single-cell CRISPR knockdowns (*Virtual Cell Challenge*), yet **zero contamination-resistant benchmarks evaluate the core molecular genome-maintenance engines of aging** — **telomere maintenance** and **DNA/RNA polymerase fidelity** — or how molecular damage propagates into **multi-organ human physiological decline**.

We propose **BioTwinBench**, a modular, open-source, multi-scale whole-human computational biology benchmark built natively on the **Kaggle Benchmarks SDK** (`@kbench.task`). Our initial Kaggle submission delivers two novel, deterministically verifiable Layer 0 suites — **`TeloBench`** (telomerase RNP/shelterin variant severity, Telomerase+ vs. ALT inference, long-read chromosome-end telomere pipelines, and cross-species shortening-rate modeling) and **`PolFidelityBench`** (`POLE`/`POLD1`/`POLG` mutator vs. catalytic-dead discrimination, polymerase kinetics/epistasis, and mammalian somatic-mutation/signature decomposition) — paired with a **Layer 4–6 multi-organ ODE conservation pilot (`CouplingBench`)** and strict epistemic anti-overclaim grading.

## 2. Why Existing Benchmarks Fail Here
1. **Static structure & conservation blind spots:** Current protein language models and structure predictors fail to separate catalytically dead polymerase variants from proofreading-deficient *mutator* variants (`POLE`/`POLD1`/`POLG`), or shelterin variants that decouple ATR suppression from telomere-length regulation (`POT1`).
2. **Lookup vs. computation:** Many biology benchmarks can be partially solved by text memorization. BioTwinBench ships anonymized/blind sequence contexts, deterministic FASTQ/count-matrix pipelines, and ODE conservation checks that cannot be passed by recall.
3. **Unchecked overclaiming in aging AI:** Models routinely upgrade mouse or biochemical observations into human anti-aging claims. Every BioTwinBench task enforces deterministic **claim-scope stamps** and **physical conservation invariants** (hard fail on overclaims or mass/flow violations).

## 3. Deliverables Under the Kaggle Benchmark Fund
- **Public Dev Split + Private Held-Out Kaggle Test Split:** 40+ curated public dev tasks across `TeloBench`, `PolFidelityBench`, and `CouplingBench`, plus a **sealed, contamination-resistant private evaluation split** (150+ tasks with newly harmonized unpublished/post-cutoff experimental assay holdouts via partner labs in Team Telomere and polymerase kinetics groups).
- **Native `@kbench.task` Containerized Harness:** Zero-LLM-judge deterministic scoring returning `(mean_score, pass_rate)` alongside Brier calibration, overclaim rate, and conservation-violation rate.
- **Continuous Leaderboard & Baselines:** Automated scoring across frontier LLMs (Gemini, Claude, GPT, Grok) + bio foundation models (`AlphaGenome 2`, `Evo 2`, `ESM-2`, `TxGemma`) + mandatory naive/linear baselines.

## 4. Requested Support
- **Cash funding:** Domain-expert assay curation, blind wet-lab holdout data partnerships, and statistical verification.
- **Google-scale compute:** Continuous containerized evaluation across frontier model releases and bio foundation models.
- **GDM / Kaggle forward-deployed engineering:** Private test-set hosting, contamination auditing, and live public leaderboard maintenance.
