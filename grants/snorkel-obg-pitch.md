# Grant Proposal — Snorkel AI Open Benchmarks Grants ($30M)

**Target Portal:** `https://benchmarks.snorkel.ai` (Track: **New Benchmark Proposal — Scientific Agents & Discovery**)  
**Public Repo (Live):** `https://github.com/Flygon-LC/biotwinbench`  
**Live Interactive Leaderboard:** `https://flygon-lc.github.io/biotwinbench/`  
**Date:** December 20, 2026

---

## 1. Pitch Overview
Extending the containerized, deterministic workflow ethos of *Terminal-Bench-Science*, **BioTwinBench** evaluates autonomous scientific agents and biological foundation models across **five live biological layers** (`TeloBench` L0, `PolFidelityBench` L0, `MitoBench` L2, `SenescenceBench` L3, `CouplingBench` L5/L6, plus `BioTwinBench-Hard` — **60 verified tasks** already live and open-source under Apache-2.0, with native **UK AISI `inspect_ai` / Harbor** export built in).

## 2. Why Our Empirical Red-Team Data Proves Readiness
We ran a zero-author-overlap blind evaluation across 5 independent model families (**Gemini 4 Carbon** 59/60, **Grok 4.6** 59/60, **GPT-6.2 Sol** 58/60, **Abliterated GLM-5.3** 57/60, **Claude Sonnet 5.5** 0/60 due to `[bio]` false-positive safeguard block, **Naive Baseline** 0/60). Our own red-teaming immediately surfaced three actionable engineering lessons:
1. Caught and fixed negated-disclaimer false positives in `forbid` regexes and brittle hidden keyword rules in v0.1 (`grader.py` now uses clause-scoped negation detection).
2. Exposed that explicit-formula bio tasks saturate quickly under Python execution — pinpointing **blind experimental mutagenesis holdouts, raw multi-file bioinformatics sandboxes (PacBio/ONT FASTQ, duplex-seq BAM/VCF), and ill-conditioned inverse ODEs** (like `hard_h3`, missed by all 4 frontier models) as the true un-saturated frontier for v1.0.
3. Demonstrated hard-fail physical conservation and epistemic anti-overclaim auditing (0/60 adversarial pass across all 6 suites).

## 3. What Snorkel OBG Support Unlocks
- Scaling from 60 seed tasks to **200+ containerized multi-turn Terminal-Bench-Science / Harbor tasks** operating on real raw sequencing, respirometry, single-cell senescence, and CellML/Pulse organ simulation files.
- **Snorkel Open Benchmarks Red Team** review of private holdouts, shortcut resistance, and contamination audits.
- Open Apache-2.0 release across Hugging Face, GitHub, and Snorkel partner ecosystems (Prime Intellect, PyTorch, Harbor).
