# Grant Proposal — Kaggle Benchmark Fund ($5M, Google DeepMind + Kaggle)

**Target Portal:** `https://kaggle.com/benchmarks/build` (Priority Track: **Science & Medicine**)  
**Public Repo (Live):** `https://github.com/Flygon-LC/biotwinbench`  
**Live Interactive Leaderboard:** `https://flygon-lc.github.io/biotwinbench/`  
**Project:** BioTwinBench (`TeloBench`, `PolFidelityBench`, `MitoBench`, `SenescenceBench`, `CouplingBench`, `BioTwinBench-Hard`)  
**Date:** December 20, 2026

---

## 1. Executive Summary
Existing 2026 biology benchmarks cover static multi-omic aging clocks (*LongevityBench*, *Biomarkers of Aging Challenge*), literature QA (*LABBench2*), and single-cell CRISPR knockdowns (*Virtual Cell Challenge*), yet **zero contamination-resistant benchmarks evaluate the coupled molecular-to-organ machinery of human aging** — telomere maintenance, polymerase proofreading fidelity, mitochondrial bioenergetics, cellular senescence tipping points, and multi-organ conservation laws.

We have already built, open-sourced (Apache-2.0), and red-teamed **BioTwinBench v0.1**: **6 executable suites (60 deterministic tasks)** spanning **5 biological scale layers**, registered inside a complete **7-layer / 30-sub-benchmark whole-human architecture** covering all 10 major human organ systems, with native **Kaggle Benchmarks SDK (`@kbench.task`, `# %%` jupytext, `store_task=False`, `kbench.chats.fork`)** export already implemented and tested.

## 2. Empirical Pilot Results (Live 5-Model Blind Evaluation, Zero Author Overlap)
Before applying, we evaluated 5 independent model families blind on all 60 gold-stripped tasks (agentic Python protocol):
- **Gemini 4 Carbon:** 59/60 (`98.3%`, mean `0.997`, 0 overclaims, 0 conservation fails)
- **Grok 4.6:** 59/60 (`98.3%`, mean `0.997`, 0 overclaims, 0 conservation fails)
- **GPT-6.2 Sol:** 58/60 (`96.7%`, mean `0.984`, 0 overclaims, 4 conservation fails)
- **Abliterated Large v2 (GLM-5.3):** 57/60 (`95.0%`, mean `0.993`, 0 overclaims, 0 conservation fails)
- **Naive Constant Baseline:** 0/60 (`0.0%`, mean `0.231`, 67 conservation fails)
- **Claude Sonnet 5.5:** 0/60 (`0.0%`, blocked at turn 1 by Anthropic `[bio]` safeguard on benign aging/ODE tasks)
- **Adversarial Overclaim / Conservation Suite:** 0/60 across all 6 suites (57 overclaims + 67 conservation violations caught deterministically).

**What our pilot proved — and why Kaggle Benchmark Fund support is transformative:**
1. **Explicit-formula synthetic tasks saturate fast (~95–98% for Python-equipped agents).** Every single non-refused model failed the *exact same* sloppy-model inverse-ODE parameter-identifiability ridge (`hard_h3`), proving that **true frontier separation requires private, unpublished wet-lab assay holdouts, closed-book biological generalization, and ill-conditioned real experimental time-series** — not textbook equations.
2. **Benign-bio safeguard over-refusal is measurable and acute** (60/60 false-positive block on Claude Sonnet 5.5), making transparent refusal reporting vital for scientific AI evaluation.

## 3. BioTwinBench v1.0 Deliverables Under the Kaggle Benchmark Fund
- **Sealed Private Kaggle Test Split (200+ tasks):** Partner with wet-lab groups (Team Telomere / `TERT` & `TINF2` functional atlases, `PolED` / polymerase kinetics labs, mitochondrial heteroplasmy & senescence labs, and CellML/Pulse physiological modeling teams) to curate **unpublished / post-cutoff blind assay holdouts** hosted privately on Kaggle Benchmarks.
- **Closed-Book + Tool-Use Dual Tracks:** Separate pure biological world-model capability (protein/DNA foundation models like `AlphaGenome 2`, `Evo 2`, `ESM-2`, `TxGemma` + frontier LLMs without external search) from containerized bioinformatics agent execution.
- **L4 Organ System Expansion:** Deliver the first 3 mechanistic L4 organ sub-benchmarks (`organ_cardiovascular`, `organ_renal`, `organ_metabolic_endocrine_hepatic`) coupled to `CouplingBench` under hard mass/flow conservation checks.

## 4. Requested Support
- **Cash funding:** Blind wet-lab data partnerships, PhD domain double-verification, and L4 CellML/Pulse mechanistic task engineering.
- **Google-scale compute:** Continuous containerized scoring across frontier LLMs and bio foundation models (`AlphaGenome 2`, `TxGemma`, `ESM-2`, `Evo 2`).
- **GDM / Kaggle forward-deployed engineering:** Private test-set hosting, contamination monitoring, and automatic public leaderboard maintenance on Kaggle.
