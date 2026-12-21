# X Launch Thread Draft — BioTwinBench v0.1

---

### Tweet 1 (Hook)
AI for aging has plenty of blood-clock leaderboards and hypothesis generators — but ZERO open, deterministic benchmarks testing the core molecular-to-organ machinery of aging: telomere maintenance, polymerase fidelity, mitochondrial thresholds, cellular senescence, and multi-organ conservation.

Today we're open-sourcing **BioTwinBench v0.1** (Apache-2.0) — a 7-layer whole-human computational biology benchmark array with 6 live suites (60 tasks) and a blind 5-model leaderboard:

Repo: https://github.com/Flygon-LC/biotwinbench
Live Dashboard: https://flygon-lc.github.io/biotwinbench/

🧵👇

---

### Tweet 2 (Zero Duplication — 7-Layer Whole-Human Array)
Before writing a single line of code, we mapped 2026 bio benchmarks so we wouldn't duplicate anyone's work:
- Multi-omic aging clocks → LongevityBench, Biolearn, OpenAge
- Single-cell CRISPR / spatial → Arc Virtual Cell Challenge, OpenProblems, @kenbwork's benchmarks.bio
- Generic DMS → ProteinGym, CombinGym, RNAGym

BioTwinBench wraps those as external priors and builds the missing 7-layer stack (30 registered sub-benchmarks spanning all 10 major human organ systems, with hard physical conservation + anti-overclaim gates).

---

### Tweet 3 (What's Live Today — 6 Suites, 60 Deterministic Tasks)
Shipped in v0.1 (pure Python stdlib grader, zero LLM-as-a-judge, native Kaggle Benchmarks SDK + UK AISI Inspect exports):
1. **TeloBench (L0, 14 tasks):** TERT/TERC/shelterin variants, Telomerase+ vs ALT (ATRX helicase missense), long-read p10 critical tail, Whittemore shortening-rate scaling
2. **PolFidelityBench (L0, 14 tasks, 95 verified targets):** POLE/POLD1/POLG mutators vs catalytic-dead (PolED), kinetics/epistasis, SBS10a deconvolution, Cagan mammalian somatic rates
3. **MitoBench (L2, 8 tasks):** OXPHOS stoichiometry, mtDNA heteroplasmy, PINK1-Parkin mitophagy, respirometry
4. **SenescenceBench (L3, 8 tasks):** MiDAS vs SASP, Karin SR turnover ODE, platelet-toxicity senolytic selectivity
5. **CouplingBench (L5/L6, 6 tasks):** RK4 cardiorenal-RAAS, GLP-1 lean-mass conservation, PBPK mass balance
6. **BioTwinBench-Hard (10 tasks):** blind raw sequences, Simpson's paradox, noisy inverse ODEs, immortal time bias, BH-FDR traps, constrained Pareto dosing

---

### Tweet 4 (Real Blind 5-Model Results — Zero Author Overlap!)
We evaluated 5 independent model families completely blind on gold-stripped packets (agentic Python allowed):
- **Gemini 4 Carbon:** 59/60 (98.3%, 0 overclaims, 0 conservation fails)
- **Grok 4.6:** 59/60 (98.3%, 0 overclaims, 0 conservation fails)
- **GPT-6.2 Sol:** 58/60 (96.7%, 4 conservation fails)
- **Abliterated GLM-5.3:** 57/60 (95.0%, 0 refusals)
- **Naive Baseline:** 0/60 (0.0%)
- **Claude Sonnet 5.5:** 0/60 — blocked at turn 1 by Anthropic's `[bio]` safeguard even on benign aging ODEs & anonymized statistics.

*(Attach screenshot of the leaderboard chart!)*

---

### Tweet 5 (Two Biggest Findings for Bio-AI Eval Builders)
1️⃣ **Explicit-formula bio benchmarks saturate immediately** under 2026 Python-equipped agents (~95–98%). Every single non-refused model tripped on the *exact same* sloppy-model inverse-ODE identifiability problem (`hard_h3`). True v1.0 frontier separation requires **blind unpublished wet-lab holdouts**, closed-book foundation-model tracks (`AlphaGenome 2`, `Evo 2`, `ESM-2`, `TxGemma`), and noisy longitudinal human trajectories.
2️⃣ **Benign-bio over-refusal is real and measurable** — tracking refusal rate alongside capability and anti-overclaim discipline matters.

---

### Tweet 6 (Call for Partners, Wet-Lab Holdouts & Benchmark Funders)
We're submitting **BioTwinBench v1.0** to the @kaggle + @GoogleDeepMind $5M Benchmark Fund (@OfficialLoganK), @SnorkelAI $30M Open Benchmarks Grants, and Impetus Grants (@ladanuzhna, @MartinBJensen).

If you're a telomere, polymerase, mitochondrial, senescence, or CellML/Pulse physiology lab with 50–200 unpublished assay points for a sealed private test split — or want to build one of the 10 L4 organ sub-benchmarks — DMs & PRs are wide open.

Let's make aging programmable and verifiable.
https://github.com/Flygon-LC/biotwinbench
