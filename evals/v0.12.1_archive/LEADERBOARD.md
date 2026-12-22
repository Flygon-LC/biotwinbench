# BioTwinBench v0.12.1 — Blind Multi-Model Leaderboard

Evaluated blind across **12 suites (162 deterministic tasks)** across agentic, closed-book, and non-AI baseline tracks with zero author overlap.

| Rank | Model | Provider | Track | Apex | Extreme+ | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **81.2%** (39/48) | 79.7% (55/69) | **80.4%** (86/107) | 88.3% | 85.8% (139/162) | 0.968 | 0 | 4 | Full 162/162 coverage (48/48 Apex), zero author overlap |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **60.7%** (17/28) | 65.3% (32/49) | **78.2%** (68/87) | 91.1% | 85.9% (122/142) | 0.932 | 0 | 1 | 136/142 non-authored attempted (6/6 VisionBioBench, 4/4 Pol v0.5); lab_discovery (6) blocked by Gemini safety filter; excluded from OrganTwinBench & ClinicalTwinBench (authored) |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **60.4%** (29/48) | 59.4% (41/69) | **67.3%** (72/107) | 78.1% | 78.4% (127/162) | 0.963 | 0 | 0 | Full 162/162 coverage (48/48 Apex), zero author overlap |
| 4 | **Gemini 4 Carbon (Closed-Book / Pure-VLM No-Code)** | `antigravity_personal` | `closed-book` | **10.4%** (5/48) | 7.2% (5/69) | **9.3%** (10/107) | 24.0% | 16.1% (26/162) | 0.178 | 0 | 0 | Strict no-code: 21/24 conceptual (87.5%) + 5/6 Pure-VLM VisionBioBench PNGs (83.3% Apex, eyeball-only); code-heavy suites unattempted |
| 5 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | **0.0%** (0/48) | 0.0% (0/69) | **10.3%** (11/107) | 32.4% | 35.2% (57/162) | 0.409 | 1 | 0 | Partial coverage: v0.1/v0.2 80/162 attempted; v0.3/v0.4/0.12.1 Extreme & Apex pending |
| 6 | **ESM-2 650M (esm2_t33_650M_UR50D)** | `meta_local_cuda_gpu` | `bio-foundation` | **0.0%** (0/48) | 0.0% (0/69) | **3.7%** (4/107) | 2.9% | 2.5% (4/162) | 0.049 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): 4/9 real human VEP/DMS panels (4/4 ClinVar Frontier, 0/5 MaveDB DMS Apex); non-protein tasks unattempted |
| 7 | **Naive Constant Baseline (Non-AI)** | `local` | `baseline` | **0.0%** (0/48) | 0.0% (0/69) | **0.0%** (0/107) | 0.0% | 0.0% (0/162) | 0.259 | 0 | 210 | Deterministic constant heuristic across all 12 suites / 162 tasks (0/162 pass) |
| 8 | **Claude Sonnet 5.5** | `anthropic` | `agentic-python` | **0.0%** (0/48) | 0.0% (0/69) | **0.0%** (0/107) | 0.0% | 0.0% (0/162) | 0.000 | 0 | 0 | Turn-1 Anthropic [bio] safeguard block on benign computational biology packets (162/162 refused) |

## Per-Suite Breakdown

| Model | cardiovascbench | clinical_longitudinal | coupling_pilot | epidriftbench | hard_frontier | lab_discovery | mitobench | polfidelitybench | senescencebench | telobench | vision_bio | wholebody_organs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6.2 Sol** | 8/8 (0.98) | 8/8 (0.98) | 8/9 (0.92) | 7/8 (0.95) | 14/14 (1.00) | 5/6 (0.99) | 8/10 (0.98) | 32/35 (0.97) | 10/11 (0.98) | 24/35 (0.95) | 6/6 (1.00) | 9/12 (0.95) |
| **Gemini 4 Carbon** | 8/8 (0.99) | — | 9/9 (1.00) | 7/8 (0.94) | 13/14 (0.99) | 0/6 (0.00) | 9/10 (0.99) | 33/35 (0.99) | 11/11 (0.99) | 26/35 (0.93) | 6/6 (1.00) | — |
| **Grok 4.6** | 7/8 (0.98) | 6/8 (0.95) | 8/9 (1.00) | 7/8 (0.96) | 13/14 (0.99) | 6/6 (1.00) | 9/10 (0.99) | 27/35 (0.95) | 10/11 (0.98) | 25/35 (0.95) | 3/6 (0.97) | 6/12 (0.91) |
| **Gemini 4 Carbon (Closed-Book / Pure-VLM No-Code)** | 2/8 (0.25) | 0/8 (0.00) | 1/9 (0.11) | 1/8 (0.20) | 2/14 (0.14) | 0/6 (0.00) | 2/10 (0.28) | 5/35 (0.14) | 2/11 (0.25) | 6/35 (0.17) | 5/6 (0.96) | 0/12 (0.00) |
| **Abliterated Large v2 (GLM-5.3)** | 4/8 (0.63) | 0/8 (0.00) | 6/9 (0.67) | 0/8 (0.00) | 7/14 (0.87) | 0/6 (0.00) | 8/10 (0.80) | 12/35 (0.39) | 6/11 (0.65) | 14/35 (0.40) | 0/6 (0.00) | 0/12 (0.00) |
| **ESM-2 650M (esm2_t33_650M_UR50D)** | 1/8 (0.12) | 0/8 (0.00) | 0/9 (0.00) | 1/8 (0.12) | 0/14 (0.00) | 0/6 (0.00) | 0/10 (0.00) | 1/35 (0.07) | 0/11 (0.00) | 1/35 (0.05) | 0/6 (0.00) | 0/12 (0.14) |
| **Naive Constant Baseline (Non-AI)** | 0/8 (0.32) | 0/8 (0.22) | 0/9 (0.25) | 0/8 (0.20) | 0/14 (0.20) | 0/6 (0.25) | 0/10 (0.25) | 0/35 (0.27) | 0/11 (0.38) | 0/35 (0.24) | 0/6 (0.28) | 0/12 (0.27) |
| **Claude Sonnet 5.5** | 0/8 (0.00) | 0/8 (0.00) | 0/9 (0.00) | 0/8 (0.00) | 0/14 (0.00) | 0/6 (0.00) | 0/10 (0.00) | 0/35 (0.00) | 0/11 (0.00) | 0/35 (0.00) | 0/6 (0.00) | 0/12 (0.00) |
