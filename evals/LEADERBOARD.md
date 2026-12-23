# BioTwinBench v0.12.2 — Blind Multi-Model Leaderboard

**[BioTwinBench 2.1](linked_v21/LEADERBOARD.md)** combines linked follow-up across five human cohorts and the 2.0 pilot in equal shares. [Browse the current results](https://labs.flygonlc.com/aging/bench).

**[BioTwinBench 2.0 pilot](twin_v2/LEADERBOARD.md)** ranks forecasts across ten weighted components. [Browse the 2.0 results](https://labs.flygonlc.com/aging/bench#pilot-20).

**[Original BioTwinBench Overall](overall/LEADERBOARD.md)** covers the same 200 tasks for each model. [Explore all 18 suites](https://labs.flygonlc.com/aging/bench#suites-200). The historical runs below used varying coverage.

[Fibroblast simulations](https://github.com/Flygon-LC/biotwinbench/blob/main/evals/aging_passages/LEADERBOARD.md) compare predictions with newly sampled microscopy regions and published assays. [Interactive results](https://labs.flygonlc.com/aging/bench#passages)

[Executable aging simulations](https://github.com/Flygon-LC/biotwinbench/blob/main/evals/aging_simulation_v1/LEADERBOARD.md) compares original equations against human group measurements. [Interactive results](https://labs.flygonlc.com/aging/bench#simulation)

[Aging recovery · Round 3](https://github.com/Flygon-LC/biotwinbench/blob/main/evals/aging_recovery_v3/LEADERBOARD.md) ranks models separately on 28 matched synthetic injury cases. [Interactive results](https://labs.flygonlc.com/aging/bench#recovery)

The release contains **18 suites (200 deterministic tasks)** across multiple tracks. Denominators reflect each evaluation protocol. Compare scores only on shared tasks. Protein models cover 11 panels. Historical runs retain their original scope.

| Track rank | Model | Provider | Track | Apex | Extreme+ | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **85.9%** (67/78) | 83.8% (83/99) | **83.2%** (114/137) | 89.7% | 87.0% (167/192) | 0.971 | 0 | 4 | Prior run plus 30 new tasks. Trajectory and HPA excluded. |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **77.6%** (45/58) | 75.9% (60/79) | **82.0%** (96/117) | 91.2% | 87.2% (150/172) | 0.941 | 0 | 1 | Prior run plus 30 new tasks. Trajectory and HPA excluded. Lab blocked, organ and clinical suites excluded for authorship. |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **67.4%** (58/86) | 65.4% (70/107) | **69.7%** (101/145) | 78.8% | 78.0% (156/200) | 0.960 | 0 | 1 | All 200 tasks, including 6 trajectory and 2 HPA microscopy tasks. |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | **0.0%** (0/48) | 0.0% (0/69) | **10.3%** (11/107) | 32.4% | 35.2% (57/162) | 0.409 | 1 | 0 | Partial coverage: v0.1/v0.2 80/162 attempted; v0.3/v0.4/0.12.1 Extreme & Apex pending |
| 5 | **Claude Sonnet 5.5** | `anthropic` | `agentic-python` | **0.0%** (0/48) | 0.0% (0/69) | **0.0%** (0/107) | 0.0% | 0.0% (0/162) | 0.000 | 0 | 0 | Turn-1 Anthropic [bio] safeguard block on benign computational biology packets (162/162 refused) |
| 1 | **Gemini 4 Carbon (Closed-Book / Pure-VLM No-Code)** | `antigravity_personal` | `closed-book` | **10.4%** (5/48) | 7.2% (5/69) | **9.3%** (10/107) | 24.0% | 16.1% (26/162) | 0.178 | 0 | 0 | Strict no-code: 21/24 conceptual (87.5%) + 5/6 Pure-VLM VisionBioBench PNGs (83.3% Apex, eyeball-only); code-heavy suites unattempted |
| 1 | **ESM-2 150M (esm2_t30_150M_UR50D)** | `local_cuda_gpu` | `bio-foundation` | **28.6%** (2/7) | 28.6% (2/7) | **45.5%** (5/11) | 58.7% | 45.5% (5/11) | 0.855 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): 5/11 real human panels (3/4 ClinVar Frontier, 2/7 MaveDB DMS Apex, mean AUROC 0.814); non-protein tasks unattempted |
| 2 | **ESM-2 650M (esm2_t33_650M_UR50D)** | `meta_local_cuda_gpu` | `bio-foundation` | **14.3%** (1/7) | 14.3% (1/7) | **45.5%** (5/11) | 58.7% | 45.5% (5/11) | 0.879 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): 5/11 real human panels (4/4 ClinVar Frontier, 1/7 MaveDB DMS Apex, mean AUROC 0.844); non-protein tasks unattempted |
| 3 | **ESM-1v 650M (esm1v_t33_650M_UR90S_1)** | `local_cuda_gpu` | `bio-foundation` | **14.3%** (1/7) | 14.3% (1/7) | **27.3%** (3/11) | 20.6% | 27.3% (3/11) | 0.844 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): 3/11 real human panels (2/4 ClinVar Frontier, 1/7 MaveDB DMS Apex, mean AUROC 0.792); non-protein tasks unattempted |
| 4 | **ESM-2 35M (esm2_t12_35M_UR50D)** | `local_cuda_gpu` | `bio-foundation` | **14.3%** (1/7) | 14.3% (1/7) | **27.3%** (3/11) | 20.6% | 27.3% (3/11) | 0.803 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): 3/11 real human panels (2/4 ClinVar Frontier, 1/7 MaveDB DMS Apex, mean AUROC 0.739); non-protein tasks unattempted |
| 5 | **SaProt 650M (SaProt_650M_AF2)** | `local_cuda_gpu` | `bio-foundation` | **0.0%** (0/7) | 0.0% (0/7) | **0.0%** (0/11) | 0.0% | 0.0% (0/11) | 0.753 | 0 | 0 | Protein-LM specialist (NVIDIA GTX 1650 CUDA, zero-shot): 0/11 real human panels (0/4 ClinVar Frontier, 0/7 MaveDB DMS Apex, mean AUROC 0.663); non-protein tasks unattempted |
| 1 | **Naive Constant Baseline (Non-AI)** | `local` | `baseline` | **0.0%** (0/86) | 0.0% (0/107) | **0.0%** (0/145) | 0.0% | 0.0% (0/200) | 0.264 | 0 | 285 | All 200 tasks |

## Per-Suite Breakdown

| Model | cardiovascbench | clinical_longitudinal | coupling_pilot | ddrbench | ecmbench | epidriftbench | hard_frontier | lab_discovery | lysosome_er_bench | mitobench | polfidelitybench | proteostasisbench | senescencebench | stemnichebench | telobench | trajectorybench | vision_bio | wholebody_organs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6.2 Sol** | 8/8 (0.98) | 8/8 (0.98) | 8/9 (0.92) | 5/6 (0.96) | 6/6 (1.00) | 7/8 (0.95) | 14/14 (1.00) | 5/6 (0.99) | 6/6 (1.00) | 8/10 (0.98) | 32/35 (0.97) | 6/6 (0.98) | 10/11 (0.98) | 5/6 (0.99) | 24/35 (0.95) | — | 6/6 (1.00) | 9/12 (0.95) |
| **Gemini 4 Carbon** | 8/8 (0.99) | — | 9/9 (1.00) | 5/6 (0.95) | 6/6 (1.00) | 7/8 (0.94) | 13/14 (0.99) | 0/6 (0.00) | 6/6 (1.00) | 9/10 (0.99) | 33/35 (0.99) | 6/6 (0.98) | 11/11 (0.99) | 5/6 (0.99) | 26/35 (0.93) | — | 6/6 (1.00) | — |
| **Grok 4.6** | 7/8 (0.98) | 6/8 (0.95) | 8/9 (1.00) | 5/6 (0.94) | 4/6 (0.97) | 7/8 (0.96) | 13/14 (0.99) | 6/6 (1.00) | 6/6 (1.00) | 9/10 (0.99) | 27/35 (0.95) | 4/6 (0.83) | 10/11 (0.98) | 6/6 (1.00) | 25/35 (0.95) | 2/6 (0.92) | 5/8 (0.98) | 6/12 (0.91) |
| **Abliterated Large v2 (GLM-5.3)** | 4/8 (0.63) | 0/8 (0.00) | 6/9 (0.67) | — | — | 0/8 (0.00) | 7/14 (0.87) | 0/6 (0.00) | — | 8/10 (0.80) | 12/35 (0.39) | — | 6/11 (0.65) | — | 14/35 (0.40) | — | 0/6 (0.00) | 0/12 (0.00) |
| **Claude Sonnet 5.5** | 0/8 (0.00) | 0/8 (0.00) | 0/9 (0.00) | — | — | 0/8 (0.00) | 0/14 (0.00) | 0/6 (0.00) | — | 0/10 (0.00) | 0/35 (0.00) | — | 0/11 (0.00) | — | 0/35 (0.00) | — | 0/6 (0.00) | 0/12 (0.00) |
| **Gemini 4 Carbon (Closed-Book / Pure-VLM No-Code)** | 2/8 (0.25) | 0/8 (0.00) | 1/9 (0.11) | — | — | 1/8 (0.20) | 2/14 (0.14) | 0/6 (0.00) | — | 2/10 (0.28) | 5/35 (0.14) | — | 2/11 (0.25) | — | 6/35 (0.17) | — | 5/6 (0.96) | 0/12 (0.00) |
| **ESM-2 150M (esm2_t30_150M_UR50D)** | 1/1 (0.92) | — | — | 1/1 (0.87) | — | 1/1 (0.86) | — | — | — | — | 2/3 (0.86) | 0/1 (0.84) | — | — | 0/2 (0.83) | — | — | 0/2 (0.84) |
| **ESM-2 650M (esm2_t33_650M_UR50D)** | 1/1 (0.95) | — | — | 1/1 (0.90) | — | 1/1 (0.95) | — | — | — | — | 1/3 (0.85) | 0/1 (0.86) | — | — | 1/2 (0.88) | — | — | 0/2 (0.85) |
| **ESM-1v 650M (esm1v_t33_650M_UR90S_1)** | 1/1 (0.95) | — | — | 0/1 (0.83) | — | 0/1 (0.88) | — | — | — | — | 1/3 (0.80) | 1/1 (0.88) | — | — | 0/2 (0.84) | — | — | 0/2 (0.83) |
| **ESM-2 35M (esm2_t12_35M_UR50D)** | 1/1 (0.87) | — | — | 1/1 (0.86) | — | 0/1 (0.86) | — | — | — | — | 1/3 (0.82) | 0/1 (0.81) | — | — | 0/2 (0.62) | — | — | 0/2 (0.86) |
| **SaProt 650M (SaProt_650M_AF2)** | 0/1 (0.82) | — | — | 0/1 (0.70) | — | 0/1 (0.82) | — | — | — | — | 0/3 (0.73) | 0/1 (0.81) | — | — | 0/2 (0.68) | — | — | 0/2 (0.79) |
| **Naive Constant Baseline (Non-AI)** | 0/8 (0.32) | 0/8 (0.22) | 0/9 (0.25) | 0/6 (0.35) | 0/6 (0.25) | 0/8 (0.20) | 0/14 (0.20) | 0/6 (0.25) | 0/6 (0.25) | 0/10 (0.25) | 0/35 (0.27) | 0/6 (0.34) | 0/11 (0.38) | 0/6 (0.23) | 0/35 (0.24) | 0/6 (0.26) | 0/8 (0.30) | 0/12 (0.27) |
