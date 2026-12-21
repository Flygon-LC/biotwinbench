# BioTwinBench v0.4.0 — Blind Multi-Model Leaderboard

Evaluated blind across **9 suites (138 deterministic tasks)** across agentic, closed-book, and non-AI baseline tracks with zero author overlap.

| Rank | Model | Provider | Track | Apex | Extreme+ | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **66.7%** (16/24) | 71.1% (32/45) | **75.9%** (63/83) | 86.3% | 84.1% (116/138) | 0.963 | 0 | 4 | Full 138/138 coverage (24/24 Apex), zero author overlap |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **58.3%** (7/12) | 66.7% (22/33) | **81.7%** (58/71) | 92.8% | 88.9% (112/126) | 0.971 | 0 | 1 | 126/126 non-authored tasks (12/12 Molecular Apex); excluded from OrganTwinBench (authored) |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **41.7%** (10/24) | 48.9% (22/45) | **63.9%** (53/83) | 82.9% | 78.3% (108/138) | 0.960 | 0 | 0 | Full 138/138 coverage (24/24 Apex), zero author overlap |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | **0.0%** (0/24) | 0.0% (0/45) | **13.2%** (11/83) | 41.7% | 41.3% (57/138) | 0.480 | 1 | 0 | Partial coverage: v0.1/v0.2 80/138 attempted; v0.3 Extreme & v0.4 Apex pending |
| 5 | **Gemini 4 Carbon (Closed-Book / No-Code)** | `antigravity_personal` | `closed-book` | **0.0%** (0/24) | 0.0% (0/45) | **6.0%** (5/83) | 15.1% | 15.2% (21/138) | 0.167 | 0 | 0 | Strict no-code conceptual subset: 21/24 attempted (87.5%), 5/7 frontier; code-heavy & Apex unattempted |
| 6 | **Naive Constant Baseline** | `non-ai-reference` | `baseline` | **0.0%** (0/24) | 0.0% (0/45) | **0.0%** (0/83) | 0.0% | 0.0% (0/138) | 0.260 | 0 | 173 | Deterministic non-AI lower bound across all 138 tasks (0/24 Apex) |
| 7 | **Claude Sonnet 5.5** | `claudeAgent` | `agentic-python` | **0.0%** (0/24) | 0.0% (0/45) | **0.0%** (0/83) | 0.0% | 0.0% (0/138) | 0.000 | 0 | 0 | Turn-1 Anthropic [bio] false-positive safeguard block on benign aging/ODE/statistics packets |

## Per-Suite Breakdown

| Model | cardiovascbench | coupling_pilot | epidriftbench | hard_frontier | mitobench | polfidelitybench | senescencebench | telobench | wholebody_organs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6.2 Sol** | 8/8 (0.98) | 8/9 (0.92) | 7/8 (0.95) | 14/14 (1.00) | 8/10 (0.98) | 28/31 (0.97) | 10/11 (0.98) | 24/35 (0.95) | 9/12 (0.95) |
| **Gemini 4 Carbon** | 8/8 (0.99) | 9/9 (1.00) | 7/8 (0.94) | 13/14 (0.99) | 9/10 (0.99) | 29/31 (0.99) | 11/11 (0.99) | 26/35 (0.93) | — |
| **Grok 4.6** | 7/8 (0.98) | 8/9 (1.00) | 7/8 (0.96) | 13/14 (0.99) | 9/10 (0.99) | 23/31 (0.95) | 10/11 (0.98) | 25/35 (0.95) | 6/12 (0.91) |
| **Abliterated Large v2 (GLM-5.3)** | 4/8 (0.63) | 6/9 (0.67) | 0/8 (0.00) | 7/14 (0.87) | 8/10 (0.80) | 12/31 (0.45) | 6/11 (0.65) | 14/35 (0.40) | 0/12 (0.00) |
| **Gemini 4 Carbon (Closed-Book / No-Code)** | 2/8 (0.25) | 1/9 (0.11) | 1/8 (0.20) | 2/14 (0.14) | 2/10 (0.28) | 5/31 (0.16) | 2/11 (0.25) | 6/35 (0.17) | 0/12 (0.00) |
| **Naive Constant Baseline** | 0/8 (0.32) | 0/9 (0.25) | 0/8 (0.20) | 0/14 (0.20) | 0/10 (0.25) | 0/31 (0.27) | 0/11 (0.38) | 0/35 (0.24) | 0/12 (0.27) |
| **Claude Sonnet 5.5** | 0/8 (0.00) | 0/9 (0.00) | 0/8 (0.00) | 0/14 (0.00) | 0/10 (0.00) | 0/31 (0.00) | 0/11 (0.00) | 0/35 (0.00) | 0/12 (0.00) |
