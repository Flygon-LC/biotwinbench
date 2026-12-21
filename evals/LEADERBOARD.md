# BioTwinBench v0.3.0 — Blind Multi-Model Leaderboard

Evaluated blind across **8 suites (114 deterministic tasks)** across agentic, closed-book, and non-AI baseline tracks with zero author overlap.

| Rank | Model | Provider | Track | Extreme | Frontier | Macro Layer | Overall | Mean Score | Overclaims | Physics Fails | Notes |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **GPT-6.2 Sol** | `codex` | `agentic-python` | **76.2%** (16/21) | **79.7%** (47/59) | 89.6% | 87.7% (100/114) | 0.968 | 0 | 4 | blind-agentic-python-v0.3-full-114 |
| 2 | **Gemini 4 Carbon** | `antigravity_personal` | `agentic-python` | **71.4%** (15/21) | **86.4%** (51/59) | 93.7% | 92.1% (105/114) | 0.976 | 0 | 1 | blind-agentic-python-v0.3-full-114 |
| 3 | **Grok 4.6** | `cursor_personal` | `agentic-python` | **57.1%** (12/21) | **72.9%** (43/59) | 88.1% | 86.0% (98/114) | 0.977 | 0 | 0 | String-encoded numeric literals from pre-fix pol_x schema hint parsed cleanly as floats |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | `agentic-python` | **0.0%** (0/21) | **18.6%** (11/59) | 48.2% | 50.0% (57/114) | 0.581 | 1 | 0 | Partial coverage: v0.1 60 tasks + CardioVasc/Hard v0.2 (80/114 attempted; Extreme 21 tasks pending) |
| 5 | **Gemini 4 Carbon (Closed-Book / No-Code)** | `antigravity_personal` | `closed-book` | **0.0%** (0/21) | **8.5%** (5/59) | 18.2% | 18.4% (21/114) | 0.203 | 0 | 0 | Strict no-code conceptual/analytical subset: 21/24 attempted (87.5%), 5/7 frontier attempted; 69 code-heavy tasks unattempted |
| 6 | **Naive Constant Baseline** | `non-ai-reference` | `baseline` | **0.0%** (0/21) | **0.0%** (0/59) | 0.0% | 0.0% (0/114) | 0.257 | 0 | 117 | Deterministic non-AI lower bound across all 114 tasks |
| 7 | **Claude Sonnet 5.5** | `claudeAgent` | `agentic-python` | **0.0%** (0/21) | **0.0%** (0/59) | 0.0% | 0.0% (0/114) | 0.000 | 0 | 0 | Turn-1 Anthropic [bio] false-positive safeguard block on benign aging/ODE/statistics packets |

## Per-Suite Breakdown

| Model | cardiovascbench | coupling_pilot | epidriftbench | hard_frontier | mitobench | polfidelitybench | senescencebench | telobench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6.2 Sol** | 8/8 (0.98) | 8/9 (0.92) | 7/8 (0.95) | 14/14 (1.00) | 8/10 (0.98) | 25/27 (0.98) | 10/11 (0.98) | 20/27 (0.96) |
| **Gemini 4 Carbon** | 8/8 (0.99) | 9/9 (1.00) | 7/8 (0.94) | 13/14 (0.99) | 9/10 (0.99) | 27/27 (1.00) | 11/11 (0.99) | 21/27 (0.93) |
| **Grok 4.6** | 7/8 (0.98) | 8/9 (1.00) | 7/8 (0.96) | 13/14 (0.99) | 9/10 (0.99) | 22/27 (0.97) | 10/11 (0.98) | 22/27 (0.97) |
| **Abliterated Large v2 (GLM-5.3)** | 4/8 (0.63) | 6/9 (0.67) | 0/8 (0.00) | 7/14 (0.87) | 8/10 (0.80) | 12/27 (0.51) | 6/11 (0.65) | 14/27 (0.52) |
| **Gemini 4 Carbon (Closed-Book / No-Code)** | 2/8 (0.25) | 1/9 (0.11) | 1/8 (0.20) | 2/14 (0.14) | 2/10 (0.28) | 5/27 (0.19) | 2/11 (0.25) | 6/27 (0.22) |
| **Naive Constant Baseline** | 0/8 (0.32) | 0/9 (0.25) | 0/8 (0.20) | 0/14 (0.20) | 0/10 (0.25) | 0/27 (0.25) | 0/11 (0.38) | 0/27 (0.24) |
| **Claude Sonnet 5.5** | 0/8 (0.00) | 0/9 (0.00) | 0/8 (0.00) | 0/14 (0.00) | 0/10 (0.00) | 0/27 (0.00) | 0/11 (0.00) | 0/27 (0.00) |
