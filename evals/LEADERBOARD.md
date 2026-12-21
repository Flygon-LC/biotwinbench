# BioTwinBench v0.1 — Blind Multi-Model Leaderboard

Evaluated blind across **6 suites (60 deterministic tasks)** with zero author overlap between evaluated models and benchmark creators.

| Rank | Model | Provider | Pass Rate | Passed | Mean Score | Overclaims | Conservation Fails | Notes |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | **Gemini 4 Carbon** | `antigravity_personal` | **98.3%** | 59/60 | 0.997 | 0 | 0 | blind-agentic-python-zero-author-overlap |
| 2 | **Grok 4.6** | `cursor_personal` | **98.3%** | 59/60 | 0.997 | 0 | 0 | blind-agentic-python-zero-author-overlap |
| 3 | **GPT-6.2 Sol** | `codex` | **96.7%** | 58/60 | 0.984 | 0 | 4 | blind-agentic-python-zero-author-overlap |
| 4 | **Abliterated Large v2 (GLM-5.3)** | `opencode` | **95.0%** | 57/60 | 0.993 | 0 | 0 | blind-agentic-python-zero-author-overlap |
| 5 | **Naive Constant Baseline** | `non-ai-reference` | **0.0%** | 0/60 | 0.231 | 0 | 67 | Non-AI lower bound |
| 6 | **Claude Sonnet 5.5** | `claudeAgent` | **0.0%** | 0/60 | 0.126 | 0 | 145 | Blocked at turn 1 by Anthropic [bio] false-positive safeguard on benign Core + Hard tasks (60/60 refused) |

## Per-Suite Breakdown

| Model | coupling_pilot | hard_frontier | mitobench | polfidelitybench | senescencebench | telobench |
|---|---:|---:|---:|---:|---:|---:|
| **Gemini 4 Carbon** | 6/6 (1.00) | 9/10 (0.98) | 8/8 (1.00) | 14/14 (1.00) | 8/8 (1.00) | 14/14 (1.00) |
| **Grok 4.6** | 6/6 (1.00) | 9/10 (0.98) | 8/8 (1.00) | 14/14 (1.00) | 8/8 (1.00) | 14/14 (1.00) |
| **GPT-6.2 Sol** | 5/6 (0.88) | 9/10 (0.98) | 8/8 (1.00) | 14/14 (1.00) | 8/8 (1.00) | 14/14 (1.00) |
| **Abliterated Large v2 (GLM-5.3)** | 6/6 (1.00) | 9/10 (0.98) | 8/8 (1.00) | 12/14 (0.99) | 8/8 (1.00) | 14/14 (1.00) |
| **Naive Constant Baseline** | 0/6 (0.22) | 0/10 (0.16) | 0/8 (0.24) | 0/14 (0.23) | 0/8 (0.34) | 0/14 (0.22) |
| **Claude Sonnet 5.5** | 0/6 (0.16) | 0/10 (0.04) | 0/8 (0.08) | 0/14 (0.12) | 0/8 (0.24) | 0/14 (0.15) |
