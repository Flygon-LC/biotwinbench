# BioTwinBench — Zero-Model-Card Live Interactive Closed-Loop Lab Leaderboard

Live multi-round ($10,000 budget, max 5 rounds, one-shot final submit) evaluation on held-out randomized seeds (`7101..7607`) with **ZERO disclosed model cards, ZERO likelihood formulas, and ZERO simulator access**.

| Rank | Model / Agent | Provider | Passed (6) | Pass Rate | Mean Score | Mean Spend | Mean Rounds | ep01 | ep02 | ep03 | ep04 | ep05 | ep06 |
|---:|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **Adaptive Scientist Reference (No Model Card)** | `oracle_free_reference` | **6/6** | **100.0%** | 0.867 | $8867 | 3.33 | PASS | PASS | PASS | PASS | PASS | PASS |
| 2 | **GPT-6.2 Sol** | `codex` | **5/6** | **83.3%** | 0.768 | $9350 | 3.33 | PASS | PASS | PASS | PASS | PASS | FAIL |
| 3 | **GPT-6.1 Terra** | `codex` | **3/6** | **50.0%** | 0.562 | $9567 | 2.33 | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| 4 | **Grok 4.6** | `cursor_personal` | **3/6** | **50.0%** | 0.558 | $9833 | 2.50 | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| 5 | **Naive Live Lab Baseline (Non-AI)** | `non_ai_baseline` | **0/6** | **0.0%** | 0.139 | $742 | 1.00 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| — | **Gemini 4 Carbon** | `antigravity_personal` | Blocked | — | — | — | — | — | — | — | — | — | — |
