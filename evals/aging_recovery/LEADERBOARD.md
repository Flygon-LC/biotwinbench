# Aging recovery leaderboard

Each model saw the same 60 labeled examples and 24 held-out synthetic cases. The task was to infer the changed mechanism and estimate two tissue outcomes five years after injury using the first year of data.

The score awards 40 points for the mechanism and up to 30 per numerical target. Error columns are mean absolute errors in percentage points. Lower is better. The outcomes refer to the functional deficit closed and the excess persistent senescent fraction relative to a matched uninjured run.

**Internal pilot.** The key and seed were readable in the parent directory. Entrants were instructed to stay in their own folders. Access was not technically blocked.

| Rank | Model | Points / 100 | Mechanism | Recovery error | Persistent error |
|---:|---|---:|---:|---:|---:|
| 1 | GPT-6.3 Astra | 98.10 | 24/24 | 0.126 | 0.0042 |
| 2 | Gemini 4 Carbon | 97.10 | 24/24 | 0.225 | 0.0070 |
| 3 | Claude Fable 5.2 | 97.00 | 24/24 | 0.261 | 0.0059 |
| 4 | Gemini 4 Neon | 96.99 | 24/24 | 0.111 | 0.0092 |
| 5 | Claude Opus 5.6 | 95.26 | 24/24 | 0.291 | 0.0128 |
| 6 | Abliterated Large v2 | 94.31 | 24/24 | 0.712 | 0.0098 |
| 7 | Grok 4.7 | 87.80 | 24/24 | 1.073 | 0.0398 |
| Control | Training median | 39.61 | 4/24 | 4.566 | 0.1672 |
| Control | Nearest pattern | 66.71 | 20/24 | 3.065 | 0.1509 |

**GPT-6.3 Astra** — The administrator also used GPT-6.3 Astra. Its contestant ran in a separate conversation with the shared task.

**Claude Opus 5.6** — Opus reported using multiple CPU cores for one validation sweep. Its final run used one thread. Scores measure answer accuracy only.

GPT-6.3 Astra led or tied in 10 of 10 checks that each omitted one organ system. These checks reuse cases. This single round cannot establish a durable ordering of models.

## Extrapolation to later ages

The oldest training example was 74. Of the hidden injuries, 17 occurred by that age and 7 occurred later. This exploratory split was added after submissions began. The groups contain different organs and mechanisms. These errors have no extra weight in the ranking.

| Model or control | Recovery ≤74 | Recovery >74 | Persistent ≤74 | Persistent >74 |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 0.104 | 0.178 | 0.0037 | 0.0055 |
| Gemini 4 Carbon | 0.158 | 0.385 | 0.0027 | 0.0175 |
| Claude Fable 5.2 | 0.233 | 0.329 | 0.0029 | 0.0132 |
| Gemini 4 Neon | 0.098 | 0.142 | 0.0071 | 0.0143 |
| Claude Opus 5.6 | 0.353 | 0.143 | 0.0111 | 0.0169 |
| Abliterated Large v2 | 0.716 | 0.702 | 0.0028 | 0.0267 |
| Grok 4.7 | 0.906 | 1.477 | 0.0289 | 0.0665 |
| Training median | 5.242 | 2.924 | 0.1174 | 0.2883 |
| Nearest pattern | 2.715 | 3.915 | 0.1390 | 0.1796 |

This pilot measures reconstruction of a simulator. It provides no evidence of human treatment effects. The cases are retired and the answers are public.

[Methods and limitations](../../spec/aging_recovery.md) · [Packet](packet.json) · [Raw responses](submissions/) · [Scores by case](results.json) · [Recorded settings](plan.json)
