# Aging recovery leaderboard · Round 2

Each model saw the same 60 labeled examples and 24 held-out synthetic cases. The task was to infer the changed mechanism and estimate two tissue outcomes five years after injury using the first year of data. The simulator includes immune workload and replicative stress. Only the pre-injury state and the one-year difference from a matched peer were provided. Scores belong to this round alone.

The score awards 40 points for the mechanism and up to 30 per numerical target. Error columns are mean absolute errors in percentage points. Lower is better. The outcomes refer to the functional deficit closed and the excess persistent senescent fraction relative to a matched uninjured run.

**Internal pilot.** Entrants worked in separate folders on one shared host. The key and seed stayed off the shared filesystem during collection. Isolation relied on instructions. Several entrants exceeded the five-minute soft target. We rank answer accuracy only, without enforcing equal compute.

| Rank | Model | Points / 100 | Mechanism | Recovery error | Persistent error |
|---:|---|---:|---:|---:|---:|
| 1 | GPT-6.3 Astra | 94.00 | 24/24 | 0.328 | 0.0268 |
| 2 | Claude Opus 5.6 | 93.67 | 24/24 | 0.376 | 0.0211 |
| 3 | Gemini 4 Neon | 93.52 | 24/24 | 0.182 | 0.0323 |
| 4 | Claude Fable 5.2 | 93.49 | 24/24 | 0.784 | 0.0143 |
| 5 | Gemini 4 Carbon | 92.42 | 24/24 | 0.500 | 0.0378 |
| 6 | Grok 4.7 | 81.70 | 22/24 | 0.945 | 0.1001 |
| 7 | Abliterated Large v2 | 75.54 | 19/24 | 1.965 | 0.0696 |
| Control | Training median | 30.79 | 4/24 | 7.937 | 0.3906 |
| Control | Nearest pattern | 54.30 | 12/24 | 1.918 | 0.2991 |

**GPT-6.3 Astra** — The administrator also used GPT-6.3 Astra. The contestant had a fresh conversation.

**Claude Opus 5.6** — Opus reported multiple CPU threads for about 23 seconds during exploratory fitting. The final fit used one thread. A separate Opus session reviewed the software before scoring.

**Claude Fable 5.2** — Fable used unlabeled test inputs to refit its estimates, which the rules allowed.

GPT-6.3 Astra led or tied in 9 of 10 checks that each omitted one organ system. These checks reuse cases. This single round cannot establish a durable ordering of models.

## Extrapolation to later ages

The oldest training example was 74. Of the hidden injuries, 19 occurred by that age and 5 occurred later. The age split was planned before testing. The groups contain different organs and mechanisms. These errors have no extra weight in the ranking.

| Model or control | Recovery ≤74 | Recovery >74 | Persistent ≤74 | Persistent >74 |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 0.068 | 1.315 | 0.0066 | 0.1036 |
| Claude Opus 5.6 | 0.149 | 1.236 | 0.0095 | 0.0652 |
| Gemini 4 Neon | 0.152 | 0.296 | 0.0133 | 0.1044 |
| Claude Fable 5.2 | 0.326 | 2.523 | 0.0068 | 0.0427 |
| Gemini 4 Carbon | 0.211 | 1.599 | 0.0094 | 0.1457 |
| Grok 4.7 | 0.766 | 1.621 | 0.0463 | 0.3043 |
| Abliterated Large v2 | 0.955 | 5.802 | 0.0741 | 0.0526 |
| Training median | 5.627 | 16.717 | 0.2952 | 0.7531 |
| Nearest pattern | 1.733 | 2.620 | 0.2640 | 0.4328 |

This pilot measures reconstruction of a simulator. It provides no evidence of human treatment effects. The cases are retired and the answers are public.

[Methods and limitations](../../spec/aging_recovery_v2.md) · [Packet](packet.json) · [Raw responses](submissions/) · [Scores by case](results.json) · [Recorded settings](plan.json)
