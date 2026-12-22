# Aging recovery leaderboard · Round 3

Each model saw the same 70 labeled examples and 28 held-out synthetic cases. Models chose among six mechanism changes and an unchanged setting, then estimated two outcomes five years after injury. They saw the initial state, differences from an uninjured peer after one and two years, and the injured tissue’s autophagy index at all three times. Scores belong to this round alone.

The score awards 40 points for the mechanism and up to 30 per numerical target. Error columns are mean absolute errors in percentage points. Lower is better. The outcomes refer to the functional deficit closed and the excess persistent senescent fraction relative to a matched uninjured run.

**Internal pilot.** Entrants worked in separate folders on one shared host. The key and seed stayed off the shared filesystem during collection. Isolation relied on instructions. Several entrants exceeded the five-minute soft target. We rank answer accuracy only, without enforcing equal compute.

| Rank | Model | Points / 100 | Mechanism | Recovery error | Persistent error |
|---:|---|---:|---:|---:|---:|
| 1 | GPT-6.3 Astra | 98.58 | 28/28 | 0.080 | 0.0034 |
| 2 | Gemini 4 Neon | 98.28 | 28/28 | 0.140 | 0.0032 |
| 3 | Claude Opus 5.6 | 98.16 | 28/28 | 0.170 | 0.0031 |
| 4 | Claude Fable 5.2 | 96.14 | 28/28 | 0.356 | 0.0072 |
| 5 | Gemini 4 Carbon | 95.80 | 28/28 | 0.147 | 0.0140 |
| 6 | Grok 4.7 | 86.13 | 26/28 | 0.403 | 0.0527 |
| 7 | Abliterated Large v2 | 84.02 | 26/28 | 1.249 | 0.0475 |
| Control | Training median | 29.27 | 4/28 | 7.070 | 0.4085 |
| Control | Nearest pattern | 48.62 | 12/28 | 2.550 | 0.3314 |

**GPT-6.3 Astra** — The administrator also used GPT-6.3 Astra. The contestant had a fresh conversation.

**Gemini 4 Neon** — Neon used unlabeled test inputs alongside training data to estimate normal clearance. The protocol allowed this.

**Grok 4.7** — The provider recorded the requested model but did not separately report the executed model ID.

**Abliterated Large v2** — The provider recorded the requested model but did not separately report the executed model ID.

**Gemini 4 Carbon** — Carbon flagged an age imbalance that we verified. All four unchanged cases were older than the oldest training example (73). Age and mechanism difficulty are intertwined in this draw.

## Correct predictions by mechanism

Each column groups cases by the true setting. A miss on an unchanged case means the model reported a change where there was none.

| Model or control | Unchanged | Impaired autophagy | Reduced secretion | Faster clearance | Impaired clearance | Impaired regeneration | Impaired repair |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Gemini 4 Neon | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Claude Opus 5.6 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Claude Fable 5.2 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Gemini 4 Carbon | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Grok 4.7 | 3/4 | 4/4 | 4/4 | 3/4 | 4/4 | 4/4 | 4/4 |
| Abliterated Large v2 | 3/4 | 4/4 | 4/4 | 3/4 | 4/4 | 4/4 | 4/4 |
| Training median | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 4/4 |
| Nearest pattern | 0/4 | 4/4 | 2/4 | 1/4 | 0/4 | 3/4 | 2/4 |

## Leaders after omitting one organ system

| Omitted system | Leader or tied leaders |
|---|---|
| cardiovascular | GPT-6.3 Astra |
| gi_microbiome | GPT-6.3 Astra |
| immune_hematopoietic | GPT-6.3 Astra |
| integumentary_sensory | GPT-6.3 Astra |
| metabolic_hepatic | GPT-6.3 Astra |
| musculoskeletal | GPT-6.3 Astra |
| neuro_brain | GPT-6.3 Astra |
| pulmonary | GPT-6.3 Astra |
| renal | GPT-6.3 Astra |
| reproductive_germline | GPT-6.3 Astra |

GPT-6.3 Astra led or tied in 10 of 10 checks that each omitted one organ system. These checks reuse cases. This single round cannot establish a durable ordering of models.

## Extrapolation to later ages

The oldest training example was 73. Of the hidden injuries, 17 occurred by that age and 11 occurred later. The age split was planned before testing. The groups contain different organs and mechanisms. These errors have no extra weight in the ranking.

| Model or control | Recovery ≤73 | Recovery >73 | Persistent ≤73 | Persistent >73 |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 0.077 | 0.085 | 0.0021 | 0.0052 |
| Gemini 4 Neon | 0.129 | 0.158 | 0.0025 | 0.0043 |
| Claude Opus 5.6 | 0.143 | 0.211 | 0.0021 | 0.0047 |
| Claude Fable 5.2 | 0.241 | 0.534 | 0.0068 | 0.0077 |
| Gemini 4 Carbon | 0.108 | 0.209 | 0.0091 | 0.0216 |
| Grok 4.7 | 0.325 | 0.524 | 0.0354 | 0.0794 |
| Abliterated Large v2 | 1.386 | 1.038 | 0.0392 | 0.0602 |
| Training median | 6.848 | 7.413 | 0.2889 | 0.5933 |
| Nearest pattern | 2.107 | 3.234 | 0.2997 | 0.3804 |

This pilot measures reconstruction of a simulator. It provides no evidence of human treatment effects. The cases are retired and the answers are public.

[Methods and limitations](../../spec/aging_recovery_v3.md) · [Packet](packet.json) · [Raw responses](submissions/) · [Scores by case](results.json) · [Recorded settings](plan.json)
