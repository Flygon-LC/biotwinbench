# Human muscle recovery

[Interactive scores](https://labs.flygonlc.com/aging/bench#muscle) · [Sources](../../spec/muscle_measurements.md) · [Protocol](../../spec/muscle_plan.md) · [All predictions](predictions.json) · [Secondary checks](diagnostics.json)

Each model supplied one daily simulator before receiving any test inputs. Five published studies contribute equally. Lower interval scores are better. Size and strength errors are mean absolute errors in points of each measurement’s own baseline. Coverage counts the 26 endpoints inside nominal 80% intervals. Controls have fixed half-widths of 6 and 12 points.

| Rank | Model | Interval score ↓ | Size error | Strength error | Covered |
|---:|---|---:|---:|---:|---:|
| 1 | [GPT-6.3 Astra](submissions/astra.json) | 3.3674 | 5.381 | 4.079 | 20/26 |
| 2 | [Grok 4.7](submissions/grok.json) | 3.5968 | 5.218 | 5.306 | 22/26 |
| 3 | [Gemini 4 Carbon](submissions/carbon.json) | 3.6385 | 4.961 | 5.105 | 18/26 |
| 4 | [Gemini 4 Neon](submissions/neon.json) | 3.6611 | 5.251 | 4.379 | 14/26 |
| 5 | [Abliterated Large v2](submissions/abliterated.json) | 3.7331 | 4.968 | 5.563 | 21/26 |
| 6 | [Claude Opus 5.6](submissions/opus.json) | 3.8283 | 5.336 | 5.492 | 15/26 |
| 7 | [Claude Fable 5.2](submissions/fable.json) | 3.8568 | 5.191 | 4.875 | 10/26 |
| Control | No recovery | 8.7340 | 6.688 | 17.896 | 14/26 |
| Control | Return to baseline | 3.8592 | 6.096 | 4.879 | 19/26 |
| Control | Exponential | 3.5673 | 5.456 | 4.409 | 20/26 |
| Control | Frozen site model | 8.2267 | 6.505 | 16.915 | 14/26 |
| Control | Fast size only | 7.8335 | 5.488 | 16.915 | 13/26 |
| Control | Fast size and quality | 3.5982 | 5.488 | 4.553 | 20/26 |

## Score when one study is omitted

| Model | Suetta | Franchi | Lim | Vigelsø | Lagacé |
|---|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 3.8639 | 2.4233 | 3.5050 | 3.7601 | 3.2849 |
| Grok 4.7 | 4.0806 | 2.8514 | 3.7485 | 3.7658 | 3.5378 |
| Gemini 4 Carbon | 4.1212 | 2.7951 | 3.7711 | 3.9491 | 3.5561 |
| Gemini 4 Neon | 4.2089 | 2.7664 | 3.7718 | 3.9709 | 3.5872 |
| Abliterated Large v2 | 4.2986 | 2.9959 | 3.4365 | 4.1776 | 3.7568 |
| Claude Opus 5.6 | 4.3900 | 2.9201 | 3.8436 | 4.3035 | 3.6842 |
| Claude Fable 5.2 | 4.4513 | 2.9800 | 3.9458 | 4.2713 | 3.6356 |
| No recovery | 8.5097 | 6.2835 | 9.3929 | 9.4736 | 10.0105 |
| Return to baseline | 4.2508 | 3.2100 | 3.8825 | 4.0438 | 3.9089 |
| Exponential | 3.9139 | 2.7824 | 3.8947 | 3.7016 | 3.5437 |
| Frozen site model | 8.0382 | 5.8413 | 8.8368 | 9.0154 | 9.4019 |
| Fast size only | 7.7635 | 5.7176 | 8.1309 | 8.6183 | 8.9371 |
| Fast size and quality | 3.9522 | 2.8322 | 3.8730 | 3.7524 | 3.5813 |

## Limits

- These are published group summaries. Only the development study and fictional probes were supplied. The operator had seen the published results. The shared host relied on instructions for isolation.
- Astra, Carbon and Neon reported remembering aspects of Suetta and Vigelsø. Carbon also recalled a similar suspension study. Opus and Fable recalled related immobilization and retraining results. Abliterated recalled the development study. The equations and prior knowledge disclosures are archived.
- A separate GPT-6.3 Astra session administered the round. Some sessions had project context. Fable and Carbon reported exceeding the advisory four-minute target. Time did not affect scores.
- Opus recalled initial losses of roughly 28% and 23%, close to the Vigelsø inputs. Carbon recalled approximate starting and follow-up values for Suetta, Vigelsø and Sarto. Franchi and Sarto share strength observations. See the [additional study omissions](../../spec/muscle_results.md) for this overlap.
