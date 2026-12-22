# Predicting later passages of human fibroblasts

[Interactive leaderboard](https://labs.flygonlc.com/aging/bench#passages) · [Methods and sources](../../spec/aging_passages.md) · [Locked protocol](../../spec/aging_passages_plan.md)

Lower scores are better. Each model predicts six measurements from the same six lines. The first three measurements come from newly selected tiles of public images. The other three are previously published assays. Equal weight goes to each measurement. The score penalizes point errors, wide intervals and misses outside the intervals.

| Rank | Model | Overall | Images | Assays | Lines beating persistence | Other tiles | Frozen pools |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [GPT-6.3 Astra](submissions/astra.json) | 0.4836 | 0.5183 | 0.4490 | 5/6 | 0.4822 | 0.5466 |
| 2 | [Claude Fable 5.2](submissions/fable.json) | 0.4928 | 0.4983 | 0.4873 | 5/6 | 0.4928 | 0.5507 |
| 3 | [Gemini 4 Neon](submissions/neon.json) | 0.4950 | 0.5205 | 0.4696 | 5/6 | 0.4950 | 0.5415 |
| 4 | [Claude Opus 5.6](submissions/opus.json) | 0.5218 | 0.4995 | 0.5440 | 4/6 | 0.5195 | 0.5558 |
| 5 | [Gemini 4 Carbon](submissions/carbon.json) | 0.5307 | 0.5583 | 0.5031 | 5/6 | 0.5286 | 0.5822 |
| 6 | [Grok 4.7](submissions/grok.json) | 0.5355 | 0.5971 | 0.4740 | 6/6 | 0.5358 | 0.5782 |
| 7 | [Abliterated Large v2](submissions/abliterated.json) | 0.7322 | 0.7722 | 0.6923 | 1/6 | 0.7191 | 0.5987 |
| Control | Persistence | 0.5681 | 0.6050 | 0.5312 | 0/6 | 0.5667 | — |
| Control | Linear trend | 0.8548 | 1.2045 | 0.5051 | 2/6 | 0.8590 | — |

## Score by measurement

| Model | contrast | scale | alignment | growth | diameter | telomere |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 0.4797 | 0.4705 | 0.6046 | 0.1760 | 0.8148 | 0.3562 |
| Claude Fable 5.2 | 0.4759 | 0.4687 | 0.5502 | 0.1793 | 0.8174 | 0.4652 |
| Gemini 4 Neon | 0.5276 | 0.4752 | 0.5587 | 0.1935 | 0.8347 | 0.3806 |
| Claude Opus 5.6 | 0.4340 | 0.4923 | 0.5723 | 0.1692 | 1.1153 | 0.3474 |
| Gemini 4 Carbon | 0.5515 | 0.4939 | 0.6295 | 0.2162 | 0.9318 | 0.3613 |
| Grok 4.7 | 0.5880 | 0.5405 | 0.6627 | 0.1811 | 0.9287 | 0.3123 |
| Abliterated Large v2 | 0.4590 | 0.8075 | 1.0501 | 0.3199 | 1.3446 | 0.4123 |
| Persistence | 0.5791 | 0.5306 | 0.7053 | 0.4291 | 0.8237 | 0.3406 |
| Linear trend | 1.4966 | 0.9673 | 1.1497 | 0.2688 | 0.5485 | 0.6981 |

## Sensitivity checks

These additional comparisons leave ranks unchanged. Scaled point error drops the interval terms. The last column shows the range of scores after dropping each line in turn. The two groups have only three lines each.

| Model | Scaled point error | Reference | Disease background | Omit one line |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 0.7327 | 0.4104 | 0.5569 | 0.4283–0.5177 |
| Claude Fable 5.2 | 0.7604 | 0.4367 | 0.5488 | 0.4411–0.5300 |
| Gemini 4 Neon | 0.7798 | 0.4550 | 0.5351 | 0.4403–0.5327 |
| Claude Opus 5.6 | 0.8117 | 0.4765 | 0.5670 | 0.4832–0.5492 |
| Gemini 4 Carbon | 0.7940 | 0.4782 | 0.5832 | 0.4730–0.5779 |
| Grok 4.7 | 0.8096 | 0.5009 | 0.5702 | 0.4995–0.5785 |
| Abliterated Large v2 | 1.0751 | 0.7408 | 0.7236 | 0.7088–0.7465 |
| Persistence | 0.8690 | 0.5415 | 0.5946 | 0.5337–0.6117 |
| Linear trend | 1.2064 | 0.8913 | 0.8184 | 0.7080–0.9437 |

## Interpretation

Six lines from one public study. Opus and Fable reported recognizing the study design but using no remembered values. Models worked in separate contexts on a shared host under instructions to use only the supplied files. The administrator also used Astra. Compute and elapsed time differed across providers.

The second set of tiles comes from the same fields. Assays stay fixed. The frozen run holds cycling, stressed and arrested fractions at passage 22. Both checks are diagnostic. Neither affects rank.

- **GPT-6.3 Astra** · A separate Astra session administered the round. This entry used a fresh context and reported no remembered source values.
- **Claude Fable 5.2** · Fable reported recognizing the design without recalling values. It raised the coupling to image features to pass the sensitivity check. Its early backtest did not favor that coupling for contrast or alignment.
- **Gemini 4 Neon** · Neon used a latent counter to widen its intervals with time. It noted that sparse early telomere measurements refer to different passages across lines.
- **Claude Opus 5.6** · Opus recognized the study design and reported using no remembered measurements. It chose the rates by judgment and shrank early estimates toward typical levels.
- **Gemini 4 Carbon** · Carbon tuned rates and uncertainty using forecasts within the early data. It highlighted that multiple combinations of error, proofreading and repair rates give the same damage trajectory.
- **Grok 4.7** · Grok started from recent growth, kept image estimates near their recent means and used small effects of arrest to pass the sensitivity checks.
- **Abliterated Large v2** · Abliterated used early trends, group differences and an internal backtest to choose interval widths.
