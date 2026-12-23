# BioTwinBench · Pre-release scores

Overall gives the [previous nine tests](../personal/LEADERBOARD.md) 90% of the weight and Next visit 10%. Higher scores are better. Repeating the last value earns 50 on Next visit. A blank result receives no rank.

| Rank | Model | Overall / 100 | Previous 9 | Next visit |
|---:|---|---:|---:|---:|
| 1 | Gemini 4 Neon | 54.860 | 55.301 | 50.890 |
| 2 | GPT-6.3 Astra | 54.819 | 55.250 | 50.937 |
| 3 | Claude Opus 5.6 | 54.715 | 55.125 | 51.021 |
| 4 | Gemini 4 Carbon | 54.709 | 55.142 | 50.812 |
| 5 | Claude Fable 5.2 | 54.417 | 54.791 | 51.052 |
| 6 | Grok 4.7 | 53.640 | 53.979 | 50.587 |
| — | Abliterated Large v2 | — | — | — |
| Control | Persistence | 50.000 | 50.000 | 50.000 |
| Control | Local ridge | 52.801 | 53.039 | 50.658 |
| Control | Joint ridge | 53.836 | 54.201 | 50.551 |

## Simulator and statistical comparisons

Each entrant chose weights for the eight forecasts below. These rows test each forecast alone on the same 224 people. Errors are root mean square errors in kg. The final column compares the calibrated simulator with each alternative in points, with paired 95% resampling ranges.

| Method | Next visit | Grip | Lean | Fat | Calibrated minus method |
|---|---:|---:|---:|---:|---:|
| Repeat last reading | 50.000 | 3.561 | 2.043 | 3.552 | +0.452 [-1.601, +2.459] |
| Original simulator | 48.123 | 3.204 | 2.447 | 4.241 | +2.328 [+0.368, +4.310] |
| Combined simulator | 47.773 | 3.172 | 2.637 | 4.245 | +2.679 [+0.670, +4.751] |
| Last reading ridge | 50.150 | 3.581 | 2.028 | 3.518 | — |
| Local ridge | 50.658 | 3.265 | 2.096 | 3.561 | -0.206 [-0.955, +0.387] |
| Joint ridge | 50.551 | 3.288 | 2.085 | 3.582 | -0.100 [-0.812, +0.502] |
| Calibrated simulator | 50.452 | 3.256 | 2.070 | 3.634 | — |
| No age drift from simulator | 50.575 | 3.256 | 2.071 | 3.634 | -0.124 [-0.290, +0.032] |

[Interpretation and limitations](../../spec/visit_results.md) · [Protocol](../../spec/visit_plan.md) · [Errors and repeat study](diagnostics.json) · [Paired and external comparisons](paired.json)

## Run notes

- **Gemini 4 Neon** — Used local ridge heavily for grip and lean, and more diverse weights for fat. Suggested testing two-reading averages separately to distinguish noise reduction from a useful age curve. Recognized the setting without certainty. Reported no use of remembered measurements.
- **GPT-6.3 Astra** — A separate session of the administrator’s model. Tempered optimized weights after checking fold sensitivity and mean error shifts. Flagged the similarity of calibrated and neutral forecasts. Reported a tool interruption before the final write and a successful recheck. No results recalled.
- **Claude Opus 5.6** — Tested shrinkage toward equal weights across folds, then rounded the final blends by hand. Flagged similar errors with and without simulated drift and the limited effect of systematic bias on scores. Recognized the setting but recalled no results.
- **Gemini 4 Carbon** — Relied mostly on local ridge for grip and lean. Shared the fat forecast between local and joint ridge with small weights on two alternatives. Flagged log back-transformation bias and uneven visit gaps. Recognized Rancho Bernardo, reported no remembered outcomes and exceeded the soft time target.
- **Claude Fable 5.2** — Checked weights on omitted folds, favored local ridge for grip and lean, and spread fat weights nearly evenly. Noted the small folds and systematic errors of the old simulator. Recognized the setting in general terms. No results recalled.
- **Grok 4.7** — Used local ridge for lean, mostly local ridge for grip and a blend for fat. Flagged biased original curves, incomplete follow-up and weak evidence for simulated drift. Recognized the study setting without looking it up.
- **Abliterated Large v2** — The provider declined the run for billing. No submission or rank.
