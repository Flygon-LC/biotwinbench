# BioTwinBench 2.1

Overall is the mean of the new follow-up test and the frozen 2.0 pilot. Both are required. The molecular columns come from that pilot. Higher scores are better. A score of 50 matches the reference. Points do not measure percent accuracy.

| Rank | Model | Overall / 100 | Follow-up | Pilot | TeloBench | PolFidelityBench |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [GPT-6.3 Astra](submissions/astra.json) | 53.362 | 50.215 | 56.508 | 49.622 | 49.661 |
| 2 | [Claude Opus 5.6](submissions/opus.json) | 52.801 | 50.194 | 55.408 | 47.125 | 49.321 |
| 3 | [Claude Fable 5.2](submissions/fable.json) | 50.785 | 50.081 | 51.489 | 46.186 | 50.000 |
| 4 | [Gemini 4 Carbon](submissions/carbon.json) | 50.775 | 50.106 | 51.444 | 42.875 | 48.016 |
| 5 | [Gemini 4 Neon](submissions/neon.json) | 48.340 | 50.208 | 46.472 | 45.828 | 49.847 |
| 6 | [Grok 4.7](submissions/grok.json) | 46.000 | 49.996 | 42.005 | 26.175 | 50.000 |
| — | Abliterated Large v2 | — | — | — | — | — |

## Linked follow-up

Each study contributes one fifth. The final column repeats each policy with only the clinical predictors. Controls are listed separately below the models. Differences near 50 can reflect sampling noise.

| Model or control | Follow-up | Mobility | Kidney | Graft | Cognition | Walk and heart rate | Clinical only |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 50.215 | 50.548 | 50.210 | 50.001 | 49.805 | 50.512 | 50.234 |
| Gemini 4 Neon | 50.208 | 50.412 | 50.081 | 50.019 | 50.073 | 50.456 | 50.230 |
| Claude Opus 5.6 | 50.194 | 50.349 | 50.129 | 49.990 | 49.993 | 50.511 | 50.240 |
| Gemini 4 Carbon | 50.106 | 49.886 | 50.017 | 49.976 | 50.177 | 50.474 | 50.181 |
| Claude Fable 5.2 | 50.081 | 49.936 | 49.825 | 49.954 | 50.222 | 50.466 | 50.192 |
| Grok 4.7 | 49.996 | 49.540 | 50.142 | 49.970 | 49.955 | 50.372 | 50.102 |
| Clinical ridge | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 | — |
| All inputs | 49.636 | 48.694 | 50.086 | 49.901 | 49.369 | 50.131 | — |
| Mean change | 47.143 | 44.739 | 48.847 | 49.493 | 44.964 | 47.670 | — |
| No change | 44.911 | 43.432 | 45.518 | 46.029 | 44.964 | 44.614 | — |

[Study results and limitations](../../spec/linked_results.md) · [Scoring protocol](../../spec/linked_plan.md) · [Errors in original units](rmse.json) · [Paired resampling](paired.json)

## Run notes

- **GPT-6.3 Astra** — Used study-specific penalties and negative priors for the matching initial measurement. Reported no recalled values. A separate Astra session administered the trial.
- **Claude Opus 5.6** — Shrank most additional inputs toward zero and relaxed penalties for stronger training correlations. Automatic project notes were present. The entrant reported no use of them or recalled study values.
- **Claude Fable 5.2** — Used the same correlation-based penalty in all five studies, selected on synthetic data. Reported no specific recall and a likely overrun of the soft time target.
- **Gemini 4 Carbon** — Used study-specific shrinkage based on predictor overlap, sample size and training correlations. Recognized the study settings and reported no recalled quantitative results.
- **Gemini 4 Neon** — Adapted shrinkage to noise and overlap between predictors. Used synthetic stress tests and reported recognizing study domains without recalling values.
- **Grok 4.7** — Used a shared penalty based on sample size, predictor overlap and association. Reported general expectations about change scores and no recalled study values.
- **Abliterated Large v2** — The provider rejected the run for a billing issue before submission.
