# BioTwinBench 2.0 pilot

2026-12-22 · [Interactive scores](https://labs.flygonlc.com/aging/bench) · [Protocol](../../spec/twin_v2_plan.md) · [Findings](../../spec/twin_v2.md) · [Raw scores](results.json) · [Diagnostics](diagnostics.json)

Higher scores are better. The fixed forecast scores 50 in each component. Scores measure relative forecast quality including uncertainty. They are not percentages of human aging simulated. Only the ten-system component uses synthetic data.

Overall includes an extra penalty on the coupling and body tests. If links make a forecast worse, the score counts the excess loss twice. The disabled run has no such penalty. See the unpenalized totals in the [diagnostics](diagnostics.json).

| Rank | Model | Overall / 100 | TeloBench | PolFidelityBench | Links disabled |
|---:|---|---:|---:|---:|---:|
| 1 | [GPT-6.3 Astra](submissions/astra.json) | 56.51 | 49.62 | 49.66 | 56.41 |
| 2 | [Claude Opus 5.6](submissions/opus.json) | 55.41 | 47.12 | 49.32 | 55.01 |
| 3 | [Claude Fable 5.2](submissions/fable.json) | 51.49 | 46.19 | 50.00 | 53.04 |
| 4 | [Gemini 4 Carbon](submissions/carbon.json) | 51.44 | 42.88 | 48.02 | 53.74 |
| 5 | [Gemini 4 Neon](submissions/neon.json) | 46.47 | 45.83 | 49.85 | 46.07 |
| 6 | [Grok 4.7](submissions/grok.json) | 42.00 | 26.18 | 50.00 | 42.95 |
| — | Abliterated Large v2 | Unscored | — | — | — |

## Component scores

| Component | Weight | GPT-6.3 Astra | Claude Opus 5.6 | Claude Fable 5.2 | Gemini 4 Carbon | Gemini 4 Neon | Grok 4.7 | Reference | Linear trend | Ridge | Local ridge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| telomere | 10 | 49.62 | 47.12 | 46.19 | 42.88 | 45.83 | 26.18 | 50.00 | 50.00 | 50.00 | 50.00 |
| polymerase | 10 | 49.66 | 49.32 | 50.00 | 48.02 | 49.85 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 |
| senescence | 10 | 64.89 | 62.18 | 59.85 | 63.33 | 62.62 | 31.31 | 50.00 | 50.00 | 50.00 | 50.00 |
| mitochondria | 10 | 48.88 | 52.56 | 47.94 | 49.72 | 49.52 | 44.02 | 50.00 | 50.00 | 50.00 | 50.00 |
| epigenetic | 5 | 59.21 | 61.07 | 59.90 | 60.19 | 59.77 | 60.61 | 50.00 | 50.00 | 50.00 | 50.00 |
| immune | 10 | 52.60 | 54.63 | 49.95 | 47.91 | 45.51 | 14.50 | 50.00 | 25.53 | 51.11 | 52.07 |
| regeneration | 10 | 50.30 | 47.56 | 50.01 | 44.69 | 50.13 | 47.85 | 50.00 | 50.00 | 50.00 | 50.00 |
| longitudinal | 15 | 53.03 | 52.38 | 52.14 | 51.86 | 50.89 | 49.58 | 50.00 | 13.72 | 48.73 | 49.76 |
| coupling | 10 | 50.71 | 50.30 | 50.07 | 49.98 | 49.50 | 47.54 | 50.00 | 50.00 | 48.58 | 49.72 |
| body | 10 | 89.26 | 81.31 | 52.73 | 60.04 | 5.57 | 53.98 | 50.00 | 50.00 | 50.00 | 50.00 |
| overall | 100 | 56.51 | 55.41 | 51.49 | 51.44 | 46.47 | 42.00 | 50.00 | 42.11 | 49.78 | 50.14 |

All controls keep the starter’s uncertainty estimates. The last three change only the clinical forecasts. Disabling links removes clinical cross-channel terms and replaces remote body inputs with local signals. The other panels stay fixed.

## Run notes

All source studies were public. Separate working folders relied on instructions for isolation. An Astra session administered the round and a separate Astra session entered it. The size and timing of the forecasts differ across studies. Individual clinical records are excluded from the archive.

- **GPT-6.3 Astra** — Recognized the study settings but reported no remembered test measurements. Used regularized cohort forecasts and bounded tissue transfers. A separate Astra session administered the trial.
- **Claude Opus 5.6** — Recalled approximate published crypt mutation rates but reported keeping the fixed reference rates. Its shell loaded project instructions and a memory index automatically. Reported no use of this context.
- **Claude Fable 5.2** — Recognized several studies and remembered approximate leukocyte slopes and crypt rates. Reported using qualitative priors and keeping the crypt reference unchanged. Exceeded the soft time target.
- **Gemini 4 Carbon** — Recognized the studies and reported no external lookup. Fitted two-step recurrences, including masked inputs for iPOP. A longer search finished in the background before the next command.
- **Gemini 4 Neon** — Recognized the clinical and laboratory studies. Reported no memorized values or external lookup. Used simulated resamples of the development data to choose how strongly to regularize clinical forecasts.
- **Grok 4.7** — Recognized study names in the packet. Used regularized forecasts, cell drift and age-dependent transfer rates. Reported no external lookup.
- **Abliterated Large v2** — The provider blocked the run for a billing issue before any answer was submitted.
