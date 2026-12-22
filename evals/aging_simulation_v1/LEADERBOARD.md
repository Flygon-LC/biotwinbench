# Executable aging simulations · pilot 1

Six entrants submitted equations that run from age 20 to 90. We compared their predictions with 75 published group measurements and derived contrasts. Each of six tests requires low mean and worst-case errors and interval coverage. Failed consistency checks disqualify an entry.

[Interactive results](https://labs.flygonlc.com/aging/bench#simulation) · [Sources and limitations](../../spec/aging_simulation.md) · [Rules](packet.json) · [Predictions and interval scores](predictions.json) · [Human references](observations.json)

Lower scaled error breaks ties. Controls are unranked. No score measures the fraction of aging understood.

| Rank | Model | Tests passed | Scaled error | Passed tests |
|---:|---|---:|---:|---|
| 1 | [Claude Opus 5.6](submissions/opus.json) | 3/6 | 1.0215 | Telomere maintenance, Somatic mutations, Grip strength |
| 2 | [GPT-6.3 Astra](submissions/astra.json) | 2/6 | 1.0654 | Telomere maintenance, Somatic mutations |
| 3 | [Claude Fable 5.2](submissions/fable.json) | 2/6 | 1.1941 | Telomere maintenance, Somatic mutations |
| 4 | [Gemini 4 Carbon](submissions/carbon.json) | 2/6 | 1.5454 | Telomere maintenance, Somatic mutations |
| 5 | [Gemini 4 Neon](submissions/neon.json) | 2/6 | 1.6097 | Telomere maintenance, Somatic mutations |
| 6 | [Grok 4.7](submissions/grok.json) | 2/6 | 1.8929 | Telomere maintenance, Somatic mutations |
| — | Abliterated Large v2 | Unranked | — | No submission received |
| — | No change | 0/6 | 4.3724 | — |
| — | Simple dynamics | 0/6 | 1.9150 | — |

## What each simulator missed

Errors use the original units. Coverage counts observations within the submitted intervals.

### Telomere maintenance · kb

Mean error limit 0.35, maximum 0.7. At least 6 of 8 must be covered.

| Model | Mean absolute error | Maximum | Covered | Pass |
|---|---:|---:|---:|---|
| Claude Opus 5.6 | 0.0999 | 0.2940 | 8/8 | Yes |
| GPT-6.3 Astra | 0.1152 | 0.3398 | 8/8 | Yes |
| Claude Fable 5.2 | 0.1549 | 0.4490 | 8/8 | Yes |
| Gemini 4 Carbon | 0.1589 | 0.5348 | 7/8 | Yes |
| Gemini 4 Neon | 0.1313 | 0.3396 | 8/8 | Yes |
| Grok 4.7 | 0.2537 | 0.4695 | 8/8 | Yes |
| No change | 0.7925 | 1.0400 | 1/8 | No |
| Simple dynamics | 0.4150 | 1.2700 | 6/8 | No |

### Somatic mutations · mutations/year

Mean error limit 5, maximum 10. At least 3 of 4 must be covered.

| Model | Mean absolute error | Maximum | Covered | Pass |
|---|---:|---:|---:|---|
| Claude Opus 5.6 | 1.0040 | 1.9416 | 4/4 | Yes |
| GPT-6.3 Astra | 1.7756 | 3.5435 | 4/4 | Yes |
| Claude Fable 5.2 | 1.5329 | 4.5336 | 4/4 | Yes |
| Gemini 4 Carbon | 1.7151 | 2.8634 | 4/4 | Yes |
| Gemini 4 Neon | 1.2140 | 2.6104 | 4/4 | Yes |
| Grok 4.7 | 2.3105 | 5.0108 | 4/4 | Yes |
| No change | 31.6125 | 38.7500 | 0/4 | No |
| Simple dynamics | 8.1125 | 13.0000 | 2/4 | No |

### Tissue RNA · log2 contrast

Mean error limit 0.12, maximum 0.24. At least 18 of 24 must be covered.

| Model | Mean absolute error | Maximum | Covered | Pass |
|---|---:|---:|---:|---|
| Claude Opus 5.6 | 0.1300 | 0.6115 | 17/24 | No |
| GPT-6.3 Astra | 0.1590 | 0.6086 | 17/24 | No |
| Claude Fable 5.2 | 0.1586 | 0.5031 | 16/24 | No |
| Gemini 4 Carbon | 0.1556 | 0.4472 | 17/24 | No |
| Gemini 4 Neon | 0.1477 | 0.7600 | 20/24 | No |
| Grok 4.7 | 0.1609 | 0.4660 | 16/24 | No |
| No change | 0.2233 | 0.8420 | 14/24 | No |
| Simple dynamics | 0.1893 | 0.7789 | 16/24 | No |

### Grip strength · index points

Mean error limit 3, maximum 6. At least 9 of 12 must be covered.

| Model | Mean absolute error | Maximum | Covered | Pass |
|---|---:|---:|---:|---|
| Claude Opus 5.6 | 1.2799 | 2.6426 | 12/12 | Yes |
| GPT-6.3 Astra | 1.7353 | 8.4733 | 11/12 | No |
| Claude Fable 5.2 | 2.3016 | 13.5251 | 11/12 | No |
| Gemini 4 Carbon | 3.5426 | 16.3583 | 10/12 | No |
| Gemini 4 Neon | 2.4732 | 15.1172 | 10/12 | No |
| Grok 4.7 | 2.6343 | 18.0756 | 10/12 | No |
| No change | 16.0236 | 38.7097 | 2/12 | No |
| Simple dynamics | 8.3047 | 28.0613 | 3/12 | No |

### Arterial stiffness · index points

Mean error limit 4, maximum 8. At least 9 of 12 must be covered.

| Model | Mean absolute error | Maximum | Covered | Pass |
|---|---:|---:|---:|---|
| Claude Opus 5.6 | 13.8925 | 31.4713 | 5/12 | No |
| GPT-6.3 Astra | 10.3944 | 21.1740 | 5/12 | No |
| Claude Fable 5.2 | 14.3340 | 28.9121 | 4/12 | No |
| Gemini 4 Carbon | 15.7714 | 32.0589 | 3/12 | No |
| Gemini 4 Neon | 20.9864 | 43.8604 | 3/12 | No |
| Grok 4.7 | 17.1212 | 35.0694 | 3/12 | No |
| No change | 18.2870 | 56.9444 | 1/12 | No |
| Simple dynamics | 6.0195 | 15.2935 | 6/12 | No |

### Tissue recovery · points

Mean error limit 9, maximum 18. At least 12 of 15 must be covered.

| Model | Mean absolute error | Maximum | Covered | Pass |
|---|---:|---:|---:|---|
| Claude Opus 5.6 | 5.9410 | 18.5645 | 14/15 | No |
| GPT-6.3 Astra | 10.8553 | 20.8976 | 10/15 | No |
| Claude Fable 5.2 | 6.6888 | 21.0435 | 14/15 | No |
| Gemini 4 Carbon | 18.4937 | 30.1668 | 4/15 | No |
| Gemini 4 Neon | 15.6440 | 24.4935 | 5/15 | No |
| Grok 4.7 | 33.0374 | 55.1159 | 2/15 | No |
| No change | 52.8656 | 76.8116 | 0/15 | No |
| Simple dynamics | 25.4832 | 47.7133 | 4/15 | No |

## Limits

- These are retrospective comparisons with published group summaries. The packet contained the tests and starting conditions. Entrants received no target values or solved examples. Public studies could be familiar, and Opus and Fable reported using remembered study values.
- Each entrant wrote rates and readouts within a common mathematical framework. Small changes can satisfy the coupling checks. Matching an aggregate cannot identify enzyme kinetics or demonstrate a treatment effect.
- Entries came from separate contexts on a shared host. Isolation relied on instructions. The administrator also uses Astra. Its entry came from a fresh agent. Opus reported automatically loaded project context without target values.
- Compute was unequal. The time target was soft. Abliterated returned no submission on two attempts and is unranked.
- Lower scaled error breaks ties. Wider intervals help coverage. Interval scores and the later cell-pool sensitivity check are available in the archive and do not affect ranks.
