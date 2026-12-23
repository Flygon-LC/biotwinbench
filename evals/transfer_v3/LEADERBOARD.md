# BioTwinBench 3.0 · Transfer

Each column is out of 100. Repeating the last measurement and predicting zero molecular contrasts earns 50. Overall uses six new measurements and forecasts. No previous score carries over.

| Rank | Model | Overall | Trajectory | Mobility | Systems | Vitals | TeloBench | PolFidelityBench |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GPT-6.3 Astra | 55.859 | 54.634 | 53.076 | 53.837 | 53.292 | 49.987 | 78.257 |
| 2 | Gemini 4 Neon | 55.805 | 54.655 | 53.947 | 53.540 | 53.273 | 50.114 | 76.419 |
| 3 | Gemini 4 Carbon | 55.677 | 54.595 | 54.083 | 53.595 | 53.262 | 48.319 | 76.712 |
| 4 | Claude Opus 5.6 | 55.591 | 54.515 | 54.025 | 54.384 | 53.153 | 49.959 | 73.112 |
| 5 | Claude Fable 5.2 | 55.159 | 54.697 | 53.455 | 51.978 | 53.280 | 49.762 | 74.302 |
| 6 | Grok 4.7 | 54.810 | 54.522 | 52.052 | 51.524 | 53.055 | 47.593 | 77.464 |
| Control | Persistence | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 |
| Control | Joint ridge | 56.175 | 60.123 | 52.729 | 50.929 | 53.124 | 48.254 | 76.183 |
| Control | Local ridge | 52.681 | 55.306 | 52.029 | 52.435 | 53.080 | 50.000 | 50.000 |
| Control | Linear trend | 38.436 | 32.682 | 50.000 | 29.131 | 29.597 | 50.000 | 50.000 |

## Connections between measurements

These four-panel scores omit the molecular tests. Forecasts use all histories. The masked run hides the history of each target in turn. The last column removes links between channels and scores forecasts with all histories available.

| Model | Longitudinal | Forecasts | Masked | Forecasts without links |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 53.794 | 54.139 | 52.758 | 52.663 |
| Gemini 4 Neon | 53.940 | 54.306 | 52.843 | 52.598 |
| Gemini 4 Carbon | 53.967 | 54.380 | 52.728 | 52.994 |
| Claude Opus 5.6 | 54.104 | 54.501 | 52.915 | 52.858 |
| Claude Fable 5.2 | 53.441 | 53.692 | 52.689 | 52.366 |
| Grok 4.7 | 52.880 | 52.965 | 52.624 | 51.628 |
| Persistence | 50.000 | 50.000 | 50.000 | — |
| Joint ridge | 54.664 | 54.148 | 56.209 | — |
| Local ridge | 53.351 | 54.279 | 50.568 | — |
| Linear trend | 35.546 | 30.727 | 50.000 | — |

[Findings and limits](../../spec/transfer_results.md) · [Protocol](../../spec/transfer_plan.md) · [Full errors](diagnostics.json) · [Paired comparisons](paired.json)

## Run notes

- **GPT-6.3 Astra** — A separate session of the administering model fit both forecast modes, assumed different population statistics for transfer and shrank molecular effects. No test values recalled.
- **Gemini 4 Neon** — Fit with simulated population shifts. Removed drift and links for the blood panel. Recognized possible source studies and reported no use of remembered values.
- **Gemini 4 Carbon** — Fit on development moments and simulated population shifts. Reduced drift for the blood panel and used stronger shrinkage for telomeres. Recognized several study designs.
- **Claude Opus 5.6** — Regularized forecasts combined the development data with assumptions about mobility and blood tests. Recognized study settings and reported no remembered values. Saved once at the end.
- **Claude Fable 5.2** — Fit both modes by coordinate search and shrank changes toward repeating the last reading. Recognized the general study designs and reported no remembered values.
- **Grok 4.7** — Optimized both modes and fit the two DNA tests with different amounts of shrinkage. Recognized public study designs and reported no remembered coefficients. Exceeded the soft time target.
- **Abliterated Large v2** — Unscored. The provider rejected the run over billing. No submission was saved.
