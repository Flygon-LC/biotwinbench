# BioTwinBench · Next visit

[Live scores](https://labs.flygonlc.com/aging/bench) · [Leaderboard](../evals/visit/LEADERBOARD.md) · [Locked design](visit_plan.md) · [Source and overlap](extension_people.md) · [Local example](../community/visit/README.md)

**Calibrating the simulator improved its body-composition forecasts. The simulated age trend itself did not show a clear benefit.** We tested both statements on the same 224 people. The first compares the new model with the original simulator. The second removes the simulated age trend and fits the correction again.

## What changed

The original readout scaled a common age curve to two early measurements. It assumed subtotal fat measured by DXA tracked the simulator’s visceral adiposity proxy proportionally. We now track subtotal fat separately. The other two states are lean mass and grip per kilogram of lean mass. Their product gives grip strength. We estimate corrections from age, recorded sex, current states and earlier deviations from expected change, using **only the 160 development participants**. The [implementation](../biotwinbench/simulators/physical_dynamics.py) retains the existing ten-system model as a source of expected age trends. It does not infer an individual's cell or organ states.

We used the first two complete visits in each eligible window to predict the third. These are clinic waves with variable spacing. Dates are unavailable at the participant level. We used a nominal four-year step. The additional group had three consecutive complete visits and was excluded from the earlier 321-person body-composition panel. **221 people appeared in Mobility, including 213 whose grip outcome was reused.** The two DXA outcomes for those people were outside Mobility. Selection on returning for a visit excludes deaths and missing follow-ups. These data are public and retrospective.

## How much did calibration help?

The table gives root mean square errors in kg. Smaller errors are better. Higher points are better. Next visit gives equal weight to grip, lean and fat. For each measurement, 75% of points compare errors after subtracting average error in this group. The other 25% compare raw errors. A biased prediction can therefore score reasonably well.

| Forecast on 224 adults | Grip | Lean | Fat | Points / 100 |
|---|---:|---:|---:|---:|
| Repeat last reading | 3.561 | 2.043 | 3.552 | 50.000 |
| Original simulator | 3.204 | 2.447 | 4.241 | 48.123 |
| Combined simulator | 3.172 | 2.637 | 4.245 | 47.773 |
| Calibrated simulator | 3.256 | 2.070 | 3.634 | 50.452 |
| Same transition refitted without simulated drift | 3.256 | 2.071 | 3.634 | 50.575 |
| Local ridge regression | 3.265 | 2.096 | 3.561 | 50.658 |
| Joint ridge regression | 3.288 | 2.085 | 3.582 | 50.551 |

Relative to the original simulator, lean error fell by 0.38 kg and fat error by 0.61 kg. Grip error rose by 0.05 kg. The point gain was **+2.33** with a paired 95% range of **+0.37 to +4.31**. Compared with repeating the last reading, only grip had lower raw error. The point difference from repeating the last reading was +0.45 [−1.60, +2.46].

The comparison without simulated drift keeps age, sex, state definitions, training data and regularization identical. The point difference was **−0.12 [−0.29, +0.03]** for including drift. Both fits can learn an average change and a linear age trend. Their forecasts differed by just 0.08 kg for grip, 0.15 kg for lean and 0.01 kg for fat in root mean square terms. These differences follow from the [error moments](../evals/visit/moments.json) by taking the square root of the sum of the two diagonal entries minus twice their cross-product entry. The comparison tests only what the simulated curve adds beyond that learned trend. It cannot validate or rule out a biological mechanism. Fat has no direct simulated drift in either fit.

The differences from local and joint ridge were −0.21 [−0.95, +0.39] and −0.10 [−0.81, +0.50]. The calibrated model did not meet the predeclared requirement for a gain over all three. These [paired ranges](../evals/visit/paired.json) come from 2,000 resamples of participants with all outcomes together. They condition on the trained models and omit uncertainty from training, reselecting the cohort or multiple comparisons.

We also reran the first horizon of the earlier 161-person test. The original scored 46.36 and the calibrated model 52.68. Removing the simulated drift yielded 52.72 and local ridge 52.85. This is a [repeat on known outcomes](../evals/visit/diagnostics.json), separate from the ranked 224-person test. It uses only the next visit, so the scores differ from the old two-horizon Physical test.

**Additional check after scoring.** Neon suggested comparing with the arithmetic mean of the two earlier measurements. On the same 224 people, it scored 47.19 with errors of 4.07 kg for grip, 2.30 kg for lean and 3.83 kg for fat. To reproduce it, use half the sum of each pair of readings in place of the forecast and apply the same score. This diagnostic has no effect on ranks and no paired range. Simple averaging alone did worse than persistence here.

## A separate grip forecast failed to transfer

The external study followed people in their eighties during dental rehabilitation. It supplied 55 complete grip histories. We used grip at baseline and six months to predict the 18-month measurement. This required a [reduced grip-only model with age](transport_visit.md). The full lean and fat measurements were unavailable. The external [source](visit_external.md) does not specify the grip unit. Applying the fitted coefficients assumes comparable numerical scales.

The reduced calibrated model underestimated final strength by 5.05 source units on average. Its root mean square error was **5.22**, versus **2.57** for repeating the six-month reading, 4.97 for averaging the first two readings, 5.15 for the unadjusted combined curve and 5.16 for the refit without simulated drift. Anchoring to both readings gave too much influence to the lower baseline in this setting. These differences cannot establish why grip changed. This study has a different observation schedule and no untreated comparison. It receives no points.

## What did the models do?

Six entrants received the same five-fold development summaries of errors for eight fixed forecasts. Each chose one set of nonnegative weights per outcome. Entrants could ignore the new simulator altogether. Claude Fable 5.2 led Next visit with 51.052. Gemini 4 Neon led the cumulative board with 54.860 and assigned the new calibrated simulator **zero weight on all three outcomes**. It did use the older curves. The new scores span only 0.47 points. The Overall gap from Neon to Astra is 0.041 points. These results do not establish a reliable winner. We did not compute joint uncertainty across overlapping tests.

Overall keeps 90% of the [previous nine-test score](../evals/personal/LEADERBOARD.md) and adds 10% for Next visit. That gives Transfer 60%, Individual change 30% and Next visit 10%. TeloBench and PolFidelityBench remain in Transfer. The molecular samples and functional measurements come from different people. The combined score cannot validate a molecular explanation of aging.

Entrants flagged nearly identical forecasts with and without drift, the influence of averaging noisy readings, and the change from four-visit development participants to three-visit test participants. The [run notes](../evals/visit/manifest.json) and [original submissions](../evals/visit/submissions) record their judgments. Carbon reported exceeding the soft target. Abliterated Large v2's provider declined the run for billing. It has no score or rank.

## Audit and reproduction

We pushed the [protocol, code, packet and test digest](https://github.com/Flygon-LC/biotwinbench/commit/aebfd0c) before invitations, and [six submitted files and their digests](https://github.com/Flygon-LC/biotwinbench/commit/8ad41f6) before test scoring. The administrator and Astra entrant were separate sessions of the same model. Separate folders and offline instructions cannot guarantee isolation or exclude recognition of public datasets.

Use Python 3.11 or newer. The first command replays the official results from aggregate errors and verifies the digest of the saved resampling report. The other commands require the [Rancho workbook](extension_people.md) and [grip CSV](visit_external.md) outside the repository. We used Python 3.13 with openpyxl 3.1.5 for the raw rebuild. Keep the source files and any participant-level work local.

```sh
python3 -m biotwinbench.cli visit --check
python3 -m scripts.build_visit /path/to/local-data
python3 -m scripts.paired_visit /path/to/local-data --check
```

A stronger test would record exact visit dates and follow the same people from molecular measurements through later function. Freeze predictions before receiving follow-up values, include missed visits in the design, and repeat the comparison against a matched refit and a two-reading average in another cohort.
