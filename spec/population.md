# Forecasting U.S. population survival

How well can the simulator reproduce the fraction of a hypothetical population reaching each age, conditional on reaching age 20? In a retrospective test of 2020–2024, a forecast using five earlier tables and the simulator had **1.45 percentage points** of mean absolute error. Repeating the most recently published table gave 2.32 points. Simply spreading the same five-year risk evenly across years gave **1.40 points**. Most of the improvement came from how the historical data were combined. These results do not demonstrate that simulating development improves forecasts.

## Run it offline

```sh
biotwinbench population --year 2024
biotwinbench population --year 2024 --use-period-rates
biotwinbench population --year 2026 --pairs 8 --seed 42
biotwinbench audit --population
```

The first command returns conditional survival from 20 through 100 for the forecast and four comparison methods. The second reconstructs a historical curve using grouped mortality in the year being estimated. The third uses a smaller synthetic cohort. The audit reproduces the [saved comparison](../evals/population.json). Calculations use the standard library and the bundled [life tables](period_tables.md) and [death rates](period_rates.md).

## Information available to the forecast

The forecast accepts 2020–2026. It uses five consecutive NCHS life tables published before January 1 of the target year. The publication date controls eligibility. A period label alone would admit tables unavailable at the time. For example, the 2019 table appeared in March 2022. For each exact age, the middle of the five earlier survival probabilities supplies a population anchor. The median limits the effect of an unusually high or low year.

Each simulation starts from two [linked trajectories](life_course.md) with exchanged marker positions. The default setting averages the raw conditional survival of 64 trajectories, two per seed from 0 to 31. No mortality adjustment from the earlier life-course command enters this stage. Averaging these scenarios is a modeling choice. Their equal weights do not estimate the prevalence of any marker in the United States.

Let M(a) denote the median historical curve and S(a) the average raw simulation. The five-year probability change comes from M. The simulator allocates it across individual years. For the five-year band beginning at b and each a from b through b+4, compute

```text
H(b) = log(M(b) / M(b+5))
w(a) = log(S(a) / S(a+1))
h(a) = H(b) × w(a) / sum(w(b), …, w(b+4))
P(20) = 1
P(a+1) = P(a) × exp(−h(a))
```

If the simulated hazard is zero for a whole band, assign one fifth to each year. The forecast matches the historical median at five-year boundaries by construction. `unlinked_shape` replaces the weights with the default adult trajectory. `flat_shape` gives each year equal weight. `median_only` uses the historical medians directly at all ages. `latest_table` repeats the latest eligible curve.

## Retrospective forecast scores

Each cell is the mean absolute difference in percentage points at 80 ages, 21–100. Age 20 is the shared starting value. The final row gives equal weight to the five target years. The report also retains signed bias, RMSE and maximum error.

| Target | Eligible periods | Latest table | Median only | Linked | Unlinked | Flat |
|---|---|---:|---:|---:|---:|---:|
| 2020 | 2013–2017 | 2.041 | 2.221 | 2.157 | 2.154 | 1.981 |
| 2021 | 2014–2018 | 2.938 | 2.878 | 2.812 | 2.810 | 2.637 |
| 2022 | 2014–2018 | 1.545 | 1.484 | 1.419 | 1.417 | 1.244 |
| 2023 | 2016–2020 | 1.831 | 0.342 | 0.374 | 0.357 | 0.450 |
| 2024 | 2017–2021 | 3.239 | 0.448 | 0.510 | 0.511 | 0.684 |
| Mean | | 2.319 | 1.475 | 1.454 | 1.450 | 1.399 |

The linked forecast beat the latest table in four of five years. It missed the 2020 shift. The test includes a large shock and subsequent recovery. These published results were available during development and the choice of window was informed by that history. The release cutoff is enforced on numerical inputs. It cannot remove hindsight in study design. This is a retrospective comparison using current copies of the reports. Observations from nearby years and ages are dependent. The best method on these five years need not be best in the future.

### Comparing the calibration change alone

Holding the 2019 reference and the 32 pairs fixed, the 0.12.3 procedure scaled each arm using hazards from the unlinked adult. Averaging those adjusted curves gave 4.099 percentage points of mean absolute error against 2023. Pooling the raw curves first and using their age profile to distribute each five-year log hazard from 2019 reduced the error to **0.413 points**. Distributing the same log hazards evenly across ages (`flat_2019`) did slightly better at **0.397 points**. Reusing the 2019 table directly gave 0.474 points.

This retrospective comparison shows that pooling and recalibration improved the population average. It gives no evidence that the linked age profile improved accuracy over an even allocation. An accurate population average can still conceal errors in both arms. The original arm-level measures and `life-course` output remain available.

## Same-year reconstruction

For 2020–2024, `--use-period-rates` multiplies each annual 2019 log hazard by the ratio of that year's grouped death rate to the 2019 rate for the corresponding age group. Ages 20–24 use the 15–24 group. Ages 85–99 share the 85+ ratio. The calculation uses either the original 2019 annual hazards or the five-year allocation above with 2019 anchors. The grouped rates and target life table share underlying death records. This is neither an advance forecast nor independent validation.

| Target | Reuse 2019 | Rates only | Rates with linked allocation |
|---|---:|---:|---:|
| 2020 | 2.305 | 0.035 | 0.096 |
| 2021 | 3.062 | 0.234 | 0.294 |
| 2022 | 1.669 | 0.112 | 0.174 |
| 2023 | 0.474 | 0.236 | 0.300 |
| 2024 | 0.194 | 0.209 | 0.273 |
| Mean | 1.541 | 0.165 | 0.227 |

Rates alone were more accurate than the linked allocation in all five years. Both missed the unmodified 2019 baseline in 2024. All results describe national period curves. They cannot establish an individual's prognosis, the effect of an intervention, or the validity of biological mechanisms inside the model.
