# Forecasting U.S. population survival

The `guarded_trend` forecast had **1.1659 percentage points** of mean absolute error in a retrospective test of 2020–2024. The earlier `flat_shape` baseline scored **1.3992 points**. Both use five previously published life tables and spread five-year cumulative hazards evenly over ages. The trend improved three targets and matched the baseline in two. These gains came from two overlapping sets of historical tables.

Using the simulator to distribute the same projected hazards across ages (`guarded_linked`) gave **1.2189 points**. This comparison provides no evidence of an average benefit from simulating development. All scores describe U.S. period survival for a hypothetical population conditional on reaching age 20.

## Run it offline

```sh
biotwinbench population --year 2024
biotwinbench population --year 2024 --use-period-rates
biotwinbench population --year 2026 --pairs 8 --seed 42
biotwinbench audit --population
```

The first command returns nine curves at ages 20 through 100. Read `curves.guarded_trend` for the new forecast and `trend_guard` for the decision to extrapolate or use the median. The second command reconstructs a historical curve using grouped mortality in the year being estimated. The third uses a smaller synthetic cohort. Only methods using simulated trajectories depend on the seed or number of pairs. The audit reproduces the [saved comparison](../evals/population.json). Calculations use the standard library and the bundled [life tables](period_tables.md) and [death rates](period_rates.md).

## Information available to the forecast

The forecast accepts 2018–2027. It uses the latest five consecutive NCHS life tables published strictly before January 1 of the target year. The publication date controls eligibility. For example, the 2019 table appeared in March 2022. No forecast uses grouped death rates or reads the target table. The audit reads that table separately to score the forecasts.

### A trend with a fallback

Each period table gives survival Pᵧ(a) at exact age a in period y. To check whether one change dominates the short history, sum the absolute differences in survival over ages 21–100 for each pair of consecutive tables. Divide the largest of these four sums by their total. An unchanged history has share zero. This is `trend_guard.largest_change_share`.

If the share exceeds one half, one transition accounts for more movement than all the others combined. In that case `fallback_to_median` is true. Use the median survival at each five-year boundary, exactly as in `flat_shape`. A sudden shift can affect several successive tables and give a misleading slope. This rule cannot tell whether a change is permanent or anticipate a shock absent from the published history.

Otherwise, for each five-year age band beginning at b, fit a repeated-median slope to the logarithm of the cumulative hazard H. For target year T, compute

```text
Hᵧ = log(Pᵧ(b) / Pᵧ(b+5))
zᵧ = log(Hᵧ)
sᵧ = median over t ≠ y of (zₜ − zᵧ) / (t − y)
s  = median over y of sᵧ
H  = exp(median over y of [zᵧ + s × (T − y)])
```

All bundled bands have positive cumulative hazards. Taking medians twice limits the influence of one unusual table. The elapsed years include the lag between the period and publication. Starting at P(20) = 1, `guarded_trend` multiplies survival by exp(−H/5) at every annual step in the band. It retains this same allocation on fallback. Its direct control `flat_shape` always uses median boundaries.

Three comparisons isolate the choices. `unguarded_trend` always extrapolates. `guarded_half_trend` uses half the slope when extrapolating. `guarded_linked` uses the full guarded five-year hazards and distributes them according to the linked simulation, falling back to `linked_forecast` when the guard triggers.

### Original methods and linked allocation

Each simulation starts from two [linked trajectories](life_course.md) with exchanged marker positions. The default setting averages the raw conditional survival of 64 trajectories, two per seed from 0 to 31. No mortality adjustment from the earlier life-course command enters this stage. Averaging these scenarios is a modeling choice. Their equal weights do not estimate the prevalence of any marker in the United States.

Let M(a) denote the median of the five historical survival probabilities at each age and S(a) the average raw simulation. For `linked_forecast`, the five-year cumulative hazard comes from M. The simulator allocates it across individual years. For the five-year band beginning at b and each a from b through b+4, compute

```text
H(b) = log(M(b) / M(b+5))
w(a) = log(S(a) / S(a+1))
h(a) = H(b) × w(a) / sum(w(b), …, w(b+4))
P(20) = 1
P(a+1) = P(a) × exp(−h(a))
```

If the simulated hazard is zero for a whole band, assign one fifth to each year. The linked forecast matches the historical median at five-year boundaries by construction. `unlinked_shape` replaces the weights with the default adult trajectory. `flat_shape` gives each year equal weight. `median_only` uses the historical medians directly at all ages. `latest_table` repeats the latest eligible curve.

## Retrospective forecast scores

Each error is the mean absolute difference in percentage points at 80 ages, 21–100. Age 20 is the shared starting value. Each target year receives equal weight. The report also retains signed bias, RMSE and maximum error.

| Target | Largest change share | Fallback | Flat | Guarded trend | Guarded linked | Half slope | Unguarded |
|---|---:|:---:|---:|---:|---:|---:|---:|
| 2020 | 39.8% | No | 1.981 | 1.454 | 1.625 | 1.737 | 1.454 |
| 2021 | 38.2% | No | 2.637 | 2.329 | 2.504 | 2.521 | 2.329 |
| 2022 | 38.2% | No | 1.244 | 0.912 | 1.082 | 1.092 | 0.912 |
| 2023 | 86.7% | Yes | 0.450 | 0.450 | 0.374 | 0.450 | 0.447 |
| 2024 | 67.6% | Yes | 0.684 | 0.684 | 0.510 | 0.684 | 5.658 |
| Mean | | | 1.399 | 1.166 | 1.219 | 1.297 | 2.160 |

The original forecasts provide the historical comparisons below.

| Target | Eligible periods | Latest table | Median only | Linked | Unlinked | Flat |
|---|---|---:|---:|---:|---:|---:|
| 2020 | 2013–2017 | 2.041 | 2.221 | 2.157 | 2.154 | 1.981 |
| 2021 | 2014–2018 | 2.938 | 2.878 | 2.812 | 2.810 | 2.637 |
| 2022 | 2014–2018 | 1.545 | 1.484 | 1.419 | 1.417 | 1.244 |
| 2023 | 2016–2020 | 1.831 | 0.342 | 0.374 | 0.357 | 0.450 |
| 2024 | 2017–2021 | 3.239 | 0.448 | 0.510 | 0.511 | 0.684 |
| Mean | | 2.319 | 1.475 | 1.454 | 1.450 | 1.399 |

### Sensitivity and limits

The five targets have **four distinct input windows**. All four contain 2017. The 2021 and 2022 targets share the 2014–2018 tables and identical original forecasts. Their trend slopes are also identical, but 2022 projects one year farther. Both improved, as did 2020. The two later targets used the fallback.

The audit's `trend_sensitivity_mae_pp` re-averages the fixed forecasts after omitting each target year and each input window in turn. The guarded trend retained a 0.160–0.292 point advantage over `flat_shape` after any one year was omitted. Omitting both 2021 and 2022 together gave 0.863 points against 1.038, a 0.176 point reduction before rounding. These checks measure dependence on particular observations. They provide no independent validation or confidence interval.

The fallback matters most for 2024. Extrapolation alone gave 5.658 points of error that year. Share thresholds from 40% through 60% give the same five decisions as 50%. At 75%, 2024 would extrapolate and overall mean error would rise to 2.161 points. This can be checked by selecting the flat or unguarded score for each year using the saved shares.

**Selection used known outcomes.** The five-table window was informed by the published history. Development also explored different historical subsets, direct survival and annual hazard trends, alternative slope estimators, damping, and rules for handling large changes. The reported method uses one rule for every target, with the original equal allocation throughout. The release cutoff limits the numerical inputs but cannot remove hindsight in these choices. The comparison uses current copies of reports, includes a shock and recovery, and has correlated ages and years. Performance on future publications remains unknown.

### Comparing the calibration change alone

Holding the 2019 reference and the 32 pairs fixed, the 0.12.3 procedure scaled each arm using hazards from the unlinked adult. Averaging those adjusted curves gave 4.099 percentage points of mean absolute error against 2023. Pooling the raw curves first and using their age profile to distribute each five-year log hazard from 2019 reduced the error to **0.413 points**. Distributing the same log hazards evenly across ages (`flat_2019`) did slightly better at **0.397 points**. Reusing the 2019 table directly gave 0.474 points.

This retrospective comparison shows that pooling and recalibration improved the population average. It gives no evidence that the linked age profile improved accuracy over an even allocation. An accurate population average can still conceal errors in both arms. The original arm-level measures and `life-course` output remain available.

### Earlier years scored after choosing the method

After fixing the trend rule, we added the [2011 and 2012 tables](period_tables.md) to fill the input gaps for forecasts of 2018 and 2019. They are the two earlier targets supported by these 15 tables and the publication cutoff. Neither target was part of the five-year comparison used to choose the method. Both target tables were already public and had been used as inputs in later years. This is a retrospective check, with overlapping data.

| Target | Eligible periods | Latest table | Flat | Guarded trend | Guarded linked |
|---|---|---:|---:|---:|---:|
| 2018 | 2010–2014 | 0.269 | 0.482 | 0.251 | 0.340 |
| 2019 | 2011–2015 | 0.350 | 0.589 | 0.351 | 0.207 |
| Mean | | 0.309 | 0.535 | 0.301 | 0.274 |

Both years used the trend. It beat the flat allocation in each, but repeating the latest table was slightly more accurate in 2019. The linked method had the lowest two-year mean. Its advantage came entirely from 2019. The report keeps this comparison under `earlier_forecast_check` so the original five-year averages stay comparable.

## A forecast made before 2027

We froze the [2027 curves](../evals/population_2027.json) on December 22, 2026, using the 2020–2024 period tables in this release. Run `biotwinbench population --year 2027` with the default 32 pairs and seed 0 to reproduce them. The largest change share is 34.3%, so the rule extrapolates. Those tables include the recovery after a shock. Extrapolation could substantially overstate future survival if that recovery slows. The forecast has no observed score yet. The [archive test](../tests/test_population_report.py) pins the original file digest so later model changes cannot silently replace the predictions.

When the first complete U.S. national period life table for 2027 is available, use its printed Table 1 survivor counts for the total population. Divide each count at ages 21–100 by the age-20 count. Compare the frozen curves with these 80 proportions using equal-weight mean absolute error in percentage points. The primary comparison is `guarded_trend` against `flat_shape`. Report their signed error difference (trend minus flat) even if the trend loses. Report `guarded_linked` and `latest_table` separately. Use the archived file from this release even if later software or input data change.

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
