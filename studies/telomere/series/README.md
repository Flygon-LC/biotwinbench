# Can a forecast win after the visits are shuffled?

[Open the offline demo](demo.html) · [Standalone checker](check_order.py) · [Forecast scores](target.json) · [Shuffle results](order.json)

Imagine a reading at visit three comes back unusually high. That raises the measured change **into** visit three and lowers the measured change **out of** it. A rule predicting a partial reversal can look useful even when the four readings are in random order.

We applied a fixed reversal rule to two public aging cohorts. After shuffling readings within each person and retraining, the rule beat a demographics and timing model on the cohort average **199 times in 199 shuffles in each cohort**. Changing the input to an earlier pair that shared no reading with the target erased the win in all 199 shuffles in both cohorts. These are repeated diagnostics on the same people. They are neither independent replications nor significance tests. Individual measures can differ.

## The real test

At visit three predict annual change from three to four. In one version the signal is change from two to three (shared reading). In the other it is change from one to two (separate). A [Bogalusa Heart Study paper](https://doi.org/10.1093/gerona/glq223) reported an age-adjusted correlation of −0.390 between adjacent annual blood telomere changes in 271 people. We took that as a fixed rule for standardized residuals across all measures. The issue of regression to the mean is well known and discussed in that paper. This study tests how large a score that simple rule can earn and provides a reusable check.

Positive values are percentage reductions in mean squared error against each named reference. We average percentage reductions equally across measures. Brackets give 95% percentile intervals from 500 paired resamples with refitting, keeping families together in Sweden and people together in California. These intervals are conditional on our analysis choices.

| Predictive comparison on chronological visits | Swedish telomeres | Sweden, nine measures | California, three measures |
|---|---:|---:|---:|
| Shared vs timing and demographics | +16.90 [8.40, 22.98] | +12.28 [7.97, 14.52] | +3.42 [−2.05, 7.99] |
| Separate vs timing and demographics | −15.72 [−27.13, −2.86] | −16.12 [−21.05, −12.38] | −19.56 [−26.28, −13.63] |
| Shared vs refit with latest reading | +7.93 [−7.01, 24.71] | +0.29 [−4.44, 8.60] | −2.51 [−9.75, 4.23] |
| Shared vs refit with all three readings | −12.12 [−26.36, 18.07] | −6.74 [−8.92, 5.56] | −6.57 [−11.40, 1.07] |

The starting reading is available at forecast time. Using it is legitimate. A gain against the first comparator alone cannot establish a biological mechanism. The two signals also differ in recency and duration. The shuffle destroys real chronology, including the original target, so it cannot estimate the fraction of real change due to noise.

We hold out five groups of families or people in turn. Within training, five inner folds select ridge penalties by decades from 0.001 to 100 or an intercept only. The trend uses age, sex, wave labels and gaps where available. Requested dates are treated as known. Separate training fits remove trends from the prior and target rates. We multiply the prior residual by −0.390 and the training ratio of target to prior residual RMS, then add the predicted target trend. For each shuffle the times stay in place and a person's four values change places together across marker positions. Training fits and scaling are redone. A second regression implementation checks the chronological results.

## Check your study without sending data

Run from the replay root with Python 3.11 or later. The first command uses synthetic data. The second reads a local CSV, processes it offline and prints only aggregate diagnostics.

```sh
python3 -I -S studies/telomere/series/check_order.py --verify
python3 -I -S studies/telomere/series/check_order.py --verify /private/path.csv
```

Use the exact header below. Supply at least ten complete rows of finite numbers, one person per row, one measure per file, no identifiers. Times must increase in a common unit. Apply any desired transformation to the readings first. At least one series must vary. Keep the file in an approved local environment outside the project.

```csv
time1,time2,time3,time4,value1,value2,value3,value4
```

For a person's four readings with sample variance s², a uniform random ordering gives each difference expected square 2s². The expected product of two successive differences is −s². It is zero for disjoint pairs. Divide by the corresponding time gaps to calculate rates, pool second moments, then normalize to get correlation r. Against a zero-change baseline the ratio of expected errors gives a gain of 100 × (−2pr − p²) percent when predicting reversal of size p in RMS units. At equal spacing r = −½ for adjacent changes. With p = 0.39 the gain is **+23.79% shared and −15.21% separate**. The optional verification enumerates all 24 orders of each row.

This exact calculation uses all four readings, including the outcome, to describe a shuffle. Never fit a live forecast this way. The trained shuffle experiment has a fitted reference, training-only scaling and averages ratios over finite shuffles. Its mean shared gains were +13.83% in Sweden and +23.52% in California. See [analytical results](placebo.json) for the distinct ratio of expectations.

## Did biological links help?

In the [original comparison](PLAN.md) we used visits one and two only to forecast subsequent changes. In the Swedish blood series, the age-adjusted correlation was −0.219 with the adjacent change and +0.004 with the separate change. The paired difference interval included zero. On 108 eligible people in 90 families, adding physiology, cognition, functional aging and frailty to telomere history increased separated prediction error by 0.41%. The gain interval was −23.24% to +10.80%. No pair among 52 eligible directions cleared the 5% improvement threshold against both linear and quadratic history. Adding the other physical measures in California gave +1.24% [−5.68, 4.21]. These outcomes leave a persistent biological link unproven.

The [multiple comparisons](MULTIPLE.md), [fixed target](TARGET.md), [chronology test](ORDER.md) and [exact calculation](PLACEBO.md) followed earlier results. These are local plans without an external timestamp. Public data and earlier analyses were already familiar to us. Completer selection, timing, assay differences and prior source preprocessing limit generalization. None of these analyses measures telomerase activation, cancer prevention or treatment effects. This work has no leaderboard weight.

## Sources and transformations

* [Li et al., SATSA, supplementary file 2](https://elifesciences.org/articles/51507). We used the first four valid visits per measure, observed age gaps, published indicators and natural logs of positive blood telomere T/S ratios. Telomeres cover 163 people from 131 families. The other eight measures are four methylation clocks, physiological age, cognition, functional aging and frailty. Coverage varies and people overlap.
* Arindam RoyChoudhury, [A Dataset on Body Composition, Strength and Performance in Older Adults, Created from Rancho Bernardo Study, version 4](https://data.mendeley.com/datasets/pfxd9j49xg/4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered DIB4.xlsx to 321 people with four complete positive observations at visits 7–10, used grip in kg, converted subtotal lean and fat mass to kg, assumed nominal four-year spacing and calculated aggregate forecasts. This distinct population repeats the timing test only. It supplies no telomere measurements.

## Reproduce the analyses

Use Python 3.14 and curl on Linux. From the project or extracted kit root run the following commands. The last command downloads the public files to a private cache and checks their hashes. Omit `--download` to reuse a populated cache. No participant records ship with the replay.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/series/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_series
python -m studies.telomere.series.replay
python -m studies.telomere.series.replay "$HOME/.cache/telobench-series" --download
```

The offline replay checks consistency of the plans, six aggregate archives and demonstration. Only the final source replay recomputes all estimates. The full checks include [rate diagnostics](results.json), [forecasts](forecasts.json) and the [cross-measure screen](multiple.json). The Excel reader may warn about a missing default style.
