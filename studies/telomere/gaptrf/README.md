# Does an early change in telomere length persist?

**The first interval failed to improve forecasts of the third.** Across 34 cultured human cell lines, a fitted persistence rule cut mean squared error by 89% compared with repeating the first rate. Using the average third rate from the other lines was more accurate. The persistence rule raised error by 18.6% against that average.

[Original plan](PLAN.md) · [Aggregate scores](results.json) · [Follow-up plan](FOLLOWUP.md) · [Forecast implementation](../../../biotwinbench/simulators/telomere_gaptrf.py)

## Why skip an interval?

[Wu et al., Figure 2B](https://pmc.ncbi.nlm.nih.gov/articles/PMC12727880/#Fig2) report changes in mean telomere length measured by terminal restriction fragment (TRF) analysis. The units are base pairs per population doubling (bp/PD). The figure caption describes **consecutive increments** separated by at least ten population doublings. The [public workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC12727880.1/41467_2025_67190_MOESM12_ESM.xlsx) labels the first three changes T1, T2 and T3. We interpret these as rates across successive pairs of measurements.

| Rate | Endpoints | Role in the principal test |
|---|---|---|
| T1 | A → B | Only input from the held-out line |
| T2 | B → C | Withheld |
| T3 | C → D | Outcome |

If the reading at B happens to be high, the first rate goes up and the second goes down. T1 and T3 have no endpoint in common under the published interval definition. The sheet gives no raw endpoints, dates or division counts to independently reconstruct the rates. Adjacent intervals also differ in forecast horizon, so comparing them cannot identify measurement noise.

The workbook contains 38 distinct line labels. Four have two intervals, 26 have three, seven have four and one has six populated rate columns. We ignore values after T3, including the duplicated T5 header. The primary comparison requires the third reading, which selects lines with longer follow-up. No cross-time assay averages, cell classifications or later rates enter the forecasts for a held-out line.

## What did the fitted rule learn?

For each held-out line, estimate the slope of later on earlier rate in the other 33 lines and limit it to the range from zero to one. Predict the training mean later rate plus that slope times the line's deviation from the training mean earlier rate. The rule permits persistence or shrinkage to the mean. A separate unrestricted fit permits reversal.

| T3 forecast on the same 34 lines | Root mean squared error, bp/PD | Mean absolute error, bp/PD | MSE gain vs training mean |
|---|---:|---:|---:|
| Training mean | 161.86 | 93.45 | 0% |
| Training median | 159.96 | 86.77 | +2.3% |
| Zero change | 159.77 | 84.95 | +2.6% |
| Repeat T1 | 533.32 | 230.25 | −985.7% |
| **Persistence from T1** | **176.28** | **96.84** | **−18.6%** |
| Unrestricted slope from T1 | 198.17 | 108.29 | −49.9% |
| Slope from −1 to 0 | 185.46 | 104.90 | −31.3% |
| Persistence with extreme values clipped | 163.36 | 89.70 | −1.9% |
| Repeat T2 | 143.33 | 98.01 | +21.6% |
| Persistence from T2 | 162.12 | 101.28 | −0.3% |
| Persistence from average of T1 and T2 | 175.37 | 96.63 | −17.4% |

Positive percentages mean lower mean squared error (MSE). For clipping, each fit uses the training 10th and 90th percentiles of each variable separately. We clip the test input and score the unchanged target. The last three rows have access to one additional interval of history. Each comparison gives equal weight to lines.

The main forecast matched the training mean in 33 folds and lost in one. Every single-line omission followed by full refitting still gave a loss. Of 561 possible two-line omissions, one gave a gain, four tied and 556 lost. The unrestricted slope on all 34 pairs was −0.160 with a resampling range of −0.346 to +0.205. Spearman correlation was −0.128. Neither a persistent direction nor a reversal was established.

The 95% percentile range for the persistence gain against the mean was **−135.0% to +0.6%**. In 9,999 random reassignments of first rates, 9,844 matched or exceeded the actual gain after refitting, giving a one-sided fraction of 0.9845 with the plus-one correction. That diagnostic assumes exchangeability, which differences among cell lines could violate. The pre-specified requirements failed. Predicting T2 from T1 with the same persistence model also raised error by 9.6% in these 34 lines and by 7.9% in all 38.

## Two checks chosen after seeing the results

**Could another fixed weight help?** Allow any common nonnegative slope b and refit the intercept on the other lines each time. For any held-out line, the deviation from the other lines' average equals 34/33 times the deviation from the full-group average. Let x and y be those leave-one-out deviations for T1 and T3. The change in MSE from the training mean is the average of (y − bx)² − y². In these data it equals approximately

    66,368.66 × b + 207,530.80 × b²

Both coefficients are positive. Even choosing the weight after seeing every result, the smallest error occurs at **b = 0**. This bound is specific to one common slope with refitted intercepts. The primary model learns a separate slope in each fold. The bound does not cover nonlinear rules.

**Why did repeating T2 look good?** It beat the training mean on 14 of 34 lines and had higher mean absolute error. One line contributed 1.96 times the net sum of squared-error savings with fits fixed. After omitting one line at a time and refitting, 33 estimates were positive and one was a 44.8% loss. The resampling range was −170.2% to +69.0%. These figures give little reason to rely on the apparent gain.

## Limits and replay

We drew 5,000 bootstrap samples of whole lines with replacement. Each draw refits both forecasts and the mean, excluding all copies of a held-out line together and weighting the score by the number of copies. Paired comparisons of the 34-line forecasts use the same resamples. Percentiles describe variation under resampling from this selected panel. They omit uncertainty from study selection, shared laboratory effects, possible related lines and previous hypotheses. Overlapping training sets make the individual fold results dependent.

The [paper](https://doi.org/10.1038/s41467-025-67190-w) selected lines to represent different telomere maintenance phenotypes. This is a retrospective prediction exercise in cultures from one study. The plans are local records with checksums and no external timestamp. The findings cannot establish a mechanism, predict human aging or address treatment safety. No official benchmark score changes.

Run from the project root on Linux. We used Python 3.14, NumPy 2.5.4 and openpyxl 3.1.5. The unit tests use synthetic inputs and bundled aggregates. The full replay downloads the checksum-pinned workbook into a separate private directory, rebuilds the scores, and compares the rounded aggregates with the archived report.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/gaptrf/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_gaptrf
python -m studies.telomere.gaptrf.replay "$HOME/.cache/telobench-gaptrf" --download --check
```

Omit `--download` to reuse the verified file. Omit `--check` to print the aggregate report. No line-level measurements or identifiers ship with this study. The original data remain subject to the publisher's terms.
