# Two assays, seven reversals

[Interactive results](demo.html) · [Offline checker](check_curve.py) · [Simulator](../../../biotwinbench/simulators/telomere_redistribution.py) · [Study plan](PLAN.md)

**Even with all the answers, a single order-preserving qPCR conversion could reduce squared error in Southern blot changes by only 3.021% compared with assigning the same mean change to everyone.** This is an exact statement about 20 published pairs at recorded precision. Allowing one extra adjustment shared across participants raised the ceiling to 62.089%. Both numbers use the answers and describe what a model can fit. Neither is a held-out score.

The original simulator test failed. A model of telomere length distributions learned from people of different ages underestimated the one-year buildup of short readings in a separate publication. That finding prompted the calibration study below. This work is retrospective and unranked. It does not establish that any assay measures true biological change, or that changing telomerase or polymerase activity would be beneficial or safe.

## Check the limit with no dependencies

From this directory use Python 3.11 or later. The checker reads a local CSV and prints only summary numbers. It never uploads or writes the data. Use approved local data only. Exact arithmetic is intended for small research panels.

```sh
python -I -S check_curve.py measurements.csv
python -I -S check_curve.py measurements.csv --offset
python -I -S check_curve.py measurements.csv --reverse
```

Provide these four headers in order and one row per person, using the same units across visits within each assay. Illustrative data follow.

```csv
source_before,source_after,target_before,target_after
1.4,1.1,6.7,6.4
1.1,1.2,6.8,6.6
1.2,1.2,6.4,6.5
```

For the paper example, download the [empirical CSV](https://zenodo.org/records/3929510/files/empirical%20data.csv) to a private working directory. The full replay below handles this automatically.

```sh
python -I -S check_curve.py "$HOME/.cache/telobench-redistribution/twin.csv" --nettle
```

The ratio should be **64166/66165**. A ratio above one means that even the best allowed curve does worse than the sample average change.

## What the calculation proves

[Nettle et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8245883/) already showed that two assays can correlate strongly at each visit yet agree much less on change. Their [published measurements](https://zenodo.org/records/3929510) cover 20 men at two visits about 6.6 years apart. Correlations in the recorded raw data were 0.900 and 0.849 at the visits and 0.479 for changes. The signs differed in seven pairs. We previously used these data to test forecasting from the first visit. Here the question is whether a better conversion could repair the disagreement even after seeing both visits.

Let x be a source reading and y the target. Let d be target loss, first minus second. Any nondecreasing function on the observed source levels is a constant plus a sum of steps with nonnegative heights. Each possible gap between distinct readings gives a column of A. Its value for a person is the indicator of being above the gap at the first visit minus the same indicator at the second. The unknown constant cancels. All possible predicted changes are exactly Aw with w nonnegative.

Minimize the sum of squared residuals over w. For a candidate w the checker forms r = d − Aw. It verifies w ≥ 0, every entry of Aᵀr ≤ 0, and rᵀAw = 0. For any other nonnegative vector v, expanding the error gives

```
||d − Av||² = ||r||² + ||A(w − v)||² − 2 rᵀAv ≥ ||r||².
```

This certifies a global minimum without assuming a family of curves or a smoothness setting. It includes plateaus. The offset version centers the columns and the target, equivalent to allowing one shared additive change. That is a different model. A constant added to both visits of the same calibration would cancel.

| Task | Minimum squared error as % of no-change error | Best reduction relative to the mean change |
|---|---:|---:|
| qPCR → Southern blot | 41.37 | 3.02% |
| Southern blot → qPCR | 33.31 | 64.22% |
| qPCR → Southern blot with shared adjustment | 16.17 | 62.09% |

The mean comparator knows the sample's actual mean change. The static conversion gets all target changes but lacks a free change intercept. Comparing directions changes the outcome and the denominator. With logarithmic readings, the static qPCR to blot minimum retained 45.90% of no-change squared error.

**The 3% figure is sensitive.** Removing one person at a time and refitting changes the best reduction to between −9.7% and +29.9%. Five omissions put the optimum behind the mean. Allowing either ordering of the tied qPCR readings raises the ceiling to 10.8% with target values fixed. If readings were rounded to the nearest 0.0001 qPCR unit and 0.01 kb, a conservative bound guarantees at least 30.88% of no-change error remains. That last denominator is different from the mean comparator. These are finite-sample checks, not population confidence intervals.

The [exact check](certificate.py) uses a numerical solver to propose active columns, then rational arithmetic to prove optimality. The [standalone checker](check_curve.py) finds the solution independently using rational arithmetic throughout. The [level tradeoff](tradeoff.json) also penalizes errors at individual visits. Requiring level error no worse than the pooled straight line did not sharpen the bound on the grid tested. See the [calibration plan](CALIBRATION.md), [raw and log checks](calibration.json), [rounding plan](CERTIFICATE.md), [certificates](certificate.json) and [tradeoff plan](TRADEOFF.md).

### What actually predicted a held-out reading?

Hide one person's target follow-up. Refit each linear rule on the other 19. A conversion fitted to individual levels increased change error by 79.7% versus the training mean change. Regressing target loss directly on source loss reduced error by 5.3%, with a paired 95% resampling range from −82.8% to +47.3%. These rules have different constraints.

Using ridge on both initial readings plus the later qPCR reading reduced squared Southern blot error by 22.9% [−5.1, +40.7] versus the refit with only the two initial readings. Versus giving the model a different person's later qPCR reading it reduced error by 66.3% [46.5, 79.8]. We averaged over every wrong donor for each test person. Breaking the pairing is a much weaker comparison. This is reconstruction with another follow-up measurement. Earlier readings alone did not demonstrate a reproducible gain. The intervals reuse fitted predictions and resample people 10,000 times. The archive also reports full omission refits.

### A separate population

In [Lai et al., 2022](https://doi.org/10.3389/fimmu.2022.966301), all 75 transplant pairs had shorter recipient readings on Southern blot and TeSLA. Only 42 of the 73 pairs with qPCR showed shortening on that assay. At least 31 pairs therefore cannot have positive predicted shortening under a common nondecreasing conversion from qPCR. These are donor and recipient comparisons across people. They do not replicate the 3% result.

With n observations of mean loss m and centered sum of squares S, the sum of any k losses is at least km − √(Sk(n−k)/n), by projecting the subset indicator off the constant vector and applying Cauchy–Schwarz. When positive, squaring this bound and dividing by k lower-bounds squared error on those k pairs. Conservatively allowing rounded means and SDs and either SD denominator, the minimum RMSE across all 73 is at least 67 bp for Southern blot and 35 bp for TeSLA. No identities are required. An additive change intercept removes this sign argument.

## How we reached this question

[Original results](results.json) · [Measurement checks](contrast.json) · [Window analysis](window.json)

We digitized the four age-class densities in [Lai et al., 2023, Figure 4](https://doi.org/10.1111/acel.13844). The paper describes 54,399 measured telomeres in 334 people. Training used **four curves**. We did not treat the molecules as independent participants. The reconstructed means are 5.36, 4.37, 4.06 and 3.58 kb. The replay uses three color tolerances and reports overlaid sections that needed interpolation.

For each quantile we fit its length against the group's mean length. The [model](../../../biotwinbench/simulators/telomere_redistribution.py) sorts the fitted quantiles and projects them onto nonnegative lengths of the requested mean. This is a model of population distributions. It cannot track individual chromosome ends. Controls fit a common shape under equal loss or proportional scaling, an independently fitted mean and spread, or a separate regression at every threshold.

We tested the predicted change in cumulative fractions against [Lai et al., 2017, Figure 6c](https://doi.org/10.1038/s41467-017-01291-z). Fifteen adults had two visits one year apart. We used age 60, the midpoint of the reported range, and the reported sex mix in the 2023 age equation. The equation predicted 14 bp of loss. The plotted TeSLA mean indicated about 191 bp. Estimated increase below 3 kb was 0.26 percentage points against an observed 3.74. Giving the simulator the observed average loss and the pooled midpoint raised the estimate to 3.45. That second calculation uses outcome information.

| Change model | Age only, full | Age only, short | Given average, full | Given average, short |
|---|---:|---:|---:|---:|
| Quantile model | 4.60 | 6.82 | 0.81 | 1.60 |
| Equal loss | 4.64 | 6.61 | 0.50 | 0.41 |
| Proportional scaling | 4.62 | 7.04 | 1.01 | 1.99 |
| Fitted spread | 4.63 | 6.90 | 0.72 | 1.03 |
| Separate threshold regressions | 4.72 | 7.31 | 1.27 | 2.53 |
| No change | 5.24 | 7.85 | 5.24 | 7.85 |

Entries are mean squared errors in squared percentage points, lower is better. Full covers 0.5–12 kb every 0.1 kb. Short stops at 3 kb. The cutoffs describe a single aggregate curve. There are no independent participant intervals for these scores. The small advantage over equal loss on the full age-only curve reversed for the short range at ages 51, 60 and 69. Equal loss won the full comparison with the measured mean supplied under each age-class omission. The original criterion failed.

Conditional on the two reported means, the predicted increase below 3 kb was 8.63 points in the transplant comparison versus 8.40 from rounded table entries. Equal loss predicted 8.56. The training study included transplant donors, so participant overlap is possible. In [Raj et al., Table 1](https://doi.org/10.1111/bjh.18945) the corresponding contrast between 22 controls and 18 people with telomere biology disorders was 32.76 predicted versus 37.38 observed. At 1.6 kb it was 28.64 versus 28.89. These are published group contrasts. We used no restricted records. The affected mean is outside the training range.

### The assay problem

For the 15 people in the one-year study we extracted marker centers for each assay from Figure 6a–b. The mean losses were about 192 and 37 bp. Approximate t intervals were 43–341 and −48–122 bp. The individual matches between methods are unknown from the plot. Sorting changes in the same and reverse orders gives the narrowest and widest possible paired intervals for their difference. The latter spans −77 to +387 bp. We cannot resolve a population difference from these charts alone.

For TeSLA the markers imply a standard error of about 70 bp and a t statistic of 2.76. The plotted half bar measures about 149 bp, consistent with roughly a 95% half-width. The caption describes SEM. We kept the planned bar sensitivity and separately repeated it with the marker estimate. See the [uncertainty and transfer checks](CONTRAST.md).

Integrating the plotted cumulative differences gives 194 and 37 bp. Restricting the integral to 2–20 kb leaves 157 and 37 bp. About 76% of the original gap remains. This calculation clamps shorter readings at the cutoff. Discarding shorter readings would also change the denominator. We tried that scenario with an external baseline distribution as a proxy. It performed worse than predicting no change. The 2 kb cutoff here is a hypothesis, not a verified detection limit for that experiment. The [window analysis](WINDOW.md) also reports alternative cutoffs. The observed peaks at 5.30 and 1.22 percentage points differ by 4.08 points. A strictly increasing change of units over matching full supports would preserve peak height. The published traces have finite resolution and different ranges.

In [Steenstrup et al., Table 4](https://doi.org/10.1007/s10654-013-9780-4), 80 Danish twins had two measurements. Given the observed overall change, the quantile model estimated average loss in the shortest quarter and half by sex with 33 bp RMSE. A simple control scaled the loss by distance above that study’s stated 2 kb scanning floor and achieved 15 bp RMSE. These four cells overlap. This exploratory comparison cannot identify the cause of the change.

## Full replay

The [input reader](sources.py) pins all six files by digest. The reports use published data and diagrams with local plan hashes. We knew the literature and saw figures before digitizing them. The analyses after the original test were selected after inspecting results. No outside registration or scientific sign-off.

From the project root in a separate Python 3.13 environment

```sh
python -m pip install numpy==2.5.5 scipy==1.18.1 pillow==13.0.0 pymupdf==2.3
python -m unittest tests.test_telo_redistribution
python -m studies.telomere.redistribution.replay ~/.cache/telobench-redistribution --download
```

Use a private cache outside the project. Omit the download flag to repeat offline. Source terms apply separately. The standalone archive includes code, local plans and aggregate results only.
