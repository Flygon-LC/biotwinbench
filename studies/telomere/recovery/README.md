# TeloBench · What does the G-tail tell us about recovery?

**A paired blood measurement helped predict the exposed tip of a telomere. The liver readings failed the recovery test.** This is a retrospective comparison using a public study with known results. No competition score, clinical recommendation or validated intervention follows from it.

[Offline demo](demo.html) · [Model](../../../biotwinbench/simulators/telomere_recovery.py) · [Recovery plan](PLAN.md) · [Results](results.json)

## What was measured

[Liu et al., PLOS ONE (2019), S1 Table](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0213462) measured relative total telomere length and relative G-tail length in blood and liver. The G-tail is the single-stranded tip. We used 30 left and 24 right liver donors, excluding one other procedure. We ignored recipient outcomes, hospital course and surgery details beyond procedure type. The modeled outcome is CT volume change seven days after surgery. Volume is a proxy for anatomical recovery. It does not measure cell divisions, restored function, long-term aging, proofreading errors or cancer risk.

We reproduced the published right-donor association in Figure 6E (slope −34.86, intercept 141.19, R² 0.183, n = 24). It was known when we specified the comparison. An association in one subgroup need not help prediction after accounting for the starting volumes.

## Did the tissue sample help with recovery?

Hold out each donor. Refit every model on the others. Median imputation of the one missing BMI, scaling, all products for the quadratic model and tuning by inner leave-one-out stay within training. Compare mean squared errors using 100 × (1 − new / reference). Positive means the extra measurement helped. Intervals are 2.5th to 97.5th percentiles from 5,000 paired resamples of fixed out-of-fold errors within procedure. They omit training and study selection uncertainty. Folds overlap. Many contrasts are exploratory and have no multiplicity correction.

| Added to the refitted recovery model | Linear reduction | Quadratic reduction |
|---|---:|---:|
| Blood readings beyond clinical and volume predictors | +13.4% [−10.5, 29.7] | +12.8% [−3.6, 23.5] |
| Liver readings beyond clinical, volume and blood | −12.6% [−36.4, 2.3] | +1.4% [−10.3, 8.4] |
| Same liver comparison with growth divided by original volume | −1.3% [−12.5, 7.5] | −7.8% [−18.6, −0.5] |

Both families missed the recovery gate. Replacing the matched liver pair with another donor's pair from the same procedure barely changed prediction. Training on the opposite procedure made the liver addition harmful on average in both families. Even within the published right subgroup, incremental gains were −37.9% and +2.1%. These results do not exclude a small effect.

## How much does geometry explain?

The model restores a fraction a of missing volume. For projected remnant R and original volume T it predicts an increase a(T − R), or 100a(T/R − 1) percent of the remnant. This one-parameter rule reduced squared error by 21.8% [6.8, 31.8] over a procedure average but only 5.7% [−7.7, 12.3] over a line in R/T. Using original volume as denominator weakened both comparisons. The same starting estimate enters the outcome and predictor.

[External calibration design](CALIBRATION.md) · [Summary replay](calibration.json)

We checked the pooled 37.36% estimate against two published right-donor summaries. The studies here contain no paired telomere inputs for this test. The observed rates are ratios of means. The original model used least squares on relative growth. These need not estimate the same quantity if recovery fractions vary. Bias is predicted minus reported. One cubic centimetre equals one mL.

| Source | N | Observed share restored | Model bias | Worst-correlation sensitivity for share |
|---|---:|---:|---:|---:|
| [Kim et al., Table II](https://pmc.ncbi.nlm.nih.gov/articles/PMC4386153/) | 50 | 23.75% | +110.6 mL | 12.5–36.3% |
| [Lee et al., Results and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9832594/) | 525 | 49.73% | −93.1 mL | 46.2–53.6% |

Even choosing a after seeing both results cannot bring both absolute mean errors below **101.5 mL** on these reported numbers. The optimum sets the two signed biases equal and opposite, giving a = (193.08 + 374.2) / (812.82 + 752.4). This arithmetic describes two samples. It says nothing about a richer model that allows different rates by donor or site.

For a residual that is a linear combination of volumes, multiply each marginal SD by its absolute coefficient. The sum bounds the residual SD above by the triangle inequality. The largest term less the sum of the others, floored at zero, bounds it below. Combining these with bias bounds individual RMSE. For Lee the common rule must improve over no growth on the published moments (at most 259.75 vs 392.12 mL). For Kim the bounds overlap. We cannot establish superiority over the fitted linear alternative at either site. We invert approximate normal tests of zero mean error using the upper SD bound at each rate and two-site Bonferroni correction. This sensitivity calculation depends on the assumptions in the design. It does not account for site selection or systematic differences in segmentation, cohorts and scan timing.

## Can we at least predict the other assay?

[Assay design](OVERHANG.md) · [All comparisons](overhang.json) · [Scale correction](STABILITY.md) · [Corrected results](stability.json)

We took the published Pearson correlations in [Sato et al., Iwaki, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10609662/) from 1,064 people. The age-adjusted partial correlation is (0.38 − 0.40 × 0.24) / √((1 − 0.40²)(1 − 0.24²)) = 0.3192. Predict G-tail by adding that weight times the unexpected part of total length, scaled to G-tail units, to a local regression. The weight alone transfers unchanged. Means and residual scales require training donors from the destination study. Both papers reported the associations before this exercise.

* In blood, the external link reduced squared error by 43.2% [35.6, 51.3] and 36.6% [29.4, 43.8] over separate linear and quadratic controls already given the opposite tissue. Free refits with the matched input gained 57.8% and 20.5%. Matching beat same-procedure donor substitution and using the opposite tissue. Gains over baseline stayed positive when training on one procedure and testing the other. The blood information check passed. The fixed rule failed the superiority check.
* In liver, both fixed-link estimates were near +17%, with both ranges spanning zero. Free refits lost ground. The signal check failed.
* In [Nezu et al., Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4563121/) the unadjusted blood rank correlation was 0.406 (n = 102). For standardized ranks already known, 2wρ − w² gives a 15.7% squared-error reduction over the mean rank with the same weight w. This is an algebraic diagnostic on a published statistic.
* In the post-score checks, estimating residual scales from inner held-out predictions reduced quadratic cross-procedure liver RMSE from 46.44 to 8.23 scaled assay units. Near interpolation had collapsed a training SD to 0.00463. The correction leaves unstable conditional means. Age and total length alone reached 0.67. In blood the simple regression also beat the transferred rule with age-only adjustment (0.742 vs 0.920 when hiding one person).

**Why the blood result needs caution.** Total includes the tip and the two assays use related methods on the same sample. [Measurement sensitivity](noise.json) uses the Iwaki means and SDs from Table 1. Suppose additive errors are orthogonal to age and true readings and each error SD is at most c times the corresponding root mean square reading. By Cauchy–Schwarz, shared error covariance is at most c² times the product of those two RMS readings. At c = 5% this could account for up to 42.2% of the age-adjusted covariance. At 7.70% it could account for all of it. The paper's reported assay variability below 5% does **not** bound all sample handling, DNA normalization, part–whole dependence or other systematic effects. This is a hypothetical sensitivity analysis, independent of the donor error estimates.

## Replay from the project root

Use Python 3.11+ with NumPy and openpyxl. The first command below that uses the network is the evaluation with `--download`. Only the pinned public workbook enters the local cache. The other studies' summary inputs are transcribed in code, so automated replay cannot verify the transcription. Keep the source workbook private. No participant rows enter the report or the demo.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python3 -m studies.telomere.recovery.evaluate "$data" --download --check
for module in calibration overhang stability
do
    python3 -m "studies.telomere.recovery.$module" "$data" --check
done
python3 -m studies.telomere.recovery.noise --check
python3 -m studies.telomere.recovery.demo --check
python3 -m unittest tests.test_telo_recovery
```
