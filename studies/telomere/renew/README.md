# Ten local samples and a model trained abroad

[Open the experiment](demo.html) · [Estimator](../../../biotwinbench/simulators/telomere_renew.py) · [First result](results.json) · [Calibration](offset.json) · [Subgroups](stress.json) · [Hindsight](ceiling.json)

**A B-cell mutation pattern helped estimate telomeric DNA in two leukemia cohorts once we corrected the average error locally.** Adding the SBS9 fraction to a regression trained abroad cut average squared error on log tumor telomere content by 39.3% in the UK and 43.3% in Spain. Each imported model got the same ten randomly chosen local outcomes to set its intercept. A simple fit using SBS9 alone was competitive in the UK. The evidence for a benefit from importing the model itself is weak.

The first attempt, with no destination tumor outcomes, failed its two-direction test. We developed the calibration check after seeing that failure. These are historical, overlapping analyses of public samples, with no independent blind replication or claim of discovery. In particular, the two directions exchange the same two cohorts. No leaderboard points.

## One measurement, two questions

SBS9 is an estimated fraction of DNA substitutions attributed to a particular mutation pattern associated with B-cell history. The inputs and the telomere estimate come from sequencing of the same specimens. The result concerns how much variation in an assay another measurement can predict. Shared technical errors, subtype, cell mixture or disease biology could explain it. We have no later measurement here. We cannot infer telomere maintenance over time, enzyme activity, fidelity of DNA copying, cancer risk or the safety of any intervention.

### Does the pattern improve a fixed model?

We fit ridge regressions on one cohort with matched comparison log telomere content, log(1 + structural events) and log(1 + substitutions). The expanded regression gets SBS9 as well. Structural counts and signature estimates differ across projects. Both models select their own penalty in five source folds. We freeze all slopes. At the destination, subtract each model’s mean error on the same ten specimens and test on everyone else. Quoted effects use the ratio of mean squared errors, averaged over all possible panels without replacement. Positive means lower error.

| Source → destination | Test cases per split | Without SBS9 | With SBS9 | Error reduction and paired 95% range | Versus a quadratic control |
|---|---:|---:|---:|---:|---:|
| Spain → UK | 450 | 0.2365 | 0.1435 | +39.3% [9.6, 61.0] | +33.4% [9.4, 63.0] |
| UK → Spain | 80 | 0.5086 | 0.2881 | +43.3% [31.0, 55.0] | +41.2% [27.5, 54.3] |
| Spain → Germany | 90 | 0.6092 | 0.5089 | +16.5% [−18.3, 39.7] | +11.8% [−15.6, 48.9] |
| UK → Germany | 90 | 0.6902 | 0.5542 | +19.7% [0.7, 32.5] | +36.8% [−0.4, 58.9] |

The intervals resample people in both cohorts independently 1,000 times and repeat training and tuning with duplicates kept in the same fold. They reflect sampling and fitting conditional on these cohorts and choices. They do not account for trying multiple analyses. Across 50 other fold seeds, the first two point gains ranged from 39.0 to 45.7% and from 43.3 to 43.6%. In 1,000 individual random ten-case panels at the original folds the SBS9 version won 998 and 1,000 times respectively. Those splits reuse the same people.

### Does the lab need a model from abroad?

Each local fit starts from scratch with exactly the same ten labeled samples. It chooses the penalty by leave-one-out validation. Over 1,000 random splits, the imported four-feature regression had lower average error than a local four-feature regression in both leukemia cohorts. But the result depends on the panel.

| Destination | Average reduction versus local four-feature model | Central 95% of individual splits | Fraction of splits won | Fraction won versus local SBS9 alone |
|---|---:|---:|---:|---:|
| UK | 26.5% | −19.3 to 66.1% | 84% | 47% |
| Spain | 33.5% | −34.5 to 73.7% | 73% | 100% |

The middle range describes variability across panels. It is not a confidence interval. Repeating with source resampling and separate test resampling left appreciable risk of losing. With 30 labels, local four-feature fitting won 61% of UK splits and 89% of Spanish splits. For the full set of local controls, including country-specific characteristics, see the ten, thirty and resampled sections in [offset.json](offset.json).

## Why the sample count matters

Let e be the vector of frozen prediction errors, n the destination size and k the number used to estimate an intercept. At zero the loss is the mean of e². For 1 ≤ k < n the exact mean test loss is

    (1 + 1/k) × sum((e − mean(e))²) / (n − 1).

For a uniform disjoint test case and calibration set, the test error has coefficient 1 and the k calibration errors have coefficients −1/k each. They sum to zero. Under sampling without replacement, each error has the population variance and each pair has covariance minus that variance divided by n − 1. Expanding the square gives the expression above. The unit tests enumerate every subset in a small example.

**The common factor cancels between models at every positive budget.** The percentage gains reproduce a centered-error comparison at these folds. This is a way to implement and stress-test that comparison without seeing the remaining test labels. Ten is an example, not an optimal number. With ten instead of zero, the SBS9 model’s own MSE falls from 0.2612 to 0.1435 in the UK and only from 0.3006 to 0.2881 in Spain. A nonrandom reference panel can behave quite differently.

## What fails and what survives

* **Zero local outcomes.** The [initial plan](PLAN.md) used within-batch percentiles and assumed the mean log tumor-to-comparison ratio traveled. The SBS9 gain against linear controls was 23.8% [−2.7, 35.7] in the UK and 29.5% [18.9, 38.4] in Spain. Mean log errors were −0.346 and +0.346. The raw source-only fit increased UK error by 21.7% and reduced Spanish error by 34.5%. The earlier clone study used different tuning partitions. Its figures are distinct.
* **Presence versus amount.** Relative to replacing the fraction with a presence flag, the calibrated model reduced MSE by 20.5% [5.0, 39.5] in the UK and 13.2% [0.13, 26.5] in Spain. The latter lower bound is fragile. Pair ordering in Spain was actually better with the flag (76.9% versus 75.7%). In Germany the flag beat both imports on average.
* **Selection and specificity.** Among the 197 UK and 39 Spanish specimens with positive SBS9, calibrating separately in that subgroup gave gains against the basic model of 21.5% [−9.3, 48.8] and 24.9% [4.5, 44.3]. Estimates within each numeric Sanger IGHV subgroup in the UK are in [stress.json](stress.json). Predicting matched comparison content instead, with that input removed, showed no clear gain. UK high-SBS9-only calibration reduced the average gain to 8.8%. In Germany choosing only the highest fractions for calibration **increased** error by 82.3% and 55.6% versus the corresponding controls. Such comparisons also change the remaining test set.
* **An unfair test.** We gave a quadratic model of the three basic measurements every destination outcome, including test answers. For any single fixed mapping in that span, this least-squares solution minimizes the average error over every test complement. Our calibrated SBS9 fit beat this point estimate by 16.1% [−25.9, 27.8] in the UK and 11.7% [−50.5, 31.1] in Spain. Both intervals include losses. Both German comparisons clearly favored hindsight. The hindsight comparison with all local covariates also beat our point estimates in both leukemia studies. These fits are optimistic, especially after resampling rows. They bound only a specified class of fixed mappings.
* **Against the simplest alternative.** Against estimating just the destination mean on the same ten outcomes, gains were 31.95% [−2.16, 42.22] in the UK and 44.73% [30.69, 56.93] in Spain. This uncertainty limits claims of general predictive reliability.

[Calibration decisions](OFFSET.md), [stress checks](STRESS.md) and [hindsight decisions](CEILING.md) were written in sequence locally. File hashes detect later changes. They provide no outside timestamp. The next discriminating test would use a third independent CLL cohort, a fixed measurement pipeline and a separate telomere assay, with evaluation controlled by someone outside this analysis. A later sample from the same people would be needed for a time forecast.

## Sources and replay

* [Robbe and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC9649442/) supplied UK CLL tables S2, S3 and S26 and Extended Data Fig. 8a. Of 485 samples, 460 had a structural count. Their selected IGHV status can itself use SBS9. Only 245 cases have a numeric Sanger value here.
* [Sieverling and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC7002710/) and [UCSC Xena PCAWG](https://pcawg.xenahubs.net/) supplied Spanish CLL and German B-cell non-Hodgkin lymphoma summaries. These two cohorts share data processing. The German shift changes disease and country together. Counts, purity, ploidy, sampling and assay differences can affect performance.
* Two readers check joins by position and name. The imported reader also validates survival fields for historical compatibility. No survival fields enter a predictor. Source terms apply. No specimen rows, identifiers or workbooks are included.

Open demo.html offline. From the extracted package root use Linux with Python 3.14. Run the fast archive checks first. The last command downloads ten public files into a private cache outside this directory, verifies digests and recomputes all four analyses. A second implementation using augmented least squares and pairwise error differences cross-checks 656 points across four calibration curves per transfer. It shares the input tables. Omit the download flag if files are cached.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/renew/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_renew
python -m studies.telomere.renew.replay
python -m studies.telomere.renew.replay "$HOME/.cache/telobench-renew" --download
```
