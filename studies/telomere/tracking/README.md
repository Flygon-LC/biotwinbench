# When two people change the answer

[Try the wrong sample test](identity.html) in a third study with family and assay holdouts. [Evidence and limits](FINDINGS.md).

[Open the offline explorer](demo.html) · [Original analysis plan](PLAN.md) · [Full results](results.json)

**We found a way to make a small cross-tissue forecast less fragile.** In 24 people with two blood readings around surgery, we removed every pair of people and refit the models each time. Adding pre-surgery oral measurements lost its advantage in 49 of 276 subsets. With a correction for uncertain estimates, the gain survived all 276. All subsets overlap and only 12 people had an oral measurement. The correction came after seeing the failures.

In a second study, an age curve from another population predicted the group's average change remarkably closely. A regression trained on the other children forecast individual measurements better. Neither study establishes a biological mechanism or changes the leaderboard.

## From oral measurements to blood

We used the public [Iowa Research Online dataset](https://doi.org/10.25820/data.007801) by Carver, Hing, Elser, Lussier, Yamanashi, Howard, Kawasaki, Shinozaki and Stevens, under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). The [original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10954899/) studied relationships between brain and peripheral tissues in people undergoing epilepsy surgery. We used only pre-surgery sources. The second blood sample was collected in the operating room. The time between draws is too short to study aging. Repeated measurements can help by averaging assay noise or reflecting cell composition. We cannot separate those explanations from shared biology.

We scored the natural log of the relative telomere assay signal (T/S). Each held-out prediction excludes that person's target entirely. The baseline uses age, sex, pre-surgery blood and indicators for which source samples exist. The joint regression also uses the available oral readings. Both use ridge regression. The original baseline penalty was 0.1. For the joint and retuned baselines, an inner leave-one-person-out loop chooses a penalty from 0.001 through 100 by decades. Imputation, scaling and all fits use training data only.

Instead of estimating every cross-tissue coefficient from the 24 people, our model borrows one correlation (0.168531) from the [earlier five-organ study](../tissues/README.md) of [GTEx](https://doi.org/10.1126/science.aaz6876). Each oral source is adjusted for age, sex and pre-blood using its observed training samples. The standardized source residuals are combined using the external loading in [PLAN.md](PLAN.md). People with neither oral measurement keep the baseline prediction.

### Stability costs something

The table shows percent reduction in mean squared log error. Positive means lower error. Ranges are paired 95% bootstrap percentiles with fixed predictions. Each deleted pair triggers a fresh set of 22 held-out fits. The last two columns compare the update with its own baseline on those subsets.

| Model | Versus own baseline, all 24 | Versus joint regression, all 24 | Subsets with no gain | Worst gain |
|---|---:|---:|---:|---:|
| Original | +15.26 [3.00, 29.55] | −6.3 | 49/276 | −451.21 |
| Corrected | +10.91 [2.75, 21.33] | −11.8 | 0/276 | +2.98 |
| Corrected and capped | +9.87 [2.61, 18.67] | −13.1 | 0/276 | +3.07 |
| Retuned baseline, original update | +14.63 [2.36, 29.26] | +6.0 | 52/276 | −550.93 |
| Retuned baseline, corrected | +11.23 [2.90, 22.17] | +2.31 [−8.13, 14.32] | 0/276 | +3.53 |
| Retuned baseline, corrected and capped | +10.63 [3.18, 20.11] | +1.6 | 0/276 | +3.27 |

**Why the correction helps.** Small samples can produce very small residuals in training, making an ordinary held-out reading look extreme. The [correction](PRECISION.md) estimates how much larger the prediction error should be than the training residual. It uses each fit's smoothing weights and assumes equal independent noise with negligible bias. The optional cap limits each adjusted residual to two units in either direction. The uncapped correction alone removed the reversals. With a retuned baseline it also raised full-sample error from 0.40691 to 0.42311. Joint regression scored 0.43309 and the retuned baseline 0.47665. The corrected forecast and the retuned baseline each identified three of the six lowest readings.

**Does matching matter?** Nine of the 12 people with oral readings improved under the original update. Keeping source availability fixed gives 5! × 2! × 5! = 28,800 assignments. We refit source models on every assignment. On squared error, 877 assignments matched or beat the original, 851 the corrected and 559 the capped forecast, all with the fixed target penalty. These counts include the real assignment. The earlier 9,999 shuffles moved fitted residuals and were too encouraging. The 'movable' field counts all rows in nonsingleton availability groups, including 12 with no signal. Even the full enumeration is descriptive because people within a group can differ in age and starting values.

**What failed?** The original linear refit with oral readings improved over its independently tuned baseline by 9.14% [−2.65, 20.65]. The quadratic refit was unstable and substantially worse. The original test required gains for both. In the other direction, earlier blood improved the corrected fixed-penalty forecast of a later cheek sample by 4.47% and worsened saliva error by 5.48%. Both ranges included zero. Each outcome had nine paired readings with seven and four available earlier blood readings respectively. These outcomes were first scored after specifying the correction, but overlap in people and come from home collections without a common follow-up interval. A separate cortex test in 30 people gave +4.54% [−22.55, 23.79] for the original update. In 18 people with both blood and saliva the two-source gain was negative.

## From three months to age two

The [Dutch cohort paper](https://doi.org/10.1371/journal.pone.0246400) and [S1 dataset](https://doi.org/10.1371/journal.pone.0246400.s001) include 145 term-born children. There are 125 initial and 132 later readings, with 112 pairs. Each child's samples shared an assay plate, which can induce correlated errors. We knew the published average decline before the analysis.

We placed every child's initial log T/S relative to the mean of all 125 initial readings. The model retained 0.677865 of that deviation, an estimate from 535 pairs in [WASH Benefits Bangladesh](https://elifesciences.org/articles/60389) ([source](https://osf.io/9snat/)). The common shift came from [Aubert et al., Table 1](https://doi.org/10.1371/journal.pgen.1002696). The fitted lymphocyte profile moves from 10.9 to 9.874 kb at nominal ages, a log shift of −0.09886. We applied only the ratio to the Dutch assay. Its measured mean paired log change was −0.09954. Geometric mean drops were 9.41% and 9.47%. These differ from a mean of individual percent changes. A relative qPCR measurement cannot be read as an absolute length.

| Comparison | Error reduction for the external forecast | Paired 95% range |
|---|---:|---:|
| Repeat first reading | +47.03% | +30.24 to +58.68 |
| Same forecast without the age shift | +33.53% | +18.00 to +47.04 |
| Extend the first-year rate | +33.44% | +18.12 to +46.47 |
| Granulocyte curve | +16.40% | +3.04 to +28.64 |
| Give everyone the same shifted average | +12.89% | −19.92 to +38.20 |
| Local regression on the first reading | −5.44% | −20.51 to +9.31 |
| Local quadratic regression on first reading and sex | −37.37% | −67.93 to −12.85 |

The age profile passed the timing comparisons. A constant shift leaves individual ranks unchanged. Both the forecast and simply repeating the first reading found 18 of the 28 lowest later readings. Matching first readings within sex beat all 9,999 shuffles, yet the paired range against a common forecast included a loss. This study provides no independent replication of the Iowa effect.

## Evidence limits and replay

The plans are local, checksum-pinned records, without external registration or blinding. We knew the public study findings. After the original test we ran [assignment and deletion checks](STRESS.md), then a [precision correction](PRECISION.md) and [baseline sensitivity](TUNING.md). Each has a separate aggregate report in [stress.json](stress.json), [precision.json](precision.json) and [tuning.json). The 10,000 paired bootstrap draws do not include retraining, selection uncertainty, assay clustering or correction for multiple comparisons. Overlapping training folds make these ranges approximate. The next decisive test requires a separate cohort with both initial oral and repeated blood readings, locked correction and strong joint controls. Nothing here tests telomerase activation, polymerase fidelity, cancer risk or an intervention.

From the repository or replay bundle root with NumPy and openpyxl installed, run the following. For a standalone bundle see its root README for dependencies. Remove the download flag for subsequent replays. Keep the source files local and follow each provider's conditions. Only aggregate summaries ship with this comparison.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
python -m studies.telomere.tracking.evaluate ./data --download --check
python -m studies.telomere.tracking.stress ./data --check
python -m studies.telomere.tracking.precision ./data --check
python -m studies.telomere.tracking.tuning ./data --check
python -m studies.telomere.tracking.demo --check
python -m unittest tests.test_telo_tracking
```
