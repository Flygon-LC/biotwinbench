# The missing blood reading

[Open the interactive comparison](demo.html) · [Read the simulator](../../../biotwinbench/simulators/telomere_hematology.py) · [Calibration results](bridge.json) · [Row-based audit](audit.json)

**The paired readings helped. The simulator did about as well as ordinary regression given the same information.** In this retrospective study, we hid each of four telomere measurements in turn. The other three came from that same blood sample. This tests reconstruction of a missing measurement. Nothing here shows that we can predict a person’s future decline, reverse telomere loss, change cancer risk or make a treatment safe.

## What changed

The [previous sequencing check](../replicate/README.md) found that a prediction could reverse on changing measurement methods. Here we use one assay, flow-FISH, and study a change in sample preparation. We allowed 24 separate complete samples in the receiving group for calibration. No measurements from a scored person entered this calibration in their test direction. All samples come from [Aubert et al., Table S1](https://doi.org/10.1371/journal.pgen.1002696). The authors had already reported age trends, cell correlations and differences in the granulocyte measurements.

| Receiving group | Frozen to fresh | Fresh to frozen |
|---|---:|---:|
| Training / calibration / evaluation | 406 / 24 / 290 | 314 / 24 / 382 |
| Original uncalibrated model | 0.809 | 0.773 |
| Calibrated, paired input removed | 0.633 | 0.659 |
| **Calibrated, all three inputs** | **0.569** | **0.563** |
| Pooled regression, paired input removed | 0.656 | 0.661 |
| Pooled regression, all three inputs | 0.568 | 0.560 |

Units are root mean squared error in kilobases, lower is better. Each participant has equal weight, split equally across the four hidden results. Each row uses the same people within direction. There are 720 complete records from 836, with 314 of 391 fresh and 406 of 445 frozen. Complete-case selection, age mix, recruitment and shared measurement errors can affect these results. The two directions reuse the same collection. This is neither an independently collected replication nor a causal estimate of the effect of freezing.

| Reduction in mean squared error from using the full calibrated rule | Test on fresh | Test on frozen |
|---|---:|---:|
| Versus uncalibrated | 50.47% [39.16, 56.26] | 46.99% [37.73, 52.33] |
| Versus calibrated without partner | 19.12% [7.54, 30.15] | 26.93% [17.89, 34.47] |
| Versus pooled regression without partner | 24.59% [8.43, 39.45] | 27.43% [16.91, 36.28] |
| Versus pooled regression with partner | −0.61% [−12.36, 11.56] | −1.03% [−7.72, 6.67] |

Percentages use the unrounded mean squared errors. Brackets show paired 95% percentile intervals from 2,000 bootstrap refits of training, calibration and evaluation samples, drawn separately. The first three gains held in 100 out of 100 additional choices of the calibration set in both directions. These are overlapping sensitivity checks. With all inputs, pooled regression had slightly lower point errors and the intervals do not establish a winner or equivalence.

## What the comparison isolates

We use two T-cell groups enriched for naïve and memory cells (N and M), granulocytes (G) and B cells (B). These assay gates can include mixtures. The model estimates cumulative age trends up to age one, from one to eighteen and beyond eighteen, with a sex offset. It uses the other measurements’ deviations from those paths to estimate a hidden deviation. A 5% shrinkage toward a diagonal covariance limits the effect of strongly correlated inputs. Age gradients across people cannot establish rates within people.

The paired links are N with M and G with B. Removing a link means that for a hidden N the model can still use age, sex, G and B, and likewise for the other three masks. Each reduced rule adjusts its other weights. Bulk lymphocytes are excluded because they overlap the target groups. We selected these pairs after examining the data. We compared all nine ways of withholding one distinct companion per target, each input withheld exactly once. This pair choice ranked first for loss from removal in both directions after calibration. Its margin over the best competing choice was 5.23 percentage points [−4.59, 9.79] on fresh and 9.13 [3.89, 11.40] on frozen. **Specificity was unresolved on fresh samples.**

Calibration adjusts per-channel average deviations with shrinkage toward a common shift. It also adjusts the spread for granulocytes, shrinking the receiving variance toward the source variance. The pooled regression learns one offset per preparation and common age, sex and cell coefficients. It sees the same 24 calibration samples. Granulocytes accounted for 62% and 71% of the reduction in squared error over the old model on fresh and frozen samples. The spread adjustment alone had no clear advantage over correcting averages. See the [formula and masks](BRIDGE.md) and [separate direct least-squares calculation](audit.py).

## How the hypothesis evolved

These are local plans written in sequence, each stored with its digest. The source findings were known. We used the results of each analysis to choose later questions. Some data also appeared in earlier BioTwinBench work. The later comparisons are exploratory, with no adjustment for multiple tests. The resampling intervals omit this selection uncertainty.

1. [Adult age test](PLAN.md) · [results](results.json). We used the six published slopes from [Lifelines Deep, Figure 1b](https://doi.org/10.1038/s42003-022-03521-7). We transcribed the two line endpoints from page 3 of the article PDF in points, using 35.945 points per kb over 63.4 years. See [the constants](sources.py). The four principal cell trends were ordered similarly, yet the age estimates failed to beat a refitted bulk lymphocyte baseline consistently in 179 fresh and 251 frozen adults.
2. [Developmental model](STAGES.md) · [results](stages.json). The N minus M gap widened through childhood and narrowed in adults in both sheets. The distributional age score improved over bulk by 5.37% on frozen samples and just 0.42% on fresh ones. RMSE remained about 15 years. Calibration and numbers of newborns differed. The extra-input test failed.
3. [T-cell masks](LINK.md) · [results](link.json). Adding the other T-cell reading to age, sex, G and B reduced squared error by 26.41% [13.96, 36.47] on fresh and 28.28% [18.54, 36.61] on frozen. Removing infants retained the gain. Both directions beat all 999 residual shuffles. Linear regression could also use the signal. A separate test of the N minus M gap using [Machado et al.](https://doi.org/10.1038/s41586-022-05072-7) had only six eligible donors. The stage model beat a constant gap on those donors but lost to it when we required three colonies per group, leaving four donors. No robust sequencing replication.
4. [Within-preparation checks](CALIBRATION.md) · [results](calibration.json). With five-fold refitting, the T-cell gain persisted at 17.21% and 20.09%. The G and B link was also strong. Two hypothetical correlation matrices illustrate how much the answer can vary with coarse correlation values like those in Dutch Supplementary Figure 2d. These examples are not Dutch measurements. No restricted Dutch records were used.
5. [Balanced omissions](PAIRING.md) · [results](pairing.json). The two pairs stood out within each preparation. Before calibration, transferring the rule across preparations gave **−4.84%** on fresh and **+5.45%** on frozen versus withholding the partners. Neither comparison was conclusive. That failure prompted the 24-sample correction.
6. [Calibrated transfer](BRIDGE.md) · [results](bridge.json). The test above used a seeded split chosen after reviewing earlier results. A new site, a locked prediction before scoring and independently measured later outcomes would be needed for stronger conclusions.

## Replay

The demo runs offline. From the repository root or the extracted replay folder, use a fresh Python 3.14 environment.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 xlrd==2.0.2 scikit-learn==1.10.0
python -m unittest tests.test_telo_hematology
python studies/telomere/hematology/replay.py ~/.cache/telobench-hematology --download
```

Keep the private cache outside the project. Remove `--download` to replay without network access after fetching the two checksum-pinned public tables. The [source loader](sources.py) records the data URLs, hashes and figure-derived constants. The ZIP carries no individual records. The license covers code and the original studies’ data terms apply separately. From the extracted directory use `sha256sum -c SHA256SUMS` for the inventory. The independent row calculation shares source parsing and the split seed. It checks 34 root mean squared errors. This study awards no points on the official leaderboard.
