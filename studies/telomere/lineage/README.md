# What did the cell family tree know?

[Interactive comparison](demo.html) · [Main plan](PLAN.md) · [Secondary plan](BOUNDARY.md) · [Main results](results.json) · [Sensitivity](boundary.json) · [Simulator](../../../biotwinbench/simulators/telomere_lineage.py)

**The lineage model failed the two-study test.** Among 810 blood colonies from nine people with chronic myeloid leukemia (CML), a cell family tree helped predict a hidden telomere estimate when the model lacked a known leukemia marker. Matching the marker removed most of the advantage. Across 1,803 stem cell colonies from six other people, even a simple average beat the tree. The available evidence does not justify treating estimated cellular ancestry as an aging clock.

These are masked measurement tests using published summaries, not prospective predictions. We had previously examined these measurements in other studies. The new inputs are the published trees. The [earlier count comparison](../colonylink/README.md) found that mixing cell groups changed conclusions about mutation counts. Here we ask whether conditioning on a shared history gives the simulator information that counts alone miss. No competition scores change.

## Main comparison

Remove a colony's telomere measurement. Estimate its log length from other colonies in the same group. Choose the model settings on the other study. In CML we group by person, sampling age, sequencing run and BCR::ABL1 status. For the stem cells we group by person, tissue source, platform and sampling label. Each group needs six eligible colonies. Weight targets equally within groups, groups equally within people, and people equally within studies.

| Reduction in squared log error from adding the tree, relative to each alternative | CML, 9 people | Stem cells, 6 people |
|---|---:|---:|
| Average log length in the group | +0.96% [+0.54, +1.46] | −0.87% [−2.13, +1.53] |
| Regression on depth and substitution count | +0.11% [−0.01, +0.34] | −0.15% [−1.24, +1.05] |
| Nonlinear similarity on the same predictors | −0.29% [−1.13, +0.29] | −0.04% [−1.06, +0.82] |
| Tree with every branch assigned unit length | −0.50% [−0.96, +0.02] | −0.10% [−2.51, +2.22] |
| Nearest relative by tree distance | +33.62% [+18.53, +41.48] | +53.81% [+47.88, +58.08] |

The brackets are 95% paired percentile ranges from 5,000 donor resamples conditional on the settings. There are only 15 people and no adjustment for multiple comparisons. No additional independent participants appear in the sensitivity checks. With true tip assignments the model beat 483 of 499 shuffles in CML and 282 of 499 in stem cells. In each shuffle we refit using the same settings, with measurements and sequencing features kept together. The result failed against both refitted controls. Selecting only close relatives did not resolve the failure. Clipping lengths to 1–15 kb changed the stem cell gain versus the mean to +0.62%, demonstrating sensitivity to the tails of the estimates.

**Later samples.** Two CML donors had the required earlier and later measurements in the same marker group. With all 118 later target lengths hidden together, the model lost 0.47% versus the earlier mean and 3.52% versus nonlinear similarity. The target's depth, substitution burden and position in a tree reconstructed using both visits remained visible. This is a limited later-sample imputation check. It cannot predict which cells will be sampled next.

## Why hiding a label matters

The [explorer](demo.html) uses a separate analysis decided after scoring. We keep the same 810 CML targets. Each person contributes equally and each of their colonies gets equal weight. This change from the primary weighting keeps the target weights fixed as groups merge. The cells eligible to inform a given prediction change with the labels.

| Within person and visit, also match on | Gain over regression | Gain over nonlinear similarity |
|---|---:|---:|
| Neither | +1.56% | −0.38% |
| Sequencing run | +1.46% | +0.08% |
| Marker status | +0.07% | −0.82% |
| Both | +0.07% | −0.25% |

Only three donors had both retained marker groups in the same visit and sequencing run. Among those donors the gain over regression shifted from +3.18% with run matching to +0.01% with both labels. Across all nine, the latter gain varied from −0.014% to +0.106% when we dropped one person. Including insert size mean and standard deviation and read length as technical predictors on both sides left a gain of 0.009%. Thus a tree can appear useful when it partly recovers a known group distinction. A larger difference in prediction errors does not assign the source of the difference to any mechanism.

## What the simulator assumes

A random increment on each branch contributes to all descendants. With independent increments whose variances are proportional to the published branch lengths, two tip states share covariance proportional to the length of their shared path. Divide each state by the square root of its total root distance so the tree kernel K has unit diagonal. Branch length reflects mutation-based reconstruction. It does not directly give elapsed time, cell divisions or a telomere change rate.

The within-group model has a free mean and covariance I + h K + n X Xᵀ. X contains standardized log depth and log adjusted substitutions, their squares and product, standardized again and divided by √5. Predictors from all tips are available for this standardization. All fits omit target lengths. Nuisance settings are 0, 0.01, 0.1 and 1. Tree multipliers are 0.05, 0.25, 1 and 4. The similarity control replaces K by Gaussian similarity on the two standardized log predictors with width 0.5, 1 or 2. For each family we minimize source donor-balanced loss separately. The other study then supplies the target groups and their visible readings. The fitted coefficients and means use those local measurements. Only the settings transfer.

Let P be the inverse covariance after projecting out the unknown mean. For a length vector y the residual from a separate fit hiding tip i is (P y)ᵢ / Pᵢᵢ. The simulator explicitly sets the weight on the hidden measurement to zero. The later check conditions on the earlier vector alone.

**Sensitivity of the design.** For a thought experiment, use covariance C = (1 − f) I + f K and no sequencing effects. With the covariance known and group mean unknown, the expected squared error of the optimal linear predictor at tip i is 1 / Pᵢᵢ. The error for the average of the other m − 1 tips is the average centered variance times (m / (m − 1))². At f = 0.5 the expected gain over the group mean is 0.69% on the CML trees and 2.46% on the stem cell trees. These are calculated expectations under the hypothetical model, not estimated fractions in real people. No gain is expected on a star tree without shared branches. A signal common to the entire group can be absorbed into the mean.

## Sources and replay

[Mitchell et al.](https://doi.org/10.1038/s41586-022-04786-y) provide [summary measurements and published trees](https://github.com/emily-mitchell/normal_haematopoiesis/tree/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb). We matched unique PDID labels in eight trees and kept HSC rows with usable readings. [Kamizela et al.](https://doi.org/10.1038/s41586-025-08817-2) report differences in telomere length by BCR::ABL1 status. We joined their [published sample statistics and tree summaries](https://github.com/nangalialab/CML/tree/099112553558356593f025a453319ab8f36775dc) by the supplied label mapping. All 834 CML measurements matched a tree before group exclusions. Telomere lengths are sequencing estimates. Related errors in the tree, depth, mutation count and length may affect these comparisons.

Install NumPy and base R with Rscript on PATH. Tested with Python 3.14, NumPy 2.5.4 and R 4.5.2. No extra R packages are required. In the replay archive run `python replay.py --lineage-only --download`. In the full checkout use

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/lineage"
python -m studies.telomere.lineage.evaluate "$data" --download --check
python -m studies.telomere.lineage.boundary "$data" --check
python -m studies.telomere.lineage.demo --check
python -m unittest tests.test_telo_lineage
```

The [manifest](sources.py) pins the public files. These include two compressed R archives totaling about 125 MB. Use the studies under their source terms and keep inputs local. The base R reader extracts only tree edges and leaf labels for matching. No genome sequences are required. Omit the download flag for subsequent offline runs. The demo can be opened directly without data or R.
