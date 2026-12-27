# Eight pairs changed the story

[Open the offline demo](demo.html) · [Primary plan](PLAN.md) · [Results](results.json) · [Transfer](transfer.json) · [Stress tests](stress.json) · [Reverse transfer](reverse.json)

**Two readings improved predictions in a laboratory panel. A different result emerged in tumors.** In 943 human cell lines we used telomeric DNA content and telomerase activity to predict a separate C-circle assay. The combination cut mean squared probability error by 27.6% against content alone and 29.8% against activity alone. In an independent tumor study all eight extra pairs ranked correctly over content alone were comparisons across different histologies. Within histologies the two rankings tied.

C-circles are small rings of telomeric DNA associated with alternative telomere lengthening. This is a retrospective test of concurrent measurements. In particular, some cell-line measurements summarize multiple time points. These results do not validate a mechanism of aging, show safe telomerase activation, measure DNA polymerase fidelity or predict cancer risk. The official leaderboard is unchanged.

## The panel comparison passed

[Wu et al.](https://doi.org/10.1038/s41467-025-67190-w) measured three assays in 976 lines. We predicted the reported C-circle result from the other two. We excluded six noncancer lines, 15 contamination flags and 12 references. Only 39 of the 943 remaining lines had a positive or low-positive result. For each of 12 cancer categories we trained on all others. There are 12 held-out categories in **one** study. Shared donors, ancestry and lab effects may connect lines across folds. The broad relationships were already published. Our contribution is a reproducible set of transfer tests and controls.

Lower Brier and log loss mean better probabilities. AUC is the fraction of positive–negative pairs ranked correctly, counting ties as half. Pooled AUC compares some predictions made by different fits.

| Input available at prediction | Brier ↓ | Log loss ↓ | AUC ↑ |
|---|---:|---:|---:|
| Other categories’ positive rate | 0.04002 | 0.1774 | 0.315 |
| DNA content | 0.03388 | 0.1309 | 0.847 |
| Activity | 0.03496 | 0.1494 | 0.745 |
| Both | **0.02453** | **0.1022** | **0.894** |

The [primary comparison](PLAN.md) passed its local rules. Percentages below are 100 × (1 − combined Brier / comparator Brier). Ranges are paired 2.5th to 97.5th percentiles.

| Comparator | Gain | Resample lines | Resample entire categories | Resample lines and refit |
|---|---:|---:|---:|---:|
| DNA content | +27.6% | +13.9 to +40.5 | −3.1 to +49.5 | +6.7 to +45.9 |
| Activity | +29.8% | +16.2 to +42.4 | +7.0 to +50.1 | +11.3 to +45.9 |

The first two ranges use 4,000 draws at fixed predictions. The last uses 1,000 draws within categories, repeating all outer fits. We always keep each category together for testing. With 12 categories, the category range is a sensitivity check. It includes a possible loss against DNA content. The combined model beat both controls in only five categories. Mesenchymal lines account for about 60% of each net gain. In neuroendocrine neoplasms the combination lost to both. The training-frequency control can rank poorly because withholding a positive-rich group reduces the training rate.

* **Flexible refits.** Training-only inner category validation chose the strength of shrinkage and linear or quadratic terms separately for each input set. Both together still saved 28.3% over content and 21.7% over activity. Excluding low positives or keeping all 976 lines preserved both signs.
* **Omissions.** All 12 single-category deletions retained both gains. In a later check so did 66 of 66 double deletions, but one gain fell to 3.5%. Holding out each of 28 tissues instead gave 27.0% and 28.3%.
* **Specificity.** Shuffling one assay within cancer category and approximate fifths of the other, then refitting, matched or beat the observed Brier in 0 of 999 shuffles both ways. The corrected tails were 0.001. Bins can leave residual confounding.

### A one-bit control nearly matches the combined model

The [post-scoring checks](STRESS.md) qualify the result. With the study's 2% activity cutoff, just 30 lines below the cutoff contained 20 of the 39 positives. Predicting the training frequency on each side scored 0.02848. The continuous combination's 13.8% gain over that rule had a paired range of −1.7% to +28.0%. DNA content and the yes/no activity flag scored 0.02452, essentially the same as two continuous measurements. Keeping the flag and adding quantitative activity to the two-input fit saved another 2.8% in this sample.

When shuffles also preserved the activity flag, the tail for quantitative activity went to 0.052 and the content tail stayed at 0.001. Among lines above the cutoff, adding activity to DNA content saved only 4.3%. There is little evidence here that precise activity matters once its category is known.

## A separate tumor study fell short

The [transfer plan](TRANSFER.md) was written after seeing the panel result. [Table 1 of the liposarcoma paper](https://doi.org/10.1158/1541-7786.MCR-13-0013) reports activity as present, absent or uninformative. The six uninformative tumors were excluded. We fitted new source models to the available inputs using within-batch DNA ranks and an activity flag. Coefficients were fixed before application to tumors. The test batch supplies ranks without labels. This is a different comparison from the panel's two continuous inputs. The authors chose the C-circle cutoff using ALT and telomerase groupings. It is a study-defined threshold, even though the initial transfer plan called it a detection floor. This dependence weakens evidence for an activity link.

| Comparison in 26 tumors | DNA alone | Activity alone | Both |
|---|---:|---:|---:|
| Probability error | 0.3571 | 0.1833 | 0.1110 |
| AUC | 0.915 | 0.733 | 0.964 |
| Correct pairs, pooled | 151/165 | 121/165 | 159/165 |
| Correct pairs, same histology | 51/55 | 40.5/55 | 51/55 |

* The Brier reductions were 68.9% [52.9, 81.2] and 39.5% [−17.3, 73.5]. The second interval includes no gain. The 4,000 fixed-prediction draws resample tumors. Unique tumor codes do not ensure distinct donors. The model predicted 30.1% positive against 42.3% observed. Even the 165 pairs share just 26 tumors.
* **Case mix.** Among 16 dedifferentiated tumors 3 were positive, compared with 8 of 10 pleomorphic tumors. The gain over DNA in pooled AUC came entirely from cross-type pairs. Within either type the rankings tied at 1.00 and 0.75 respectively. Probability error against activity alone also reversed in the pleomorphic group, rising from 0.1353 to 0.2310. These are post hoc checks.
* **Reweighting the same 26 tumors.** The demo interpolates between the two observed mean squared errors for each model. If p is the pleomorphic fraction, the activity-only error minus combined error is 0.17743 × (1 − p) − 0.09579 × p. It changes sign at 64.9%. This post-scoring calculation holds predictions fixed and describes only this sample. It cannot estimate a clinical threshold.
* **Missing calls.** Five of the six excluded tumors were C-circle positive. All 64 possible binary assignments to missing activity retained positive pooled gains, though they give no new observed labels or evidence for individual cases.
* **Conditional ranking.** Among activity-negative samples the higher content ranked the positive above the negative in 43/48 same-category cell-line pairs and 25/29 same-histology tumor pairs. One-sided tails were 0.0044 for shuffled lines and 0.0231 in 1,080 exact tumor assignments. These small, overlapping, exploratory comparisons were selected after seeing the result. They do not imply increasing signal intensity among already positive samples. The corresponding rank correlations were −0.38 and +0.15.
* **Reverse direction.** Training on tumors and testing on 943 lines improved average precision to 0.590 against 0.379 for DNA alone and 0.362 for activity alone. Yet predicted positivity was 16.8% against 4.1% observed. Probability error was 0.05485 vs 0.03017 for activity alone. The [reverse test](REVERSE.md) failed its combined rule. The full two-study bootstrap recalculates batch ranks and training coefficients in each direction. Within-category AUC gain over DNA on the lines was +0.009 [−0.002, +0.026]. In the tumors the matched difference was zero. The [model parameters](reverse.json) are intercept followed by slopes on percentile rank and/or the activity flag in that order. They are for replay within this research setting only.

## Check a proxy and later outcomes

* **TERT RNA.** Replacing enzyme activity with RNA in [Flynn et al.](https://doi.org/10.1038/s41467-025-57595-y) gave 75 eligible patient prefixes. Adding RNA to content raised probability error 1.1% and lowered AUC from 0.926 to 0.860. Counting all 86 tumors, resampling patients together, gave a 2.5% gain with a range crossing zero. RNA is a proxy, and this cohort differs from the activity study. These two studies cannot by themselves tell us which measurement is superior.
* **Frozen DNA-only rule.** On 77 eligible patients the earlier childhood tumor equation ranked well (AUC 0.915), but predicted 30.9% positive against 11.7% observed. Its Brier of 0.103218 was effectively equal to predicting the destination frequency in hindsight (0.103221).
* **[Microscopy](../apbtransfer/README.md).** A separate two-measurement prediction ranked 62 tumors well and underestimated positive results by 54 percentage points.
* **[Later telomere change](../gaptrf/README.md).** The first interval raised forecast error for the third by 18.6% vs a training mean on 34 lines.
* **[Six-month weight](../weightlink/README.md).** Adding an initial telomere assay worsened weight prediction by 3.7% in 95 usable rows. Predicting the later assay from initial weight also failed to improve the baseline.

## Independent study tool

[Freeze a new comparison](CHALLENGE.md) before opening outcome labels. The local scorer uses the same rank model as the 26-tumor exercise, verifies the batch commitment, and checks probability error against both controls and ranking within subtype. Its sample test reproduces the original failure.

## Reproduce

With the unpacked kit, run from its root using Python 3.14. Open the demo directly without a server. The first replay verifies archived checksums and regenerates the demo in memory. The second downloads the pinned workbooks to a private cache, repeats all fits and checks every result. It requires curl for the weight workbook. Omit `--all` for only the four assay comparisons. After the first download omit `--download` for an offline rebuild.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/heldpanel/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_heldpanel tests.test_telo_apbtransfer tests.test_telo_gaptrf tests.test_telo_weightlink
python -m studies.telomere.heldpanel.replay
python -m studies.telomere.heldpanel.replay ~/.cache/telobench-panel --download --all
```

Data provenance and changes are documented in the three companion reports and [source reader](sources.py). For Wu, use Table S2 in source order, joined to Table S1 by RRID. Figure 1B–C supplies reference names. Figure 4E supplies RNA. We recompute logarithms from original measurements. For Flynn, use Supplementary Data 2 and Figures 4c/5b. The primary RNA test takes the first complete tumor by sorted ID for each prefix. The two Nature Communications studies are available under their respective article licenses. The kit contains original code, calculations and rank summaries. It does not include the downloaded workbooks.

The liposarcoma replay starts from a manually derived numeric summary of public Table 1, cross-checked by a separate agent. To audit [lipo.json](lipo.json), sort by increasing relative telomere length after excluding uninformative activity. Each digit is twice the activity call plus the binary C-circle call. For [limits.json](limits.json), use all 32 and encode missing activity as two before doubling. The last two lengths tie. The histology indicator marks dedifferentiated among the 26. The intensity ranks refer to the 11 C-circle-positive, activity-negative tumors ordered by length. No participant identifiers or original measurements are included.

These plans have local checksums and no independent timestamp. Many TeloBench questions have been tried. The study-specific intervals omit selection across questions, and the second-stage analyses are exploratory. The next decisive test needs separately measured activity, content and C-circles in independent tumors, a threshold specified independently of the predictors, and enough positives and negatives to compare within each histology. Freeze the two-measurement and simpler cutoff rules before obtaining new labels.
