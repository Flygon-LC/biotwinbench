# TeloBench · Does the signal follow the sample?

[Interactive comparison](demo.html) · [Original failed test](PLAN.md) · [Subtype comparison](STATE.md) · [Pair differences](TRANSFER.md) · [Model code](../../../biotwinbench/simulators/telomere_paired.py)

**A published difference between two chronic lymphocytic leukemia (CLL) subtypes helped predict telomere measurements in a UK study. The same rule hurt prediction in saliva from the same people. A simple regression that learned the subtype difference locally did even better on the main linear comparisons.**

This is a retrospective benchmark of a known association. We borrowed one number from a separate publication. One UK cohort supplies the primary test outcomes. The analyses do not measure telomerase activity, polymerase fidelity, cell division, future cancer risk or aging rates. The comparison cannot establish causality or guide care. No leaderboard scores changed.

## A comparison that failed

We first asked whether a person's comparison sample would help estimate the telomeric content of their tumor. We fit a nonnegative slope and an intercept in one study and transported both to the other.

| Training → test | Test pairs | Slope learned | Reduction in MSE vs. training mean |
|---|---:|---:|---:|
| PCAWG → UK | 485 | 0.843 | −43.48% [−54.86, −33.16] |
| UK → PCAWG | 90 | 0.063 | +2.54% [0.47, 4.39] |

Centering errors did not rescue the first direction. Even within the UK, adding the saliva reading to a locally refitted linear control improved error by only 0.12% [−0.94, 1.12]. The quadratic comparison was −0.34% [−1.81, 1.07]. These controls already included subtype. Differences in sampling and processing could matter. Saliva was collected as a comparison sample and may contain blood cells. It provides no pretreatment baseline for the other sample. See [all original comparisons](results.json).

## What did transfer

The next question came after that failure. We already knew the literature and the aggregate performance of the control with subtype. We recorded [the comparison](STATE.md) before testing the gain from adding subtype. The published cell classification is IGHV mutation status. It describes a feature of the B cells. We used no individual sequence features.

In [Ramos-Campoy et al., Figure 1D](https://pmc.ncbi.nlm.nih.gov/articles/PMC12995530/), 149 people had CLL. Median qPCR telomere lengths were 3.31 and 2.66 kb for mutated and unmutated IGHV groups. We fixed a log difference of ln(3.31 / 2.66) = 0.219. We subtracted that offset for the mutated group in training, fit the rest of the regression, and restored the offset when predicting. This assumes a ratio of published medians approximates a conditional log difference on another measurement scale. We tested the assumption by fitting that difference freely as well.

The test cohort comes from [Robbe et al.](https://doi.org/10.1038/s41588-022-01211-y), Extended Data Figure 8a and Supplementary Tables 2, 3 and 26. TelomereHunter estimates content and Telomerecat estimates length. Both come from the same sequencing data. The latter has one absent tumor value and one absent saliva value, leaving 484 complete pairs. The two outcomes are correlated checks on one cohort. We did not attempt identity linkage to verify that the source publications have no participants in common.

### Error reduction on held-out UK patients

All entries are percentage reductions in mean squared error on natural log readings. Positive is better. The middle columns compare each approach with a model refitted without IGHV status. The right column compares the fixed difference directly with the locally estimated effect. Percentages have different denominators.

| Target and UK regression | Published difference | Locally learned effect | Published vs. local |
|---|---:|---:|---:|
| Length, linear | 12.68 [8.74, 16.61] | 17.07 | −5.29 [−9.03, −1.69] |
| Content, linear | 13.52 [9.63, 17.23] | 15.70 | −2.59 [−5.17, −0.06] |
| Length, quadratic | 16.64 [12.62, 20.77] | 15.38 | +1.49 [−3.31, 5.89] |
| Content, quadratic | 12.78 [8.45, 17.03] | 12.55 | +0.26 [−2.26, 2.59] |

The input passed the exploratory incremental test. The model failed the separate superiority test. The controls include both samples' sequencing coverage, GC and AT dropout, counts of substitutions, indels, copy-number alterations and structural variants, plus the corresponding saliva telomere measurement. For the 25 missing structural variant counts we used zero with a missingness indicator. Each ridge model selected its own penalty on nine inner validation folds for each of ten outer folds. Scaling and fitting used training folds alone. The quadratic version adds squares and all two-way products. The [full results](state.json) give raw log errors and all subgroup comparisons.

* Applying the same fixed difference to saliva worsened error by 11.66–30.91%. This argues against transferring it across samples. A fixed effect can harm an outcome even when there is a weaker association.
* The fixed difference helped for both tumor readings in all four models when we removed saliva, and by 12.47–16.30% in the subset with Sanger status recorded (264 cases, 263 complete length pairs). This matters because the published IGHV classification used a mutation signature for some of the remaining cases.
* Actual assignments beat all 999 shuffles of the fixed effect within held-out folds. This checks sensitivity to pairing. The fits remain fixed, so this is not a formal permutation test of the entire procedure.
* Ten additional partitions after scoring gave gains of 10.84–12.90% for length and 13.13–13.97% for content in linear ridge. An [additional tree model](trees.json) reduced error by 12.22% and 12.27% with the published difference. Freely fitting status gave 16.45% and 14.84%. This optional check uses 160 extremely randomized trees, minimum leaf size eight and all features available at each split.

### What if we fit nothing in the UK?

This is a post-score check. Predict zero log difference for two people of the same subtype and the fixed log difference for two different subtypes, with its sign set by their order. Against predicting zero for everyone, error fell by **15.28% [11.93, 18.61] for length and 16.70% [13.25, 20.04] for content**. The same rule increased error in saliva by 18.08% and 21.35%. A second published ratio, 0.94 / 0.81 from [Olbertova et al., Supplementary Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8812042/), gave smaller tumor gains of 11.46% and 12.64%. This is a second source for a predictor applied to the same UK outcomes. A status-only model that learned group means in the other UK folds beat both on within-fold pairs. See [all pair comparisons](transfer.json).

Intervals are paired 95% percentile ranges from 10,000 resamples of people with predictions held fixed. For the pair score, the mean squared difference equals twice the residual sample variance. We recompute this within each resample. The intervals omit training, study selection, external median and assay uncertainty. There is no multiplicity correction. Folds and resampled pairs are not independent studies. Age, treatment history, disease severity, sample composition and other unmeasured factors may explain the associations. The external series was enriched for complex karyotypes. This is a test of prediction in CLL and cannot be generalized to healthy people.

## Replay

The original comparison uses the 90 Lymph-CLL samples in [Sieverling et al., Supplementary Table 1](https://doi.org/10.1038/s41467-019-13824-9). The [loader](sources.py) checks all five public source files and verifies the numbers in both published ratios. Keep downloads local and observe source terms. The bundle contains code and aggregate results only. Use Python 3.11 or newer, NumPy and openpyxl from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python3 -m studies.telomere.paired.evaluate "$data" --download --check
python3 -m studies.telomere.paired.state "$data" --check
python3 -m studies.telomere.paired.transfer "$data" --download --check
python3 -m studies.telomere.paired.demo --check
python3 -m unittest tests.test_telo_paired
```

For the optional tree sensitivity analysis, use scikit-learn 1.10.0 and run `python3 -m studies.telomere.paired.trees "$data" --check`. Omit both download flags on subsequent runs.
