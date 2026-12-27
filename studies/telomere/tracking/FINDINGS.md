# The wrong sample test

[Open the offline comparison](identity.html) · [Follow-up studies](README.md) · [Independent calculation](audit.py)

**A model can predict a blood telomere reading surprisingly well even with someone else's cheek sample.** On raw measurements, replacing the correct cheek reading with a different family's reading from the same assay batch preserved 73% of the apparent gain over age and gender. Matching the right person still mattered. The matched prediction had 55% less error than the substitute. With the study's plate-adjusted measurements the advantage of a substitute disappeared.

This is a retrospective stress test of a predictor. [Hastings et al.](https://doi.org/10.3389/fgene.2021.728603) already reported cross-tissue correlations and differences among assay calculations. The contribution here is a way to measure how much predictive performance survives removing the match, with entire assay groups and all their families held out. We cannot attribute all shared signal to laboratory effects. Different groups may also contain people with systematically different characteristics.

## What we tested

We used the public Sample Level Data file from [Waylon Hastings, Figshare version 2](https://doi.org/10.6084/m9.figshare.13872683.v2) for the Female Growth and Development Study. We matched only the two individual tissue rows within person at wave 7. Of 74 people with both readings, 70 had a shared assay number. These 70 represent 58 families in 17 groups, with no family spanning groups. The sample is overwhelmingly female. For each group we withheld all outcomes in that group and trained on all others. Ridge penalties were tuned by holding out whole groups within training. No row-level output is included here.

The primary measurement was the log of the relative T/S reading using the raw Rotor-Gene standard curve (RGc). The later sensitivity analysis used the corresponding plate-adjusted column. The adjusted column is supplied by the original investigators. We cannot guarantee that its upstream calculation is independent of data in our held-out groups. Both the target and the predictor change between raw and adjusted analyses.

### Every substitute comes from another family

The matched and wrong-person tests use the **same fitted linear ridge regression**, with age and reported gender fixed. Each eligible participant gets one vote. For the wrong-person test, we average squared errors over every eligible substitute from a different family in that participant's batch. We do not average the substitute readings before scoring. A reading can be used more than once. Two singleton batches have no eligible substitute, leaving 68 people in 15 batches. The comparator for the first two columns is a separately tuned regression with only age and gender.

| Target and scale | Own sample | Different family | Own vs different family |
|---|---:|---:|---:|
| Blood, raw | +81.5% | +59.3% | +54.6% [30.9, 71.2] |
| Cheek, raw | +81.8% | +62.3% | +51.8% [32.9, 68.7] |
| Blood, adjusted | +31.3% | −33.3% | +48.5% [27.7, 62.4] |
| Cheek, adjusted | +30.8% | −27.2% | +45.6% [27.2, 64.7] |

Percentages are reductions in mean squared log error. For raw blood, the age and gender baseline scored 0.92664, the correct match 0.17131 and the wrong match 0.37694. The retained share is 59.32 / 81.51 = 72.8% [28.3, 91.3]. That range is wide. Raw blood predictions using substitutes improved by 59.3% [19.9, 78.9]. With adjusted readings the change was −33.3% [−71.2, 2.9]. The negative point estimate is uncertain. These are relative error comparisons on different scales.

Using the correct source lowered error relative to a substitute in both directions for every raw calculation. The paired ranges excluded zero for RGc, RGb, LRp, LRa and LRc. They included zero for LRr and LRs. These are seven calculations using the same samples. They do not count as seven replications. [All methods and ranges](swap.json).

## Did the simulator help?

Our [first test](BATCH.md) used all 70 people. The joint linear fit with the correct cheek sample lowered error for blood by 81.4% compared with age and gender. But it increased error by 39.4% when scoring differences between people from different families in the same batch. We scored 127 within-batch pairs, which share people. Fitting one coefficient across batches can put too much weight on a measurement for distinguishing individuals. The prespecified combination of gains over linear and quadratic controls failed. [All first comparisons](batch.json).

We then [separated the batch average and individual deviation](SPLIT.md). This version requires a group of source readings at prediction time. It estimates a shared shift using the group's average source residual. The individual deviation gets the unchanged correlation from the [five-organ GTEx model](../tissues/README.md), scaled by the ratio of training residual spreads. The first test included an uncertainty correction. This decomposition uses the correlation directly. The key in split.json for this second rule is 'corrected'.

| Raw prediction | Adding individual signal to batch estimate | Same comparison on within-batch differences | On differences vs learning the weight locally |
|---|---:|---:|---:|
| Blood | +12.0% [6.2, 16.9] | +20.7% [8.1, 36.0] | −3.4% [−42.1, 16.4] |
| Cheek | +8.9% [5.1, 14.2] | +10.5% [5.2, 18.2] | −16.8% [−71.5, 14.6] |

The shared shift cancels in the difference score. Restricting to one person per family and refitting gave +27.4% for blood and +12.3% for cheek on differences against the batch estimate. A locally trained weight remained competitive. The independently tuned joint regressions with batch averages gave mixed results. In particular, adding the individual's source reading to a quadratic model with group averages increased level error by about 3.7% in both directions. [All refits](split.json).

## What this rules out

High performance on a raw assay alone is inadequate evidence that a model learned biology specific to an individual. There is useful information in correct matching on these samples, and also substantial signal shared within batches. The split does not establish what causes either. Blood and cheek were measured at the same visit. There were only four age-complete cases with both early signals and a later blood measurement. We did not attempt to replicate the [Iowa follow-up](README.md) on four people. These results do not demonstrate aging rate, DNA copying fidelity, safe telomerase activation or cancer risk.

The three local plans were written in sequence. We knew the published correlations. The decomposition followed the original test. The [strict substitution comparison](SWAP.md) followed an unrestricted shuffle, which could retain self and relative matches. We used 10,000 paired bootstrap resamples of assay groups holding predictions fixed. The intervals omit training uncertainty and analysis selection, with no multiple-testing correction. The small number of groups, family clustering and limited population coverage warrant caution. A convincing follow-up would repeat the match and substitution tests on an independent collection with samples assigned to different batches and separately measured later outcomes.

## Replay

From the repository or the extracted replay bundle, use Python with NumPy, pandas and pyreadstat. The first command that reads data downloads three pinned public files if absent. Keep them in a private directory outside version control and respect source terms. For offline use remove the download option. The third-party data files are excluded from the archive.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
python -m pip install numpy pandas pyreadstat==1.3.9
python -m studies.telomere.tracking.batch ./data --download --check
python -m studies.telomere.tracking.split ./data --check
python -m studies.telomere.tracking.swap ./data --check
python -m studies.telomere.tracking.audit ./data
python -m studies.telomere.tracking.identity --check
```

The audit uses a different row join and a separate normal-equation solver to recompute all 12 mean squared errors in the four headline rows. It reads the same source with the same SPSS parser. It does not rerun the group bootstrap. The main replay checks those intervals. The leaderboard is frozen.
