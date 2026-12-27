# What happens when the laboratory scale changes?

[Interactive comparison](calibration.html) · [Analysis plan](ASSAY.md) · [Aggregate results](assay.json) · [Original experiment](README.md)

**The adjusted blood measurement held steady under rescaling. Its predictive advantage remains uncertain.** In 40 German participants with relapsing-remitting multiple sclerosis, the average progression error fell from 0.1505 with clinical history to 0.1391 with the healthy reference. First relapse error rose from 0.2456 to 0.2521. The new model failed the criteria in the plan. These comparisons reuse the same patients as the original analysis. They add a separate calibration group of 60 healthy participants from the same study.

## Predicting events through ten years

Each row uses predictions made with one participant held out at a time. The Brier score is mean squared error for an event probability. Lower is better. We give each year from 3 through 10 equal weight and adjust for follow-up ending early. The last column gives clinical error minus model error for progression with a paired 95% bootstrap range. Positive values favor the model.

| Predictor added to clinical history | Progression | First relapse | Progression gain and range |
|---|---:|---:|---:|
| None | 0.1505 | 0.2456 | Reference |
| Fixed US coefficient | 0.1387 | 0.2705 | +0.0118 [−0.0044, +0.0361] |
| German cutoff at 1 | 0.1311 | 0.2526 | +0.0194 [−0.0029, +0.0578] |
| Ratio, square and age interaction | 0.1392 | 0.2523 | +0.0113 [−0.0149, +0.0476] |
| Fraction of runs below 1 | 0.1312 | 0.2528 | +0.0193 [−0.0014, +0.0531] |
| Rank against healthy readings | 0.1407 | 0.2516 | +0.0098 [−0.0097, +0.0452] |
| Rank adjusted for age and sex | 0.1391 | 0.2521 | +0.0114 [−0.0081, +0.0474] |

The adjusted rank beat 886 of 999 versions that randomly reassigned age and sex together in the healthy group, below the 95% criterion. Its gain over unadjusted rank was 0.0016 [−0.0078, +0.0113]. Compared with the cutoff it lost 0.0080 [gain range −0.0305, +0.0075]. The cutoff also scored better on progression using each of the three assay runs separately. The 2,000 resamples refitted both groups and kept each person's copies together. These ranges are exploratory. We inspected earlier outcomes before writing this sensitivity plan.

## What the experiment tests

[Hecker et al.](https://doi.org/10.1007/s12035-021-02315-y) reported the blood telomere to single-copy gene ratio (T/S) against pooled reference DNA. We average three baseline readings. Eight of 40 people had readings both below and at or above 1. Among nine people with a repeat triplicate, one changed classification using the second mean. These are repeated measurements of baseline material.

A uniform scale factor from 0.90 to 1.10 changes the values of every patient and healthy control together. Leaving the cutoff unchanged tests a mismatch between laboratories. Relative ranks are invariant by construction. A standardized flexible regression is invariant here too. Eleven classifications change at 0.90 and eight at 1.10. There is no evidence that either shift actually occurred. The sweep cannot model differences in assay noise or cell composition. It gives no estimate of what would happen if telomeres were lengthened.

For the adjusted rank we fit log T/S to age and sex in the healthy group and compare each patient's residual with those of the controls. A higher score means more controls had longer relative telomeres. Every clinical coefficient and the new rank slope are refitted on the remaining patients. The fixed comparison repurposes a log odds coefficient from [Krysko et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7135931/) as a log hazard coefficient. That is a modeling assumption. This analysis adds a cumulative risk curve using training events and the Breslow estimator to the earlier event ordering check. Assumptions include proportional hazards and independent censoring. All clinical terms are listed in the [original report](README.md).

## Missing visits could reverse the conclusion

At each year, a patient observed until the horizon or an earlier event contributes the inverse probability of remaining uncensored just before that time. We fit the censoring curve on the other patients and normalize weights per year. Without weighting, progression error was 0.1601 for clinical history and 0.1468 for adjusted rank. The corresponding errors for predicting whether ten-year status was known were 0.2665 and 0.2549. That selection check cannot establish independent censoring.

Thirteen progression outcomes were unknown at ten years. Assigning every missing outcome in the least or most favorable direction for the adjusted model at fixed predictions gives a year-ten gain between −0.0159 and +0.0354. This range concerns the final year alone. An independent longitudinal replication with comparable assays and recorded follow-up is still needed. No benchmark points change.

## Replay

Use the [original download and environment](README.md). With those two files in the same directory, run

```sh
python -m studies.telomere.course.assay "$DATA" --check
python -m studies.telomere.course.calibration --check
python -m unittest tests.test_telo_assay
```
