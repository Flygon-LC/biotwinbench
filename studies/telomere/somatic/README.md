# Can a telomere association improve a forecast of the next blood sample?

[Open the interactive results](demo.html) · [Primary plan](PLAN.md) · [Two earlier visits](LATER.md) · [Counting checks](COUNTS.md)

**We did not find a reliable gain.** A model trained in Sardinia predicted US blood measurements slightly better with a UK telomere association. The reverse test also had a small gain. Both intervals include substantial losses. Counting one variant per person at entry by restricting both samples to people with just one above threshold nearly erased both gains.

This unranked test extends TeloBench with an interval forecast. It measures the fraction of blood sequencing reads that carry a variant (VAF). It does not measure polymerase error, a person's telomere length, telomerase activity, new mutations or cancer risk. No intervention is tested. The plans are local records of choices, with hashes in the reports. They are not independent registrations. We read the papers and inspected the study tables before scoring. The two directions reuse the same studies in different roles.

## What made the forecast?

The [UK Biobank analysis](https://doi.org/10.1038/s41588-025-02296-x) estimates how a genetic tendency toward longer white blood cell telomeres relates to the prevalence of each mutation group. We used Supplementary Table 1 for 14 groups, splitting DNMT3A by reported R882 status. Each group gets one number, minus the log odds ratio divided by 0.1. The data contain no UK participant records here. Tables 5 and 7 supply alternative associations for sensitivity checks.

The basic model starts at the observed log odds and projects change over the known time gap. A fitted average drift, starting age, initial log odds and duration enter the rate. The group model adds indicators for mutation groups and interactions with age. The linked model also takes the UK number and its interaction with age. Those columns are linear combinations of the group columns. They change how ridge regression pools evidence across groups. They add no within-group information. A gain could result from regularization alone. The shuffled-label control tests that concern.

The [SardiNIA study](https://doi.org/10.1038/s41586-022-04785-z) contributes Supplementary Tables 2 and 4. The [Women's Health Initiative study](https://doi.org/10.1186/s12979-022-00278-9) contributes Table S2. We selected known variants at 2–20% at the first recorded age with another reading at least two years later. We predicted the last recorded reading. The US test comprised 104 variants in 80 people, with a median gap of 15 years. Italy had 108 variants in 88 people, with a median gap of 11.1 years. These are selected histories. Later detection could prompt earlier measurements to be recovered, and follow-up was required. The US study oversampled people previously identified with clonal hematopoiesis. The results cannot estimate incidence or screening accuracy.

## Primary comparison

Relative reduction in mean squared error on later log odds. Positive favors the linked model. Each person has equal weight, divided among their variants. Each fit selected its own penalty by leaving out one training person at a time. We held the weight scale fixed on deletion. The paired ranges are the middle 95% of 1,000 resamples of people in both studies, with retuning. They condition on the published UK estimates and omit their sampling uncertainty.

| Comparator | Italy → US | US → Italy |
|---|---:|---:|
| Repeat first value | +5.90% | +14.17% |
| Average drift | +1.31% | −1.01% |
| Age, initial value and duration | +1.19% | +5.01% |
| Refit with mutation groups | +1.01% [−10.22, +27.07] | +2.80% [−11.36, +11.34] |
| Fraction RMSE, group → linked, percentage points | 8.079 → 8.069 | 9.418 → 9.264 |

Against 500 random assignments of the UK estimates to groups, the upper tails with a one-count correction were 0.120 and 0.042. The plan required both at or below 0.05, positive lower bounds over both fitted controls and stable results at other cutoffs. It failed. Reducing the entry threshold to 1% changed the two gains over groups to +1.35% and −2.41%. At 0.5% they were −0.55% and −12.37%. Testing the first eligible follow-up gave −0.33% and +21.26%. Holding the test gene out of training in turn gave +2.48% and −0.18%. See [all comparisons](results.json) for fixed penalties, depth, alternative associations, omissions and raw error checks.

## Do the counts matter?

The US paper reports 69 of 182 with at least one qualifying variant initially and 27 with multiple. At the earliest age listed for each of the 156 people present in Table S2, we counted 69 with exactly one at or above 2% and 27 with multiple, before further filters. The difference remains unresolved. The timing of available records and definitions may differ. We make no correction to the published count.

Keeping only the US single-variant group left 57 eligible people. Gains were +0.71% and +0.20%. Applying the same restriction to both studies left 64 in Italy and 57 in the US, with +0.24% in both directions. In a separate analysis of people with two different mutation groups observed over the same interval, we tested the difference in later log odds. The gain was +0.53% among 12 people in the US and −8.85% among 11 in Italy. All intervals include zero. [Post hoc checks](counts.json).

## Does an earlier reading help?

We used the first two measurements to predict the last, requiring 1–20% at the second. The models could now use the previous change and its extrapolation. Adding this history to the linked model increased squared log odds error by 5.68% in the US and reduced it by 20.88% in Italy. Adding the UK term to the two-reading group model reduced that error by 0.09% and 8.98%, with neither interval excluding harm. Squared error in raw fractions increased in both directions. The 41 US and 151 Italian participants are selected under a different rule. [Serial and sixth-visit results](later.json).

## What about the later draw in Sardinia?

The original investigators published forecasts and subsequent measurements for 15 variants in 11 participants. We excluded all 11 from training and used the two most recent earlier readings. The paper reports 3.5% mean absolute error. Our simple average of absolute differences in the two published Table 4 columns is 3.73 percentage points over 15 rows. We cannot reconcile the exact calculation. Giving each person equal weight yields 3.83.

Only one coordinate matched directly across tables. Our initial plan required an unambiguous match on study code, chromosome, alleles, gene and protein annotation. That kept 13 variants in 10 people. Dropping the protein requirement gave 15 unique matches. After scoring we checked the positions against the [UCSC hg19 to hg38 map](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/) and the [reverse map](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/). All 15 positions agree uniquely in both directions among forward-strand, same-chromosome placements. This supports compatibility of the coordinates. We did not use outcome proximity to match or change the forecasts.

| Mean absolute error, percentage points | 13 strict matches | All 15 |
|---|---:|---:|
| Repeat latest reading | 3.027 | 3.872 |
| Published projection | 3.756 | 3.832 |
| Italy fit without UK term | 2.713 | 3.558 |
| Italy fit with UK term | 2.711 | 3.557 |
| US fit with UK term | 3.630 | 4.318 |

Across all 15, the Italian linked fit gained 0.275 points over the published projection [−2.180, +2.497]. Omitting one person could reverse that comparison. Removing the UK term cost just 0.0013 points [−0.0020, +0.0045]. These resamples hold the fitted forecasts fixed. The selected, published later observations provide an exploratory comparison. They cannot establish superiority.

## Replay

Use Python 3.14 in an isolated environment from the repository root. The standalone archive has its own instructions.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_somatic
python studies/telomere/somatic/replay.py ~/.cache/telobench-somatic --download
python studies/telomere/somatic/replay.py ~/.cache/telobench-somatic
```

The first command with --download retrieves four public article supplements and two coordinate maps. Use a private cache outside the checkout. The replay verifies each file by SHA-256 and compares all aggregate reports and the offline demo. An additional implementation shares the source parser but reconstructs primary scores by explicit participant deletion and augmented least squares. It checks the published forecast arithmetic separately. Last decimals may vary with numerical libraries. No source workbook, study code identifying a person or individual prediction is in the archive. Study and map usage terms apply separately.
