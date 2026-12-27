# TeloBench · Does the matching chromosome end help?

**One blood pedigree passed the planned test. A second family with averaged measurements missed it.** A model trained on a separate trio study used one weight to transfer information about telomere length across generations. It did particularly well at estimating the difference between the two ends of the same chromosome. Ordinary regression with the same input remained competitive.

[Offline comparison](demo.html) · [First plan](PLAN.md) · [Second plan](TRANSFER.md) · [Same-end check](SPECIFICITY.md) · [Simulator](../../../biotwinbench/simulators/telomere_inheritance.py)

This retrospective study tests a connection between **measurements**. It does not forecast a child's aging rate or establish telomerase activity, DNA copying errors, cancer risk or treatment safety. The cited teams already described inheritance. Here we ask how well a rule learned from one study works in others, what happens when we break the match and how much depends on the statistical control. These were local plans written in sequence with the published findings known. We had no blind collection or outside registration. The official competition is unchanged.

The [Dutch to US transfer](trio_results.md) compares family measurements with ages alone. [See how three unusual families affect the result](families.html).

The [three-family POT1 follow-up](order_results.md) tests how much to trust the order of chromosome ends. [Explore the comparison](explorer.html) with family-by-family regression controls.

## Data and unit of analysis

* [Zhou et al., Nature Communications](https://doi.org/10.1038/s41467-026-78944-5) studied 75 trios. [Source Data](https://pmc-oa-opendata.s3.amazonaws.com/PMC13889854.1/41467_2026_78944_MOESM4_ESM.zip), sfig4f, gave 1,571 matched parental and child length pairs in 88 combinations of arm and parent role. These pairs reuse people. The table has no family keys, so we used it only for training. We did not infer family membership. Each match was determined by the authors using information from the child. A match is available here even when the length is hidden.
* [Cechova et al., preprint](https://pubmed.ncbi.nlm.nih.gov/41473289/) supplied [Table 27](https://pmc-oa-opendata.s3.amazonaws.com/PMC12746033.1/media-2.xlsx). Among autosomes, 42 ends have mother and daughter measurements. The authors trace the inherited copy, including its grandparent of origin. We use their assignments as given. Testing the preceding generation reuses the mother and the same pedigree. It adds no independent family.
* [Chai et al., Nature Communications](https://doi.org/10.1038/s41467-026-77310-9) report [Source Data 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC13642928.1/41467_2026_77310_MOESM4_ESM.zip). Figures 3A–C give arm labels for Family 1. Take the mean of available allele medians on each autosomal arm per person, then average both parents' inputs. We use the 43 arms represented in all three people. The measurement mixes inherited and other copies. The other five families in S15 have cluster labels in place of arm names. We use those data only in the separate assay test below.

These are published blood summaries. Differences in populations, ascertainment, support per end, length definitions and laboratory processing matter. Studies are treated as separate collections. We used no individual sequence files, no restricted data, and no linkage between registries. See the original articles for terms and attribution. The replay bundle contains code and aggregate results only.

## How the simulator works

For each arm and parental role, learn the average parent and child length in base pairs. Subtract these means from each training pair. Pool the centered pairs and fit a single least-squares slope through zero, weighting each pair equally. Keep that slope **0.1757513** fixed in every external test.

    predicted child = typical child + slope × (observed parent − typical parent)

The biological assumption is that it matters **which** chromosome end the measurement came from. The weight itself is a statistical fit. It includes shared family traits and assay effects, so it is neither a heritability estimate nor a biological rate.

In each of 22 folds, hide both ends of one chromosome. For the simple prediction add the mean prediction error correction learned on the child's remaining chromosomes. Do the same for the control using only the typical child value. This estimates a missing part of a profile given other readings from the same person. The fully external result without the offset is separate.

For a stronger control, fit ridge to the reference child and parent means, short versus long arm and maternal grandparent of origin. In Family 1 replace the grandparent indicator with the separate maternal and paternal reference means, also retaining the averaged reference means. In each comparison fit once without the actual matched parental measurement, then again after subtracting the fixed parental adjustment from the training response. Add it back to predictions. A third ridge gets the observed parental deviation as a free feature. Repeat with standardized squares and interactions. Each model selects its own penalty by inner chromosome folds and fits its scaling on training rows only. See [refit.py](refit.py).

## Results

Percentage reduction in mean squared error, relative to the comparator in each row. Ranges are paired 95% percentiles from 5,000 chromosome resamples of held-out errors within each child. Both ends stay together. Fits are fixed. These describe sensitivity to chromosomes, **not** uncertainty across families. They omit refitting, systematic laboratory effects and multiple analyses.

| Comparator | Traced maternal copy, 42 ends | Family 1 averages, 43 ends |
|---|---:|---:|
| Typical arm + child offset | 21.4 [12.3, 30.2] | 12.3 [2.2, 21.1] |
| Refitted linear, no match | 18.6 [8.5, 32.9] | 9.5 [−1.2, 18.9] |
| Refitted quadratic, no match | 15.5 [3.7, 27.5] | 13.5 [1.4, 24.3] |
| Linear with freely fitted match | 11.4 [−3.5, 37.1] | −1.6 [−21.1, 14.1] |
| Quadratic with freely fitted match | 3.3 [−33.9, 34.4] | 27.2 [13.9, 38.8] |

The traced comparison met the 5% and positive lower-bound rules against all three no-match controls. Its linear root mean squared error fell from 1,228 to 1,108 bp. The freely fitted match gave 1,178 bp. In Family 1 the same three errors were 676, 643 and 638 bp. The linear range versus no match crossed zero there. Adding read depth to the Family 1 quadratic controls changed the gain to **−5.1%**. Requiring two copies per arm and person left 33 ends and a 10.2% gain versus arm plus offset with a range crossing zero. Neither family establishes model superiority.

### Failure cases

* Without any local calibration, the frozen prediction overestimated the child by 1,528 and 1,495 bp on average. Carrying the parental deviation through unchanged gave smaller raw errors than the frozen weight in both studies. In the traced study, correlations were 0.32 for the reference profile, 0.45 for the frozen prediction and 0.59 for that unit-weight rule. Family 1 gave 0.31, 0.31 and 0.16.
* The calibrated arm profile can itself hurt. In Family 1 it scored 905 bp RMSE versus 712 for a child-only mean. The linked profile scored 847, still worse than the mean. The refitted controls improve on that weak profile. Full outputs include both comparisons.
* Dropping five acrocentric short arms left a 17.4% gain against the arm baseline in the traced pedigree. The earlier generation yielded 15.9%. On 37 ends spanning three generations, using the model's prediction of the mother in a second step gained only 2.6% [−2.7, 6.5] versus arm plus offset. Error was 24.6% higher than when using the actual mother. Other child measurements are still used to calibrate that offset.

### Does the pairing matter?

For each complete chromosome subtract the reference profile, then estimate the child's short-minus-long arm difference. Compare with no parental adjustment and with the two centered parental contributions exchanged. Enumerate all assignments to count how often squared error is at least as low as the observed match. This diagnostic assumes exchangeable signs. Reliability can differ across ends.

| Child | Complete chromosomes | Matched RMSE | No link | Swapped | Swap tail |
|---|---:|---:|---:|---:|---:|
| Traced copy | 20 | 1,678 bp | 1,935 bp | 2,243 bp | 0.00295 |
| Family average | 21 | 998 bp | 1,133 bp | 1,295 bp | 0.00283 |

A shared error in the reference means could help the correct pairing. In a later check, subtract each person's mean across shared ends and compare the **difference between the two daughters** with the fixed slope times the **difference between the two mothers** on the same end. The reference terms cancel. Among 42 common ends the model reduced squared error versus zero difference by **16.2% [10.3, 26.6]**. Omitting each chromosome in turn gave 14.8–20.9%. A separate intercept fitted only on the other chromosomes yielded 16.4%. The corresponding gain on within-chromosome contrasts had a range crossing zero. Against a freely fitted quadratic match, the fixed adjustment lost 17.2% with a broad range.

Giving each daughter the other mother's reading on the correct end increased error relative to the correct match. The reductions relative to the wrong match were 16.7% [8.3, 24.4] and 8.6% [−10.3, 22.8]. Family and laboratory coincide here. Subtraction cannot remove study-specific patterns shared within a family. No generalization claim follows from two children.

## A different check across six families

The same Chai workbook includes variant abundance in bp and length estimated from the same assay. A variant count can predict total length partly because the variants contribute to the length. As a stress check subtract the published variant amount from length before predicting. Differences of medians need not equal the median of differences. This cannot create an independent measurement.

With more than 20 reads per cluster, 1,557 summaries from 19 people remain. Center predictors and outcomes within each person. Compare log read depth and its square with the same fit plus variant abundance. Hold out one entire family at a time and give equal weight to families, then people, then clusters in both fitting and scoring. This tests relative differences across a person's measured ends. The person's mean is removed using their own data. There is no prediction of a new person's absolute level.

| Outcome | MSE reduction | Families helped |
|---|---:|---:|
| Total length | 32.25% | 6 of 6 |
| Length minus variant amount | 5.58% | 6 of 6 |
| Length minus twice the amount | 3.13% | 5 of 6 |
| Subtract once, require more than 40 reads | 3.92% | 5 of 6 |

For single subtraction the fixed-fit family resampling range was 3.21–8.13%. The quadratic extension gained 6.57% over depth. The linear fit with the variant values randomly reassigned within person gave −5.88% in expectation. On 90 pairs in Family 1, removing the arm mean as well gave 11.84%. At the higher coverage threshold only 16 such pairs remained and that gain reversed to −1.27%. Shared measurement error, read selection and subtraction itself can generate associations. The six families test this assay comparison only. They are not six replications of the inheritance result.

## Replay

Use Python 3.11 or later, NumPy and openpyxl 3.1.5. Keep the source files in a private directory outside the repository. Download mode verifies hashes before reading. No participant-level output is written. The local plans and archived results are unranked.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python -m studies.telomere.inheritance.evaluate "$data" --download --check
python -m studies.telomere.inheritance.transfer "$data" --download --check
python -m studies.telomere.inheritance.specificity "$data" --check
python -m studies.telomere.inheritance.demo --check
python -m unittest tests.test_telo_inheritance
```

[Pedigree results](results.json) · [Family transfer and assay checks](transfer.json) · [Specificity checks](specificity.json)

A stronger study would need multiple families on the same platform with traced copies, independent assays and unseen later visits. The clinical and aging questions remain open.
