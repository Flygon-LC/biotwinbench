# Does the match matter?

[Interactive study](demo.html) · [Original comparison](PLAN.md) · [New histologies](NEW.md) · [Two-component model](MIX.md)

**A second sample from the same person helped recover a hidden tumor measurement in 15 of 18 projects.** Adding matched telomeric DNA content to a regression with demographic and genomic information reduced project-centered squared error by 7.54% and 11.96% in the two directions. A separately fitted tree model also improved. The larger regression did not consistently outperform a much simpler model that already had the match. An estimated tissue mixture could explain some of the improvement. Neither the connection to aging nor added value for survival was established.

This is an unranked retrospective analysis. The first two tests switch training and test roles among the same 1,228 people. The third tests 691 additional people from 12 other histologies. The survival subset overlaps the first two. Whole projects are held out, but all use the same PCAWG resource. The original publication, study metadata and project sizes were known. Plans are local, with hashes saved in the results. The last two plans follow earlier scoring. Some TCGA projects appeared in other BioTwinBench work. The earlier CLL paired study is outside this sample.

## Data and target

[Sieverling et al.](https://doi.org/10.1038/s41467-019-13824-9) supplied [Supplementary Table 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC7002710.1/41467_2019_13824_MOESM3_ESM.xlsx). The target is log2 telomeric read content in a primary tumor specimen. The paired input is the analogous measure in its matched comparison specimen. These are sequencing estimates of abundance. They do not give lengths of individual chromosome ends or the rate of loss. We never use the reported tumor-to-control ratio as input to recover the tumor. The source reports relationships between tumor features and telomere measures. This study asks whether the information transfers to a different project.

Using [UCSC Xena's public PCAWG hub](https://pcawg.xenahubs.net/) and the [PCAWG resource](https://doi.org/10.1038/s41586-020-1969-6), we matched all 2,519 measurement pairs to unique donors by specimen code. We kept primary specimens and required at least 30 per project and histology. Breast, kidney, liver, ovarian, pancreatic adenocarcinoma, pancreatic endocrine, prostate and stomach groups each had at least two qualifying projects. The study reuses published groups, which can include different subtypes. [Source file names and checksums](sources.py) identify the exact public tables. No downloads from restricted archives are necessary. Repeated type labels concerned metastatic specimens outside the analysis.

## A measurement in another project

Train on the largest project of each histology, then reverse. The multivariable control fits age, missing age, sex, purity, ploidy, genome doubling, total substitution signature counts, breakpoint count, 39 signature features and two mutation flags for TERT and truncating ATRX or DAXX alterations. These flags are annotations, not direct enzyme measurements. The model with the match adds log control content. Both fit a free intercept per histology plus ridge slopes with penalty 0.1, using training means and scales. Each training project has equal weight.

The main score averages the variance of the log2 errors across test projects with equal weight. The metric forgives a constant error in each project. The model itself gets no information on test outcomes. Positive percentages mean less error. Brackets are paired percentile ranges from 1,000 resamples of people within projects, refitting on every draw. They condition on the set of projects.

| Comparison | 462 people, 10 test projects | 766 people, 8 test projects |
|---|---:|---:|
| Centered MSE, control → matched | 0.3934 → 0.3638 | 0.4969 → 0.4374 |
| Reduction | 7.54% [1.78, 12.92] | 11.96% [6.51, 16.80] |
| Reduction with full shift included | 23.70% [17.80, 29.42] | 26.15% [16.88, 32.52] |
| Gain over age, sex and match | 2.02% [−10.15, 7.18] | −2.05% [−20.38, 4.20] |
| Gain from mutation flags when match available | 0.94% [−3.97, 4.63] | 0.94% [−4.57, 3.78] |
| Projects helped by matching | 8/10 | 7/8 |

The matched input met the initial criteria for incremental information. No one of 999 random reassignments within project and age decade did as well, in either direction, with or without further stratifying by sex. These are held-out swaps with the model fixed. Shared technical factors can travel with a pair. Gains persisted at both other penalties, above the 70% purity threshold in eligible groups, and after removing any one histology from scoring. A US kidney project lost 8.3%. Selecting penalties separately by holding out entire training projects gave 6.36% and 8.93% gains over the same context, but losses versus age, sex and match. [Primary results](results.json) and [later checks](novel.json).

## New types and tissue composition

The 12 additional groups come from 11 projects that each supplied a qualifying group outside the original eight histologies. Two brain groups share one project. Training uses all original projects. New histologies have no fitted intercept, so we assess only centered error. The gain was **3.66% [−2.37, 10.99]**, positive for 7 of 12 groups. Resampling whole test projects with predictions fixed instead gave [0.09, 7.29]. Only the former resamples people and refits. The new-type criterion failed. Among specimens with at least 70% estimated tumor purity, keeping groups with at least ten eligible people, the change was −3.88% across 343 people. This restriction also changes which projects contribute.

An ordinary cell component could create a correlation even when tumor cells share no extra signal with the comparison sample. In a sensitivity check we estimate the ordinary DNA fraction as

```
q = 2 × (1 − purity) / (2 × (1 − purity) + purity × ploidy)
bulk = q × matched content + (1 − q) × predicted tumor-cell content
```

We fit log bulk errors, using an exponential prediction of tumor-cell content. The expanded model also includes the control reading as a predictor inside the tumor-cell component. In new types we substitute the mean training intercept. Neither tumor-cell content nor the ordinary-cell component is directly observed. The mixture assumes the control specimen can stand in for the ordinary cells and ignores differences in sample processing and sequencing efficiency.

| Exploratory change in centered MSE | Forward | Reverse | New types |
|---|---:|---:|---:|
| Matched input added to extremely randomized trees | +8.52% | +10.19% | +2.05% |
| Restricted mixture versus context | +4.12% | +5.20% | +5.71% |
| Expanded versus restricted mixture | +1.50% | +2.12% | −1.35% |

Positive means lower error. The expanded model’s gain over the restricted one had ranges [−0.20, 3.01], [0.69, 3.54] and [−3.27, 0.64]. These [later ranges](mix.json) hold trained predictions fixed. The sample match is useful within the initial comparison. Its origin is unresolved.

## Did both readings improve survival ordering?

**No clear improvement.** Kidney, ovarian, pancreatic adenocarcinoma and liver groups had at least ten recorded deaths on each side per histology. Of 731 participants with usable records, 329 had a recorded death. Within each project we compare every observed death against people whose observed times extend strictly beyond it. We fit logistic regression on the feature differences with an additional broad stage encoding where available. Stage conventions vary. Each project has equal weight, including one with only 16 comparisons. The losses measure how much probability the model assigned to the wrong order. Lower is better. Equal odds yield 0.6931.

| Held-out sample | 244 people | 487 people |
|---|---:|---:|
| Context log loss | 0.7576 | 0.7915 |
| Context plus both readings | 0.7649 | 0.8031 |
| Loss reduction [95% range] | −0.0073 [−0.0245, +0.0111] | −0.0116 [−0.0979, +0.0097] |
| Correct order, context → both | 47.5% → 48.4% | 49.1% → 49.3% |

The primary time is Xena’s combined time field. Giving priority to death times for deaths and last follow-up for survivors did not reverse the loss. In 1,000 valid participant resamples per direction, draws missing all comparable pairs in any project were redrawn (137 and 135 skips). Uncertain timing of specimen collection relative to diagnosis, missing follow-up, differing treatments and censoring limit interpretation. These scores do not establish prospective value. [All survival checks](ordering.json).

## Reproduce

Use Python 3.14 in an isolated environment. From the repository root run

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5 scikit-learn==1.10.0
python -m unittest tests.test_telo_contrast
python studies/telomere/contrast/replay.py ~/.cache/telobench-contrast --download
```

Use a private folder outside the repository. Omit --download for cached replay. The standalone bundle has a top-level replay.py. The checks verify source bytes, the aggregate comparisons, resamples and HTML. A second numerical implementation shares the loader and rebuilds the main regression and survival comparisons using augmented least squares and explicit pair differences with Newton steps. It does not independently reconstruct the source data. Results are checked to seven decimal places. Numerical libraries can affect the last digits. The demo works offline with no script. The archive includes code, plans and aggregate results only. The source studies’ terms apply separately.
