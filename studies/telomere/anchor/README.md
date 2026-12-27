# The fifth measurement

[Interactive demo](demo.html) · [Simulator](../../../biotwinbench/simulators/telomere_anchor.py) · [Plan](PLAN.md) · [Full results](results.json)

**A correction improved raw squared error by 45.8% without improving a single difference between people.** It corrected the average error for each type of cell. This was an exploratory finding after the primary model failed. The model's proposed cell connections placed 13th among 15 arrangements. A fifth measurement made two explanations mathematically distinguishable, but neither had consistent predictive support.

The task is to estimate a missing, age-referenced measurement in the same blood sample. All studies are retrospective. No prediction of future loss, inferred carrier status, treatment recommendation or new leaderboard score follows from this experiment.

## What the fifth measurement tested

An earlier four-cell test showed that assigning a common fluctuation to the naïve T and NK/T groups or to their complement, memory T and B, gave identical predictions whenever the weights summed to one. The fifth cell group, granulocytes, belongs to neither proposed pair. Its presence breaks that symmetry.

We used [Aubert et al., Table S1](https://doi.org/10.1371/journal.pgen.1002696) for development, with 75 fresh and 270 frozen adult samples. We removed linear age and sex trends separately in each preparation. From the ten variances of cell differences, we estimated five private variances plus shared variance for naïve T and NK/T (N–K), and B cells and granulocytes (B–G). These are statistical relationships. Markers can overlap and the NK gates in particular need not isolate identical cells across laboratories.

The test uses [Coukos et al., Table 2](https://doi.org/10.1097/HC9.0000000000000500), on idiopathic porto-sinusoidal vascular disorder. Of 22 published profiles, 20 had all five cell types. One lacked granulocytes and one lacked B cells. The parser checks all 22 reported averages to within 0.011 kb, then discards the averages, bulk measurements and classifications. Higher printed deficits correspond to shorter telomeres. We hid each reading in turn. The main plan preceded computing these errors, after seeing the publication and inspecting its format, ranges and arithmetic. File hashes guard against drift. They cannot establish blinding or independent registration.

### Errors in kilobases

| Model | Differences between people | Raw readings |
|---|---:|---:|
| Equal average of four | 0.544 | 0.673 |
| Separate variance per group | 0.539 | 0.711 |
| **N–K and B–G model** | **0.582** | **0.697** |
| N–K alone | 0.548 | 0.793 |
| Memory T and B alone | 0.541 | 0.718 |
| Healthy ordinary regression | 0.593 | 0.621 |
| Healthy ridge | 0.587 | 0.634 |
| Ridge refitted in the clinical study | 0.636 | 0.439 |

All columns show root mean squared error. In the first column we subtract each person's prediction error from each other person's error, separately per cell. The average square equals twice the sample variance. No clinical data enter the healthy fits. Local ridge holds one person out and tunes the penalty on the remaining 19, so different people in a comparison can have different fitted rules. A [second analysis](PAIRS.md) held out both people together and gave local ridge 0.610 kb, still worse than averaging at 0.544 kb for differences. [Exact results](pairs.json)

Adding granulocytes to reconstruct the other four measurements reduced squared error by **13.0% [−0.2, 20.9]** for differences and **24.1% [5.9, 34.6]** for raw values. This comparison allows both the new measurement and its B–G connection. The reverse test was weaker. Predicting granulocytes with B–G added to N–K increased squared error on differences by 144%, with an interval that included no change. This asymmetry matters because the five-mask model was worse than simple averaging overall. The independent-variance rule beat the two-link model when trained on either healthy preparation alone.

N–K alone lost 2.6% on differences versus memory T and B alone. With B–G included, N–K gained 25.9% [−10.2, 41.9] on differences but lost 20.4% on raw values. Neither the location rule nor the full transfer rule passed.

The intervals are paired 95% percentiles of 5,000 resamples of people, keeping all masks together. We refit on resampled development sheets. Local controls retain fixed out-of-fold predictions, so their intervals miss refit uncertainty. The 190 comparisons between people share 20 observations. Label ranks are descriptive. There is no adjustment for multiple comparisons.

## A tempting result after scoring

[Exploratory specification](PATTERN.md) · [All masks and sensitivity](pattern.json) · [Exact check](check.py)

We noticed that the direction of errors resembled the published age-adjusted deficits of 60 TERT or TERC variant carriers in Aubert Table 2. This motivated the correction after the test results were visible. For a hidden cell j, average the other four readings and add the published deficit of j minus the average published deficit of the other four. No coefficients are estimated in the receiving cohort for that calculation.

| Correction | Raw RMSE, kb |
|---|---:|
| No correction | 0.673 |
| Fixed inherited deficiency pattern | 0.495 |
| Proportional version | 0.546 |
| Healthy age-18 pattern scaled to the same spread | 0.431 |
| Cell offsets fitted on the other 19 people | 0.395 |

The fixed correction reduced mean squared error by **45.8% [35.3, 57.8]** versus averaging. It improved the mean over cells in 19 of 20 people, yet doubled the error for naïve T cells. It placed eighth among 120 placements. Training local offsets gave lower error. All intervals here condition on the template and the post-scoring choice. The proportional version made between-person squared error 18.3% worse [5.9, 49.0].

For any cell, changing every prediction by the same d leaves (prediction A + d) − (prediction B + d) unchanged. The independent standard-library checker reads the published measurements as exact fractions. The mean squared bias fell from 0.31207 to 0.10450 kb². The residual variance stayed at 0.14079 kb². The squared error of pair differences was exactly 4505253/15200000 kb² both times. This conclusion is algebraic for additive corrections. It does not imply there is no useful signal in the other cells.

## Test on blood disorder groups

[Exploratory group test](TAIL.md) · [Results](tail.json)

We used [Alter et al., Supplemental Tables S1 and S2](https://haematologica.org/article/download/7248/44390) to reconstruct a missing fraction below a reference threshold from the other four fractions in each of four disorders. The published counts were visible when choosing this check. The carrier pattern was expressed in approximate standard deviations inferred from Aubert's healthy 1st to 99th percentile spread. The model shifts normal quantiles, so this test depends on distributional assumptions.

At the first percentile threshold the carrier rule missed by 10.91 percentage points RMSE, the age-18 control by 9.97, and the rule refitted across the other three disorders by 7.43. On the same participants with a Z-score cutoff, the errors were 9.84, 9.20 and 6.11 points. The carrier vector ranked 13th of 120 in both analyses. There are only four groups, with varying cell denominators. Results for the two thresholds do not constitute two replications.

## Replay

From the repository root or extracted zip, use Python 3.14 in a fresh environment.

```sh
python -m pip install numpy==2.5.4 xlrd==2.0.2 pypdf==7.4.2
python -m unittest tests.test_telo_anchor
python -m studies.telomere.anchor.replay ~/.cache/telobench-anchor --download
python studies/telomere/anchor/check.py ~/.cache/telobench-anchor/11265777.xml
```

Remove the download flag to repeat offline. The replay pins both article XML files, the healthy workbook and the threshold supplement. It regenerates the scores, checks the exact calculation and verifies the offline demo. The zip can be rebuilt with `python -m studies.telomere.anchor.package TeloBench-anchor.zip`. It includes no participant data or source papers. Original terms apply, including [the Coukos article's noncommercial and no-derivatives conditions](https://creativecommons.org/licenses/by-nc-nd/4.0/). Keep the inputs in a private cache.
