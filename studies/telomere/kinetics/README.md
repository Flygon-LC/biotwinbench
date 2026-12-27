# How far can starting length take us?

[Explore the measurements offline](demo.html) · [Forecast code](../../../biotwinbench/simulators/telomere_kinetics.py) · [Forecast results](results.json) · [Independent arithmetic check](audit.py)

**The short readings became much more concentrated at particular chromosome ends than a shared length rule could explain. We could detect this pattern in separate readings of the same samples. We could not reliably predict which ends would show it.**

The distinction matters for a simulator. Changing the common shortening rate can improve a forecast. Even choosing the best possible common monotone response after seeing the answer leaves a substantial mismatch here. A mechanism, selection of cells, or differences in how the samples were measured could all contribute.

This is an unranked, retrospective analysis of the public measurements in [Schmidt et al., Nature Communications](https://doi.org/10.1038/s41467-024-48917-7). The authors already described the rising fraction of short readings. Previous work in this project examined the same series. The analyses below were planned locally in sequence. The plans have checksums but no independent registration. Only the first forecast was specified before we calculated these short fractions.

## What could we forecast?

[Plan](PLAN.md) · [Scoring](evaluate.py)

We used 78,353 mapped measurements across six samples from one human fibroblast cell line. We gave equal weight to 39 autosomal ends, excluding the short arms of chromosomes 13, 14, 15, 21 and 22. A reading counted as short if it was strictly below 1,000 base pairs. Some late groups had as few as six reads.

We fit on stages 66.2, 68.7, 71.4 and 85, measured in cumulative population doublings. At stage 85, we predicted 96 and 106.1 without updating between forecasts. The simulator counts how many readings lie below the cutoff plus an estimated loss rate times the elapsed doublings. For each chromosome it learns the rate from the other chromosomes, then uses the target end’s starting distribution. The refitted regressions tune penalties by chromosome inside training.

| Method | Root mean squared error in percentage points |
|---|---:|
| Repeat the last fraction | 11.94 |
| Continue the end’s own trend | 10.27 |
| Share a trend in short fractions | 10.88 |
| Regression on summaries | 10.73 |
| Add four length bands | 10.40 |
| Include quadratic terms | 10.59 |
| Move the cutoff using a rate fit to short fractions | 10.36 |
| Move it using the rate of change in mean length | **8.81** |

The rate fit to short fractions reduced squared error by 24.71% against repetition, with a 95% resampling range of 16.02% to 33.31%. Against the regression with length bands it saved 0.74% [−7.82%, 8.74%]. Against mean length drift it increased error by 38.31%. Swapping the two forecast increments within the 17 eligible chromosomes gave a one-sided shuffle fraction of 0.656. Neither alternative cutoff nor an earlier starting stage passed the full criteria. The ranges resample 22 chromosomes with predictions fixed. They say little about other cell lines or people.

## A limit on length-only explanations

[Follow-up plan](LIMIT.md) · [Read splits](limit.json) · [Independent threshold calculation](audit.json) · [Best possible fit](oracle.json)

Consider an earlier read of length x. Let g(x) be its predicted probability of being short later, between zero and one. Suppose that probability never increases with length and every end uses the same rule. We assume each end's later fraction equals the average of g across its earlier read distribution. No individual molecule was followed.

Every such g is a weighted average of threshold rules, including constants. For two weighted groups of ends, their predicted difference is therefore an average of earlier differences across cutoffs. It cannot exceed the largest earlier difference. The code checks every observed length, keeping ties together. Even a stochastic model can fail this test. A model that allows selection or end-specific measurement changes can fall outside the assumption.

We split reads within each end and sample. Using first halves, including later readings, we chose two weighted groups to expose a large discrepancy. No single end could receive over 20% of a group’s weight. On second halves, we applied the frozen weights to both samples. We required at least 20 reads at both stages before splitting. The first two rows use the 1 kb cutoff. The others use each destination sample’s first-half lower quartile. All values are percentage points.

| Comparison | Ends | Observed difference | Ceiling | Excess | Conditional lower bound on excess |
|---|---:|---:|---:|---:|---:|
| 85 to 96 | 39 | 14.13 | 3.99 | 10.15 | 1.84 |
| 85 to 106.1 | 38 | 32.93 | 5.07 | 27.86 | 15.49 |
| Six matched fibroblast and induced pluripotent cell pairs | 169 donor-end pairs | 28.83 | 3.35 | 25.48 | 16.85 |
| HG002 reference sample measured twice | 39 | 3.02 | 3.11 | −0.09 | −10.44 |

The six donors each have their own cutoff, groups and ceiling. The table averages them equally. These are different cell types from the same study. The comparison does not measure chronological change in six people. All differences use unrounded data.

The one-sided Hoeffding calculation assumes independent reads within and across samples and allocates 0.05 across four comparisons. For any fixed true rule, its empirical prediction is bounded above by the empirical ceiling. This permits a bound using its two sample averages. The sum of squared read weights determines the radius. A roughly fivefold increase in this variance proxy would erase the final-stage lower bound. Dependence, shared technical effects and prior inspection of full samples limit interpretation. Treat these as conditional sensitivity checks. Of 20 more splits, 15, 20, 20 and zero respectively had positive lower bounds. The splits reuse the same samples.

For the final stage, the two groups' weights have total absolute mass two. A discrepancy of 27.86 therefore requires at least one error of 13.93 points on these empirical fractions. The conditional version gives 7.74. [Fitting the best possible rule](oracle.py) to the second halves, including the answers, sharpens the empirical minimum worst-end error to **18.18 points**. The corresponding values are 9.23 at the nearer stage and 8.31 on the repeat. Finite sampling itself can produce an error. The repeat score is not a noise correction to subtract from the other scores.

## Can we tell in advance where the rule breaks?

[History and donor plan](MEMORY.md) · [Results](memory.json) · [Transfer plan](BLIND.md) · [Transfer checks](audit.json)

* Continuing half of the previous unexplained change gave errors of 5.11, 5.83 and 13.09 points over three consecutive forecasts. Mean length drift gave 2.73, 5.60 and 12.36. Learning the correction also failed the criteria. When an earlier trend was unavailable in the training triples, we estimated it from other chromosomes over the first interval. The correction uses shared earlier data across chromosomes.
* On a separate 8 kb comparison, adding chromosome-end identity to a regression on the fibroblast distribution reduced squared error by 10.08% [−5.51%, 18.24%] on six held-out donors. The gain was 4.67% [−25.71%, 23.37%] against end identity alone. Ranges enumerate resamples of six fixed donor errors. Dropping one donor and refitting could reverse the first gain.
* We next chose the groups using only other donors or earlier intervals. The gap exceeded the ceiling for three of six donors on 21 common ends and zero of three chronological transfers. A large discrepancy discovered within a sample does not imply a stable correction for the next one.

These comparisons cannot identify telomerase activity, polymerase errors, a cause of cancer or a way to extend healthy life. A stronger test would move frozen forecasts to a separate longitudinal study with independent sample replicates and matched measurements of the proposed additional signal.

## Replay

Run from the project root or extracted bundle using a fresh Python 3.14 environment. The first run fetches pinned public figure workbooks from [the source archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM10_ESM.zip) by byte range and checks the [supplementary summaries](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM5_ESM.xlsx). The cache must be outside the source tree. Remove the download flag to run entirely offline. Study data retain their source terms.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 openpyxl==3.1.5
python -m unittest tests.test_telo_kinetics
python -m studies.telomere.kinetics.replay ~/.cache/telobench-kinetics --download
```

The replay checks the plans, aggregate scores, read splits, two threshold calculations, best-fit limits, transfer tests, curve and offline HTML. The archive includes code and aggregates only. No benchmark scores change.
