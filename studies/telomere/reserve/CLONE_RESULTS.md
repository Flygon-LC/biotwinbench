# What survived the six-donor comparison?

[Offline demo](../clocklink/demo.html) · [Analysis choices](CLONES.md) · [Missing markers](MISSING.md) · [Code](clones.py) · [Numbers](clones.json) · [Complete replay](../clocklink/README.md)

[Shi and colleagues, 2022](https://www.frontiersin.org/journals/cell-and-developmental-biology/articles/10.3389/fcell.2022.890574/full#T2) reported paired urine-derived cell populations with detectable and undetected telomerase activity. Their original paper already describes the growth difference. We compared prediction rules, selection and robustness using their published Tables 1–3 under CC BY. The six donors each contribute one pair. Their shared age and donor characteristics cancel in a within-pair difference. The same six donors underlie every split below.

### What was available

The screen took place at passage 2. Table 3 reports surface markers at passage 4. Total growth begins at passage 0 and ends at the last reported passage. The score therefore includes earlier growth and does not isolate growth after screening. We used activity **status** only. A dash has no assigned concentration. Two Table 2 activity readings exceed the stated donor maxima in Table 1. This could reflect different measurement times. The tables do not resolve it. Table 1 gives 80 positives among 117 clones (68.4%) while the article reports 70.2%. The six contributing donors had 191 combinatorially possible positive–negative pairings by those counts. The outcome table shows six pairs, with no complete sampling account. We cannot assume all possible pairings had observed outcomes.

The table orders the positive clone first. We joined Tables 2 and 3 by clone name. We exclude table position, clone identifiers and doubling time from modeling. Starting the comparison with the opposite member of any pair changes the signs of both the prediction and outcome. The error stays the same. A test checks this property. A shortcut that always chose the first row would also look perfect. Any public challenge must conceal table order and identifiers.

### What the model learned

Using the average gap from the other five donors, the activity model got the direction right for all six. Mean observed difference was 21.32 population doublings. The mean absolute miss was 2.78. A refitted ridge using 15 surface-marker contrasts missed by 21.57. Its fully observed 12-marker counterpart missed by 22.79. The direct joint ridge gave the activity term the same penalty as the surface terms. Adding status reduced squared error by 21.1% [1.2, 41.4] for 15 markers but this varied from a 2.0% loss to a 13.2% gain when deleting one donor and refitting. The 12-marker improvement was 57.6% [37.2, 78.9] and also reversed on deletion. Intervals resample six fixed prediction errors 10,000 times. Overlap in training sets and selection of the six pairs are outside the intervals.

Two pairs' outcomes were visible during XML inspection before we wrote the plan. Fixing the activity gap using those two pairs gave 4/4 correct on the other four, mean squared error 8.98 versus 474.82 for zero gap. One of 16 sign assignments did as well. Two additional hypothetical pairs with a reversed gap of the observed mean magnitude would erase the advantage over zero on that four-pair test. This is a sensitivity calculation. We have no evidence that omitted pairs actually follow that pattern.

### A counterexample to uniqueness

We searched 12 markers after seeing the results. One nonlinear rule asks which member is further from a center fitted to that marker in the training donors. Both CD73 and CD105 tied activity at 6/6, even with training-only centers. Choosing the marker by inner donor validation and averaging tied predictions got 3/6. Searching 3,640 signed three-marker votes in hindsight gave 40 perfect rules. None of 30 single directed comparisons did so.

Across all 64 assignments of the six observed gap magnitudes to positive or negative signs, the fitted activity rule achieved perfect order twice. Searching all 12 center rules produced at least one perfect rule in 30 assignments. Ten produced two or more. These counts describe opportunity for selection in this dataset. They are not randomization probabilities for the original biology.

| Donors held out at once | Distinct splits | Activity | CD73 | CD105 |
|---|---:|---:|---:|---:|
| 1 | 6 | 6/6 | 6/6 | 6/6 |
| 2 | 15 | 30/30 | 28/30 | 28/30 |
| 3 | 20 | 60/60 | 48/60 | 52/60 |
| 4 | 15 | 60/60 | 36/60 | 44/60 |

These are repeated predictions of the same six outcomes. Because all six gaps are positive, an average of any training subset is necessarily positive too. The activity score's stability in this table follows from that fact. It does not multiply the sample size. The size of the gap is a separate test. When four donors were held out, activity had mean absolute error 2.93 doublings. The best of 12 marker rules, selected in hindsight, had 8.93.

With entire age bands held out, all three rules still got every direction right. For absolute clone totals, ridge on age and activity missed by 2.93 in donor holdouts but 12.79 when transferring between age bands. Using separate training means for each activity class gave 2.87 and 4.32. This illustrates why predicting the ordering alone is insufficient.

[Specificity choices](SPECIFICITY.md) · [Results](specificity.json) · [Post-score center search](CENTER.md) · [Marker-by-marker results, additional sign enumeration and all split sizes](center.json)

### The stricter future-growth test

[Lee et al.](https://doi.org/10.1371/journal.pone.0144177) provide a different tissue and 14 donors. We predicted differences in growth **after passage 3**, leaving both test donors out. The same starting data and future counts were used for early and late assay comparisons. The 91 pairs share donors. The assay correction is a nondecreasing fit to training residuals. The age comparison uses the published −0.2 doubling per year rule. The growth comparison fits ridge on age, day, prior count and speed. These checks were motivated by earlier scores in the same records.

| Added term | MSE gain over age | MSE gain over growth history |
|---|---:|---:|
| Early activity | +20.33% | +1.51% |
| Later activity | −21.41% | −11.74% |
| Early length | −7.90% | +8.01% |
| Later length | −31.17% | −3.76% |
| Both early measures | −7.75% | −1.31% |
| Both later measures | −34.15% | −13.36% |

For early activity the 95% donor interval was −20.3% to +50.7% with the age baseline and −40.4% to +30.6% with growth history. Full deletion and refitting gave −8.7% to +7.2% against growth history. Of 16,384 within-donor time swaps, 548 gave at least as much early advantage over age and 4,104 did so over growth history. In 999 wrong-donor permutations the corresponding counts for matching or beating early activity were 25 and 175. The time points need not be exchangeable. Fixed-prediction intervals use donor multiplicities on each side of a pair. The reviewed cross-sectional differences in [Sputova et al. Fig. 3D](https://doi.org/10.1186/2041-9414-4-4) do not supply paired post-assay outcomes. We found no independent replication of the same six-pair test.

[Timing decisions](TIMING.md) · [Results](timing.json) · [Implementation](timing.py) · [Earlier growth tests](README.md)
