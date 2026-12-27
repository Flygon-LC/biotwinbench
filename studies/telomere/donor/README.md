# The missing follow-up

[Interactive experiment](demo.html) · [Initial decision record](PLAN.md) · [Post-score analysis](FOLLOWUP.md) · [Scores and uncertainty](results.json) · [Model](../../../biotwinbench/simulators/telomere_donor.py)

**Our primary prediction test failed.** For two-year overall survival, knowing donor telomere length lowered the estimated Brier score by 0.00229 relative to two donor age bands. The range accounting for both study groups ran from a loss of 0.00595 to a gain of 0.00936. Even the point estimate lost to an age comparison that knew the new centers’ survival rates.

**The clearest result concerns how to test a claim.** We can sometimes tell whether missing outcomes could reverse a forecasting result using only a published survival curve and risk table. In these recipients, the extra measurement worsened the one-year forecast for every possible pair of missing-outcome counts on both endpoints. At two years even a perfect record of follow-up would leave a second question. Does the comparison know how the donor population has changed?

## What the demo shows

The first screen is a secondary endpoint, two-year relapse-free survival. Among donors aged at least 40, the share with short leukocyte telomeres went from 100/398 to 63/97. Both panels use the same individual-group forecasts. Both comparisons assign a single probability to all recipients with older donors.

* The original comparison weights the short and long groups in the proportions observed in discovery. The length forecast wins in all 92 combinations of final group counts.
* Give the comparison only the new centers’ aggregate proportion of short readings, keeping individual group membership hidden. Now the length forecast wins in 35 of 92 combinations.

These are counts of possible pairs of totals. They have no implied probability distribution. The apparent advantage against the first comparison can partly come from shifting the average forecast. It can persist even if the relationship between groups reverses. The experiment uses fixed discovery probabilities. Sampling another training group is a separate source of uncertainty.

| Endpoint | Horizon | Short group event-free count | Longer group event-free count | Wins vs original mix | Wins vs new mix |
|---|---:|---:|---:|---:|---:|
| Overall survival | 1 year | 44–48 | 28–31 | 0 / 20 | 0 / 20 |
| Overall survival | 2 years | 40–46 | 8–31 | 117 / 168 | 49 / 168 |
| Relapse-free survival | 1 year | 41–43 | 27–29 | 0 / 9 | 0 / 9 |
| Relapse-free survival | 2 years | 34–37 | 7–29 | 92 / 92 | 35 / 92 |

The intervals in the table describe possible counts given published follow-up. They are separate from confidence intervals. Treat endpoints and horizons separately. Completions across them need not be jointly possible.

## Source and split

[The Chinese multicenter study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12957556/) reports a retrospective analysis of allogeneic transplants for acute leukemia. We read the published vector paths for overall survival (death) and relapse-free survival (relapse or death) from Figures 2 and 4. The discovery group has 1,049 recipients at one hospital and the replication group has 153 at three other hospitals. Those authors already reported survival associations and the replication outcomes. The local plan followed a reading of their figures. This is an open reanalysis, without prospective blinding.

Donor leukocyte telomere length was measured by quantitative PCR. We use the authors' discovery threshold of 6.92 kb. Figure 4 splits older donors (at least 40 years) at that threshold and groups all younger donors together. Predictions for the 56 replication recipients with younger donors are identical in both main forecasts. All 153 count in the primary score. The donor measurement does not track telomere change in recipients. We do not observe telomerase activity, copying fidelity or mutations here.

## Forecasts and controls

For each group, the simulator transports the discovery survival curve unchanged, with the probability of remaining event free multiplied by the observed survival ratio at each step. This empirical forecast uses no test outcome. The two-band age fit at each horizon minimizes expected squared error under the group survival estimates and discovery enrollment weights. This standardized marginal fit can differ from fitting a pooled Kaplan–Meier curve to individual records with different patterns of censoring.

For each group, let q be the forecast, p the test survival estimate, and w the group's share at transplant. Expected Brier error is the sum of w times [p(1−p) + (p−q)²]. This estimates marginal prediction error under independent censoring within groups. It is not a measured individual error or a score restricted to participants still under observation.

| Brier reduction × 1,000 for length model | OS 1 year | OS 2 years | RFS 1 year | RFS 2 years |
|---|---:|---:|---:|---:|
| Original age bands | −1.06 | +2.29 | −0.67 | +8.19 |
| Age bands with new donor mix | −0.66 | +3.10 | −0.42 | +6.05 |
| Best age bands using test outcomes | −4.79 | −2.00 | −4.92 | +4.25 |
| Pooled length curves, older donors only | −0.43 | +0.73 | −1.95 | +5.17 |

Positive is better. The third row is a hindsight bound for the two bands. It uses the replication outcomes, so it cannot serve as a prospective forecast. For the fourth row we use the discovery length-only curves over all ages and compare them with age-specific length curves on the same 97 recipients. The conservative overlap sensitivity for that two-year OS gain spans −9.02 to +10.48 Brier units per thousand.

At one year the discovery OS forecast favored the shorter group, 87.0% vs 85.5%. At replication even the highest possible shorter survival (48/63) falls below the lowest possible longer survival (28/34). At two years the discovery probabilities were 72.3% and 79.6%, and replication estimates were 72.1% and 90.3%. Only eight of the 34 remained under observation and at risk in the latter group. The study's follow-up estimates are consequently sensitive to assumptions about those no longer observed.

For the new-mix comparison let u be the short fraction among older donors, d the predicted longer-minus-shorter probability and D the actual difference. Among older donors, the Brier reduction is exactly u(1−u)d(2D−d). When the sign of the forecast is wrong this quantity is negative. When the sign agrees, the forecast can still fail by overshooting. The original-mix comparison includes an additional difference in squared errors of the mean. The replay verifies both decompositions and scores every count combination a second way by summing losses for positive and negative outcomes.

## Counting ties without reconstructing people

This check followed the original scoring. For a standard unweighted, right-censored Kaplan–Meier curve with no delayed entry, a jump from S to S′ implies an event fraction of 1−S′/S. The event count is an integer. For each jump the risk set lies between the adjacent annual risk counts, with at least one event per remaining drop. We bound the possible integers allowing ±0.0001 in each plotted probability. An independent calculation enumerates every admissible risk-set size in the annual interval and checks the possible event multiplicities. Neither method infers individual event or censoring times.

In the shorter replication group, 23 drops by two years in relapse-free survival represent 26 events. Three drops each represent two. Counting one event per drop gives a looser upper limit of 40 people without relapse or death. Checking multiplicity lowers that to 37. At least 34 were still at risk. In the longer group the same bounds are 7 and 29. Thus 4 × 23 = 92 combinations. We retain the looser limits in the archive.

The bounds assume the risk tables and step paths are correctly aligned, show every drop and use the stated group order. No test jump is on a one- or two-year tick. A separate shift of each study's readout by up to a week at the three tested offsets checks the point comparison. Allowing ±0.0001 reading error in discovery forecasts and the original age reference, the one-year losses and two-year RFS gain keep their signs under both Brier and logarithmic loss across the count bounds. These are conditional arithmetic checks. They do not prove an effect in the population.

## What uncertainty remains?

The archive includes 50,000 independent normal perturbations of the group survival estimates, clipped to [0,1], conditional on the starting mix. We use the step variance approximation S² times the sum of (1−r)²/r, with r the ratio across a drop. Under exact Kaplan–Meier steps this equals Greenwood variance for single events and overestimates that contribution for ties. The normal approximation can still be inaccurate for small samples and close to the boundaries.

For two-year RFS the range against original age bands is +0.14 to +16.23 per thousand if discovery forecasts are held fixed. Including discovery uncertainty widens this to −2.84 to +21.14. Overlapping pooled and age-specific discovery estimates have unknown covariance. We add their linearized standard deviations before combining with independent test variance. The ranges are approximate pointwise sensitivities. They exclude hospital clustering, threshold selection and multiple testing. Monthly results share follow-up and are exploratory.

## Checks outside the original study

The [CIBMTR study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5898974/) reports adjusted overall mortality hazard ratios for longer vs shorter donor readings in three acute leukemia groups. The discovery estimate was 0.73, similar to the Chinese 0.71. The two CIBMTR validation estimates were 0.94 and 1.25. A ratio of one is closer on the log scale to both than either discovery estimate. An inverse-variance fixed-effect summary of the two validation estimates gives 1.11 (approximate 95% range 0.87–1.42). Thresholds, assays, case mix, follow-up and adjustments differ. Hazard ratios do not directly validate a two-year probability.

A [separate US trial analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11930427/) reports an adjusted two-year mortality gap of 6.9 percentage points for donors over 35, compared with a 7.39-point unadjusted discovery gap here. That analysis used a 6.7 kb threshold, different age bands and fitted absolute risks. We treat it only as context. The trial has appeared in [earlier assay work](../graft/README.md).

The original Chinese analysis did not establish modification by donor age. Group curves cannot resolve continuous age, transplant compatibility, disease status, or individual treatment effects. This unranked study offers no guidance for choosing a donor. An individual test needs held-out centers with compatible baseline measurements and a model refit on continuous age and clinical risk. The official leaderboard is unchanged.

## Reproduce

From the repository root or the extracted archive, use a clean Python 3.14 environment.

```sh
python -m pip install numpy==2.5.4 pymupdf==2.3
python -m unittest tests.test_telo_donor
python studies/telomere/donor/replay.py ~/.cache/telobench-donor --download
```

Omit `--download` to verify cached inputs offline. Four public article files are hash pinned. The package contains aggregate forecasts and source code, with no articles or participant records. See [source mapping](sources.py), [arithmetic checks](audit.py), and [evaluation](evaluate.py).
