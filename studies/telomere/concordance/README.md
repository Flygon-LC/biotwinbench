# Why do short telomeres cluster?

[Open the offline demo](demo.html) · [Aggregate results](results.json) · [Analysis plan](PLAN.md) · [Exploratory extension](SHARED.md)

The hospital data show strong clustering. A single shared influence can reproduce it. The more detailed simulator did not reliably predict better when the cell labels were correct. We also reproduced a published difference between two measurement rules and tested how fragile it is. These are retrospective analyses of existing findings. No clinical use or leaderboard points.

## How many people have at least three very short readings?

We studied four groups of lymphocytes, enriched for naive T, memory T, B and CD57+ cells. Each flag denotes a flow-FISH reading below the first percentile for age. Insufficient material means no recorded flag for that subset. We treated bulk lymphocytes as a fifth, overlapping measurement.

The three groups at Texas Children's Hospital had 107, 37 and 103 people with severe, moderate and mild aplastic anaemia. Given the five separate flag rates in each group, we tried to reconstruct how often an individual had at least three of the four subset flags, separately for those with and without the bulk flag. We scored the conditional probabilities using mean negative log likelihood in natural units per person. The observed counts were 5, 5 and 15. Of the 25 people, 23 also had the bulk flag. The task uses aggregate margins from the evaluation groups. It cannot establish prediction of individual future changes.

| Dependence model | Expected count, observed 25 | Log loss ↓ |
|---|---:|---:|
| Independent | 2.25 | 0.48237 |
| Fresh healthy blood | 15.78 | 0.13248 |
| Frozen healthy blood | 17.99 | 0.12260 |
| Common correlation refitted on other severity groups | 25.83 | 0.11295 |
| Fresh plus a refitted shared shift, exploratory | 23.27 | 0.11263 |
| Frozen plus a refitted shared shift, exploratory | 22.91 | 0.11376 |

Independently rearranging each subset while preserving the exact number of flags in each group never yielded more than 10 in 19,999 draws. The plus-one randomization p-value was 0.00005. Bulk includes the measured subsets. Shared ancestry of cells, illness, sampling and correlated measurement errors can all produce dependence. Rejection of independence does not distinguish these explanations.

### Did the simulator need the right cell labels?

From [Aubert et al., Table S1](https://doi.org/10.1371/journal.pgen.1002696) we used 131 fresh and 345 frozen complete records. We removed age and sex trends, transformed residual ranks to normal quantiles, learned a correlation matrix per preparation, then applied the new group's marginal cutoffs to simulated draws. Changing every subset numerator by up to one in either direction gave ranges of 13.62–18.02 and 15.67–20.37. These are digitization sensitivities, not confidence intervals.

Correct labels ranked 21st and 13th among 24 assignments. Preserving only links to a latent continuous bulk score gave losses of 0.13389 and 0.12210. Fitting a single correlation to the other two severity groups gave correlations of 0.94–0.96 and improved on both healthy matrices. This control has access to two groups from the new site.

After seeing the miss, we added one shared Gaussian shift and refitted its variance fraction separately on the other two groups for every label assignment. With identical integration for the common model, the losses were 0.11308 for common, 0.11263 for fresh and 0.11376 for frozen. The true labels ranked 14th and 13th. With twice as many numerical draws and a different seed they ranked 13th and 12th. The small advantage in fresh blood reversed in frozen blood. Three overlapping training splits at one hospital cannot resolve differences this small. External testing would require another hospital with paired measurements.

## Did more detailed measurement reduce errors?

[Alter et al., Table 2](https://haematologica.org/article/view/6236) compared people with dyskeratosis congenita and unaffected relatives. The bulk rule flagged 63 of 65 cases and 11 of 127 relatives. The three-of-four rule flagged 54 of 55 cases and 7 of 127 relatives. Denominators differed. We translated these frequencies to probabilities for positive and negative flags using Bayes' rule at an assumed 5% prevalence. This assumption was chosen after seeing the target prevalence. Both rules used the same prior. The direction held at 1%, 10% and 25%.

[DeCleene et al., Tables 2–5, Figure 2 and supplement S5](https://pmc.ncbi.nlm.nih.gov/articles/PMC12952280/) studied 439 referrals including the 247 above. Their composite case definition used genetic and clinical criteria independent of telomere readings. The paper already reports that the detailed rule reduced false positives. Our additional analysis joins the published counts, compares transferred and refitted probability errors, and calculates how many case-label changes could reverse the finding.

| Study designation | Neither | Bulk only | Three-of-four only | Both |
|---|---:|---:|---:|---:|
| Case | 5 | 0 | 0 | 18 |
| Other | 381 | 14 | 2 | 19 |

The discordant pairs split 14 to 2 in favour of the detailed rule (two-sided exact p = 0.00418). Both missed the same five cases, all outside the anaemia group. With only 23 cases and zero discordances the one-sided 95% exact upper limit for the case disagreement rate is still 12.2%. Equality of sensitivities is unresolved.

| Probability error, mean squared ↓ | Bulk | Three-of-four |
|---|---:|---:|
| Family-study rates | 0.03792 | 0.03349 |
| Refit on other Texas referrals | 0.03888 | 0.03453 |
| Refit within severity group, including a separate group without anaemia | 0.03714 | 0.03396 |

The first reduction was 11.7% relative, or 0.00443 absolute. A paired percentile interval from 20,000 participant resamples was 0.00030 to 0.00851. It holds family rates and case labels fixed, ignores possible family ties and excludes model selection and source uncertainty. In the anaemia and remaining groups separately, both intervals included zero. Refits use leave-one-person-out counts with a half count added to each class. We lack continuous measurements to refit a more flexible classifier. Records were not linked across studies and participant independence across publications cannot be verified.

**Sensitivity to classification.** Genetic evaluation was incomplete. If three of the 14 bulk-only referrals were missed cases, transferred probability error would favour bulk. Six changes tie the binary error counts. These are hypothetical relabellings with fixed predictions. They do not estimate the number of missed cases. This work does not validate a diagnostic tool, a mechanism of ageing, telomerase activation or a cancer-risk model.

## Replay

Use Python 3.14 in a fresh environment. Run from the repository root.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 pymupdf==2.3 xlrd==2.0.2
python -m unittest tests.test_telo_concordance
python -m studies.telomere.concordance.replay ~/.cache/telobench-concordance --download
```

The replay verifies hashes of the public papers and workbook, reads the tables, checks Figure 2 bar heights against bulk totals, reruns simulations, checks the plans and compares all archived values and the demo. Use a private cache outside the checkout. Omit the download flag for offline verification after one run. No participant records or article images are redistributed. The local plans record analysis order without independent timestamping. The public results were known. No adjustment for multiple comparisons across the research series.
