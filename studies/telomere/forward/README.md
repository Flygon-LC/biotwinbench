# What can a twin tell us about a later telomere reading?

[Open the interactive study](demo.html) · [Forecast equations](../../../biotwinbench/simulators/telomere_forward.py) · [First analysis](results.json) · [Model checks](retest.json) · [Pair comparisons](identity.json) · [Independent count check](counts.json)

**A model could use a second blood sample from the same family while losing track of which sample came from which person.** In 210 Swedish twins from 128 families, giving a regression both initial readings reduced average squared error across 20 ways of splitting up the families. Swapping the two readings at prediction time did slightly better still. The advantage over a model using only a person's own reading was uncertain when we repeated fitting and model selection in resampled families.

A direct check needs no model. In 62 pairs with comparable visit ages, the twin with the higher starting reading still had the higher reading years later in **32 pairs**. The estimate of 51.6% has a wide 95% bootstrap interval of 38.7% to 64.5%. The study leaves open how much reflects assay noise, changes in blood composition, shared conditions or genuine biological changes. We cannot infer a person's telomere shortening rate from this result.

## What we tested first

The [local analysis plan](PLAN.md) was written after inspecting the source and its coverage and before estimating the Swedish associations. The plans are hash checked. They have no public registration or external timestamp. All results are retrospective and unranked.

The published workbook has 3,973 rows from 845 people in 445 families. For each twin we used the first recorded leukocyte ratio of telomere signal to a single-copy reference gene (T/S). We required the twins' initial ages to be within a year. We predicted the log ratio at the first available reading at least five years after **both** starts. We skipped intermediate measurements. The forecast horizon was supplied using the actual recorded age difference. From the later start to follow-up the median gap was 7.1 years, with a range of 6.1 to 15.9. We needed only one returning twin for this test. Predictions from all five held-out folds were pooled, with equal weight per person and relatives always assigned together.

The simulator uses a fixed family association borrowed from an earlier [parent and child dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC9195426/). The coefficient 0.3758127 came from age-adjusted normal ranks in 453 Chinese families. Treating it as a correlation on the log scale for Swedish adult twins is a strong assumption. Only this coefficient transfers across studies. The time, age and sex trends and persistence slope are learned in the Swedish training folds. We have no zygosity labels in this file.

Let x and z be the initial readings after removing fitted trends. If r is the fitted persistence of a person's reading and k is the borrowed association, the forecast adds `r x + k(1−r)(z−k x)/(1−k²)` to the later trend. This uses equal starting variances and a persistent shared covariance. Setting k to zero recovers the own-reading fit. [The plan](PLAN.md) specifies the complete design.

| First split | Root mean square error in log T/S | Reduction in squared error using the borrowed rule instead, 95% interval |
|---|---:|---:|
| Repeat own reading | 0.2447 | +59.31% [42.07, 66.77] |
| Regression with own reading | 0.1580 | +2.47% [−18.00, 17.96] |
| Tuned ridge with own reading | 0.1558 | −0.39% [−19.49, 15.12] |
| Borrowed family rule | 0.1561 | — |
| Regression with both readings | 0.1527 | −4.52% [−18.13, 15.34] |
| Tuned ridge with both readings | 0.1503 | −7.80% [−23.40, 5.30] |

Each percentage is 100 times one minus the ratio of pooled mean squared errors. Intervals use 2,000 family resamples. We refitted the linear rules in the original folds. Comparisons involving ridge held both sets of out-of-fold forecasts fixed. Each ridge selected its own penalty by four inner family folds, including when testing quadratic features. [Full results](results.json) include all controls.

The true twin beat all 1,999 sets of unrelated substitutes matched approximately by age and sex. This is a check on family matching. Using a twin also needs to beat omitting the second sample. The borrowed rule lost to the own-reading linear model among men and among people under 65. Omitting one family reversed the overall point gain. When the person's initial reading was hidden, the twin-only rule gained 8.52% [−13.89, 26.81] over the trend alone. **None of the three planned criteria passed.**

For a separate functional check we took 141 people from 96 families with complete baseline and follow-up observations of physiological age, cognition, functional aging and frailty. Adding both initial blood ratios to ordinary regression on the initial functional measures and trend variables changed the average error reduction across these outcomes by −1.95% [−4.23, 0.10]. This sample overlaps the main analysis.

## What the apparent gain buys

The [second analysis](RETEST.md) was designed after looking at the first results. It compares independently tuned linear ridge models with the same timing and demographic inputs. Adding the second reading helped on all 20 splits of the same people. With forecasts averaged across splits, the estimated gain was 6.21% [1.66, 10.15] when resampling fixed predictions. On the original split the gain was 6.88% [−1.45, 16.38] in 1,000 family resamples that repeated scaling, inner penalty selection and fitting. These intervals concern different procedures. Neither gives us 20 independent studies.

Using both readings gained just 0.15% [−1.14, 1.80] over supplying their mean alone. Swapping their identities at prediction time lowered root mean square error from 0.1499 to 0.1495. Of the 82 families with two returning twins, the paired ridge model correctly ordered 42. The root mean square error of the difference was 0.1583. Always predicting a tie scored 0.1565. These 82 pairs include unequal follow-up times.

## A paired check that can be counted by hand

The [third analysis](IDENTITY.md) required both follow-up ages to be within a year, leaving 62 pairs. For each additional measure we used exactly the same visits and people on both sides. Each measurement predicts **its own** later ordering. A tie at either visit receives half credit.

| Measure | Matched pairs | Kept order | Tied | Reversed | Kept order for T/S | Exact paired p |
|---|---:|---:|---:|---:|---:|---:|
| Physiological age | 50 | 38 | 1 | 11 | 28 | 0.0433 |
| Cognition | 41 | 30 | 2 | 9 | 21 | 0.0143 |
| Functional aging | 43 | 30 | 1 | 12 | 22 | 0.0784 |
| Frailty | 52 | 31 | 9 | 12 | 27 | 0.0894 |

For cognition the score was 75.6% versus 51.2% for T/S. The 24.4 percentage point gap has a paired bootstrap interval of 7.3 to 41.5. The continuous and rank analyses use 10,000 family resamples with predictions held fixed. Separate **post hoc** exact two-sided tests exchange the two scores within each family under an exchangeability assumption. No contrast clears a Bonferroni threshold of 0.0125 for four comparisons. The smallest adjusted p is 0.0573. This correction supplements the original exploratory plan. Instruments differ in reliability and ties, and only 22 pairs have all five measures. [Other families and forecasts in both directions](identity.json) are included for transparency.

## What if the two people come from different families?

We then [specified another check](MATCH.md) on the same 62 pairs. In 632 comparisons across 59 families, people from different families kept their order **61.4%** of the time [51.9%, 70.9%]. They were matched on sex and within three years of each other at both visits. Using the same comparison weights, the actual twins kept their order **52.1%** of the time. This differs from 32/62 because people with more matches have more weight. We resampled families 10,000 times, recomputing comparison weights in each draw. The difference was +9.3 percentage points [−6.6, 24.8]. Tighter age matching, matching measurement numbers and restricting the initial gaps all gave positive point differences with wide intervals. The directional test failed. The labels only identify different families in the supplied file. Other kinship is unknown.

We added a forecast with separate equations for the family average and the difference between twins. Exchanging their labels reverses the sign of the predicted difference while leaving their average unchanged. Five folds kept relatives together, with 1,000 family resamples repeating all fits and inner penalty selection. Removing the starting mean increased point error. Removing the individual gap slightly lowered it. The full rule gained 3.86% [−31.47, 18.31] over ridge with a person's own reading and 0.78% [−29.99, 7.23] over ridge with both. Neither result resolves the uncertainty. [All matched and forecast results](match.json)

## Reproduce it

Use a fresh environment. Verified with CPython 3.14.4. Run from the checkout or the extracted package root.

```sh
python -m pip install numpy==2.5.4 openpyxl==3.1.5
python -m unittest tests.test_telo_forward
python -m studies.telomere.forward.replay ~/.cache/telobench-forward --download
python -S studies/telomere/forward/check.py ~/.cache/telobench-forward/elife-51507-supp2.xlsx
```

Omit `--download` to repeat offline. The last command alone uses only standard Python. It reads the spreadsheet XML directly, uses decimal ages and counts the possible score exchanges. The main loader uses openpyxl and resets the worksheet dimensions because the workbook reports only a single cell. A missing default style warning is harmless. Both paths verify the source digest. The full replay compares every archived aggregate and rebuilds the offline demo in memory. To reproduce the archive run `python -m studies.telomere.forward.package TeloBench-forward.zip`.

## Source and limits

Li et al., [eLife 2020](https://elifesciences.org/articles/51507), Swedish Adoption/Twin Study of Aging, [Supplementary file 2](https://elifesciences.org/articles/51507/figures) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The subgroup definitions, log transformations, models and comparisons here are new analyses. The archive contains no participant rows. The replay retrieves the public workbook from the PMC open access archive into a separate local cache.

The paper describes a [relative blood qPCR assay](https://www.aging-us.com/article/100995/text), batch adjustment and exclusion of ten extreme measurements. A [later SATSA report](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711563/) describes processing stored specimens after the last collection wave. We cannot independently reproduce those laboratory corrections from this file. Selection for survival, attendance and available assays limits the population. Age is a proxy for timing. We have no evidence here about telomerase activation, polymerase fidelity, cancer risk, intervention safety or a biological mechanism of aging.
