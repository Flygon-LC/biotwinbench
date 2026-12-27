# Which sample has more telomeric DNA?

[Try the matching rules offline](demo.html) · [Original plan](PLAN.md) · [Scores](results.json) · [Follow-up plan](BOUNDS.md) · [Exact ranges](bounds.json)

We took pairs of samples from different people with chronic lymphocytic leukemia (CLL). Only one member of each pair had a detectable SBS9 mutation signature. **Picking that sample as the one with higher tumor telomeric DNA content worked in 24 of 32 UK pairs and 15 of 16 Spanish pairs.** These two cohorts were already familiar from earlier work. We selected the rule with that knowledge. No tumor telomere values went into the matching algorithm.

The Spanish result survived a particularly harsh check. We gave a second algorithm all the answers and asked it to make the rule look as bad as possible. No way of forming 16 disjoint eligible Spanish pairs got fewer than 14 right. In the UK a different assignment could erase the result. The limits apply to these observations and eligibility rules only.

## What the assignment can change

We required the same Sanger IGHV band in the UK and the same sex and stage indicators in Spain. We also capped the within-pair gap in each of three measurements in units of cohort standard deviation. They were log comparison-sample telomeric content, log(1 + structural event count) and log(1 + substitution count). The original limit was one. Among assignments making the maximum possible number of disjoint pairs, we minimized total squared standardized distance on all available controls. Cases cannot be reused within a comparison. Assignments can include different subsets of people.

| Gap limit | UK correct | All possible UK counts, min to max | Spain correct | All possible Spanish counts, min to max |
|---|---:|---:|---:|---:|
| 0.5 | 18/24 | 15–21 | 8/9 | 8–8 |
| 1, original | 24/32 | 15–29 | 15/16 | 14–16 |
| 2 | 28/35 | 9–35 | 20/22 | 17–21 |
| 1 plus mean balance | 28/32 | 15–29 | 9/11 | 9–11 |

The endpoints are attainable. The bands describe choice of assignment, not sampling uncertainty. At each unbalanced limit the minimum-distance assignment was unique within numerical tolerance. We used a large cost for ineligible edges, then maximized or minimized correct counts with distance breaking ties. Separate linear programs on the eligible bipartite graphs verify the extremes. Only this intentional hindsight analysis uses answers to choose pairs.

Similar pairs do not ensure similar group averages. In the original UK and Spanish pairs the largest mean gaps were 0.43 and 0.69 standard deviations. After seeing this, we repeated the optimization requiring each absolute standardized mean difference to be at most 0.10. Binary selection of people plus a constrained assignment finds the largest feasible group. The UK kept 32 pairs and Spain fell below the planned 15-pair minimum. The stricter UK refit reduced error by 56.1% [27.5%, 73.6%]. The 15/32 worst case still exists with balance enforced.

## How far is the UK result from chance?

In a [later sensitivity analysis](MARGIN.md), we minimized total matching distance squared subject to caps on correct calls, keeping all 32 UK pairs. The cheapest assignment with at most 16 correct costs **15.006% more** than the best match. Allowing just 1% extra cost can lower the score from 24 to 21, and 5% can lower it to 19. Even unlimited cost within the eligible graph cannot push Spain to half. These percentages describe the cost function for matching. They are neither medical effect sizes nor changes in predictive error.

For every threshold, binary integer optimization gave a feasible assignment and the linear relaxation matched its objective within numerical tolerance. This certifies that no cheaper assignment could reach the same cap. [All thresholds and objective values](margin.json)

## Do models improve?

We held both members of each pair out together. Unmatched observations were still available for training. Adding the **continuous SBS9 fraction** to the local models improved the estimated difference between members. This differs from the fixed rule above, which uses presence alone.

| Original pairing | UK | Spain |
|---|---:|---:|
| Eligible cases before matching | 245 | 90 |
| Fixed rule order, exact 95% range | 75% [56.6, 88.5] | 93.8% [69.8, 99.8] |
| Model order without → with SBS9 | 21/32 → 25/32 | 14/16 → 15/16 |
| Mean squared error of paired log differences | 0.342 → 0.155 | 1.082 → 0.434 |
| Reduction in that error | 54.5% [23.1, 72.7] | 59.9% [45.6, 72.2] |
| Reduction across 20 other splits | 49.1 to 60.6% | 53.8 to 64.0% |

Both primary comparisons passed the original thresholds. The percentages measure squared error on **selected between-person differences**. They do not measure individual forecast accuracy or additional lifespan. Spain improved by only one ordering decision. The binomial ranges assume independent pairs with a common chance of success. Paired ranges resample fixed out-of-fold errors 5,000 times. They omit uncertainty from rematching, retraining and selecting the question. Repeated partitions share observations.

For each training set, inner fivefold validation selected a constant, linear ridge, quadratic ridge or one of three Gaussian kernel ridge models by individual log content MSE. The five outer folds hold out people for testing. All penalty choices and transformations for prediction use training rows alone. Kernels use exp(−factor × mean squared standardized distance), with factors 0.25, 1, 4. Penalties from 0.001 to 10 by decades apply to mean loss. The UK covariates also include indel and copy-number alteration counts, six coverage and dropout measures and the numeric Sanger band. The UK published classification can incorporate the signature, so we exclude it. Spain also includes age, sex, two stage indicators, purity and ploidy. The countries lack common coverage of all those features.

## What failed

* Among specimens with positive SBS9, picking the higher half of positive values worked in 30/37 UK pairs but only 5/8 in Spain. With tighter matching it fell to 10/18 in the UK. In German lymphoma it worked in 18/41 and adding the fraction increased squared error 5.1%. The presence comparison in Germany had only six pairs. A graded biological effect remains unproven.
* After rematching without comparison-sample telomeric content, the fixed rule picked the higher comparison-sample content in 13/35 UK and 14/20 Spanish pairs. These results leave uncertainty about specificity. A second UK estimator, Telomerecat, agreed with the fixed prediction in 25/32 tumor comparisons. Both estimates use the same underlying sequencing.
* The additional 215 UK cases lacking numeric Sanger measurements produced 71/84 correct presence comparisons. They do not supply independent confirmation of the measured subgroup analysis.

These are **same-specimen proxy measurements**. Shared technical effects, residual imbalance and tumor subtype could matter. The presence of a signature estimate depends on the calling method. No result identifies a mechanism or forecasts aging, telomerase activity, DNA polymerase fidelity, treatment safety or future cancer risk. No official ranking changed.

## Data and replay

[Robbe et al.](https://www.nature.com/articles/s41588-022-01211-y) supplied UK tables S2, S3, S26 and Extended Data Fig. 8a. [Sieverling et al.](https://www.nature.com/articles/s41467-019-13824-9) and [UCSC Xena PCAWG](https://pcawg.xenahubs.net/) supplied the Spanish CLL and German B-cell lymphoma records. Data processing differs between studies. The Spanish and German samples share a resource. An earlier [study of lymphocytes](https://www.nature.com/articles/s41586-022-05072-7) described related associations. This stress test makes no claim of biological discovery. Plans have local hashes without an independent timestamp. Source terms apply. No records or identifiers ship in the archive.

Open demo.html directly. From the extracted kit root on Linux use Python 3.14. The second replay uses ten public inputs and checks their hashes. Omit --download for a populated cache. Integer optimization can take several minutes. The replay stops if it cannot certify the optimum.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/pairs/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_pairs
python -m studies.telomere.pairs.replay
python -m studies.telomere.pairs.replay "$HOME/.cache/telobench-pairs" --download
```
