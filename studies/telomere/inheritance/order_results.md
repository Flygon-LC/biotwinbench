# How well does a parent’s telomere ranking carry over?

**Parent rank helped. Our attempt to decide when to ignore it failed the consistency check.** We used one rule learned from two earlier studies to predict which of a child’s shared chromosome ends run short or long relative to one another. It lowered mean squared rank error by 2.59% versus regression. In Family 2 it raised error by 8.46%. We also tried finding just the shortest third. Regression recovered slightly more.

[Interactive comparison](explorer.html) · [First plan](RANK.md) · [Original scores](orders.json) · [Sensitivity plan](WEIGHT.md) · [Sensitivity results](weights.json) · [Simulator](../../../biotwinbench/simulators/telomere_order.py)

## What we could predict

[Martin et al., Nature Communications (2026)](https://doi.org/10.1038/s41467-026-77414-2) described weaker preservation of length order in some relatives carrying a familial POT1 variant. We read the paper and saw the graphs before designing the comparison. Our contribution is a retrospective transfer test and an analysis of how much the rule can improve predictions. The original observation belongs to the study authors. No new participants were recruited and there was no blind registration.

We used the published pairing of chromosome ends. For every parent and child, the researchers had already found a set of shared ends and sorted them separately for each person by the 75th percentile of measured length. We ask how well a parent's order estimates a child's order **within that set**. This assumes that the match, shared set and both carrier labels are available. Matching can depend on the child's data. We cannot assign the shortest end in a whole genome, predict a child's absolute length or follow a person through time from this experiment.

The [pinned article PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC13669393.1/PMC13669393.1.pdf) supplies 140 matched ranks from Figure 3D–G and 396 from Figure 4A–D. We take the solid series for the first sample in Figure 3D–E to avoid double counting. The [reader](rank_sources.py) accepts only the expected series sizes and complete rank grids with deviations under 0.002 rank units. It reproduced the four pooled adjusted R² values printed in Figure 4 at their reported precision. Each plotted point was also checked with a second PDF reader during development. Only the pypdf extraction is needed for replay.

There are **three families**, seven children and fourteen parent–child series. The five siblings in the last family share parents. We average squared errors over ends in a series, series in a family, then families. Gains are ratios of mean errors. Parents and children receive separate standardized ranks, each with mean zero and variance one by construction. Midranks handle ties in development data.

## Which rule travels?

Development used the [previous measurements and inclusion rules](README.md) for the 42 traced ends in [Cechova et al.](https://pubmed.ncbi.nlm.nih.gov/41473289/) and 43 arm averages in [Chai et al.](https://doi.org/10.1038/s41467-026-77310-9). Their rank correlations were 0.768 and 0.349. The latter uses the average of the two parents after averaging copies within each parent. These proxies differ from the target assay. We used the mean slope of 0.558 for all ordinary predictions. If both relatives carried the familial variant, our proposed rule predicted the middle rank for every end. In contrast, the regressions learned how much to trust the parent from the other two families in turn. None used held-out outcomes to fit coefficients.

| Predictive rule | Mean squared rank error | Proposed rule’s gain over this comparison |
|---|---:|---:|
| Predict the middle for every end | 1.0000 | +15.95% |
| Always use the external slope | 0.8957 | +6.16% |
| Linear regression | 0.8629 | +2.59% |
| Cubic regression | 0.8601 | +2.27% |
| Separate regressions according to whether both carry | 0.8597 | +2.23% |
| Proposed rule | 0.8405 | — |
| Keep half the slope when both carry | 0.8370 | −0.43% |

| Family | Gain over linear | Gain over cubic | Gain over regression with the same labels |
|---|---:|---:|---:|
| 1 | +13.65% | +12.97% | +8.00% |
| 2 | −8.46% | −7.80% | −0.56% |
| 3 | +2.05% | +1.25% | −0.59% |

Dropping Family 1 from the summary while holding forecasts fixed reverses the +2.59% to **−3.29%**. Just 17 of 27 ordered resamples of three families favored the rule over linear regression. With three families, this describes sensitivity and gives no reliable population interval. Coding parental sex instead of carrier status is especially relevant because the carrier was the father in both of the first two families and the mother in the third.

The mean rank correlation for a child carrying the variant was 0.150 with the parent who also carried it and 0.476 with the other parent. Among the remaining siblings in Family 3 those correlations were 0.623 and 0.445. Each family gets equal weight within each comparison. The proposed assignment ranked first among eight ways to swap the parent receiving zero weight in carrier children. The smallest possible one-sided fraction is therefore 1/8. Scrambling rank matches independently within each series never did as well in 10,000 runs. Siblings can share the same ends, so scrambling series independently cannot establish population significance. Shared properties of chromosome arms could also contribute to the signal. The plots lack arm names for controlling those properties.

For the shortest third, take the lowest whole number of ends up to one third of each set. Count how many truly short ends this selection recovers, giving fractional credit for random tie breaking. A random choice recovers 32.7%, the proposed rule 46.2% and linear regression 46.8%. Changing a positive multiplier alters the squared error while preserving order. This explains why a gain in squared error need not improve retrieval.

## What we learned after scoring

[The sensitivity analysis](weights.py) varies how strongly the rule intervenes. For a starting slope s and adjustment d, the prediction uses s + wd. The error for standardized ranks with correlation r is 1 − 2r(s + wd) + (s + wd)². Averaging these quadratics describes every setting between zero and full adjustment. It also gives a best possible value for this class if we already know the outcomes.

* With the external slope fixed, even the best possible weight in Family 2 leaves 1.31% more error than ordinary regression. Changing only the amount of suppression cannot fix it.
* Starting instead at regression, blend toward the separate regressions for the two groups. All three families improve only for small positive weights below about 16.53%. In Family 2 even the optimal blend can improve by at most 0.0644%. At half strength, overall error falls 1.39% but Family 2 loses 1.58%.
* The upper limit moves to 28.28% with equal training weights per pair, 22.97% when restricting to carrier children, and 14.06–23.63% when dropping one sibling at a time. Even grouping by parent sex alone improves all three for small weights below about 11.26%. Grouping only by the parent's variant status has no such interval.

These bounds use the same outcomes. Picking a weight from them would be tuning on the test families. The results motivate testing an independently specified partial adjustment with more families, both parental origins, sibling comparisons and labeled arms. Differences in age, measurement quality, treatment and selection could also affect rank preservation. This study cannot evaluate a proposed intervention, telomerase activity, polymerase error rates, aging rate or cancer risk. No competition scores change.

## Replay

Use Python 3.11 or later, NumPy, openpyxl 3.1.5 and pypdf 7.4.2. From the repository root or an extracted replay bundle, use a private directory outside the checkout. The first command can download four checksum-pinned public files under the original sources' terms. Remove the download flag to run offline. No rank pairs are distributed.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python -m studies.telomere.inheritance.orders "$data" --download --check
python -m studies.telomere.inheritance.weights "$data" --check
python -m studies.telomere.inheritance.explorer --check
python -m unittest tests.test_telo_order
```
