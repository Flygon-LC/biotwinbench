# Does a baseline telomere assay help predict weight six months later?

Local decision record written before fitting or scoring. This is a retrospective
analysis of Oshakbayev's public workbook (10.17632/pggxcpbs4n.1), without an
independent timestamp or registration. The source inspection included sample
sizes, group means of weight change, ranges, assay arithmetic and duplicates.
No claim about an intervention effect or an individual patient's care follows.

## Rows and information available

Use the 107 matched clinical and paired assay rows. Define each ΔCt as the
mean β-globin cycle threshold minus the mean telomere threshold at the same
visit. Average available technical readings, requiring at least two. Inspect
the workbook's weight changes and fold calculations for discrepancies and
use the original weights and recomputed ΔCt. No six-month variable or change
enters the prediction features.

Exclude both members of each pair sharing all six technical readings at either
visit, leaving 95 rows. This is a retrospective selection using follow-up data.
Repeat with all 107 as a sensitivity. Keep rows sharing a full visit together in
all splits and uncertainty draws. Count a row once in the score.

## Two questions

1. Predict six-month weight in kg from starting weight, age, sex code, diabetes
   duration and group. Add only baseline ΔCt.
2. Separately predict six-month ΔCt from baseline ΔCt, age, sex code, diabetes
   duration and group. Add only starting weight.

Compare each pair as linear ridge regressions and again as quadratic ridge
regressions. Include all pair products of standardized continuous features,
sex and group indicators, excluding redundant powers of binary indicators and
products between group indicators. Center group indicators on training
frequencies. An unseen group gets the training-average group representation.
Estimate all scaling, coefficients and tuning using training rows only.
Include repeating the starting measurement as a simple reference.

Use a free intercept. Choose by inner four-fold mean squared error between
fitting the level and fitting the change with the baseline added back. Tune
the ridge penalty on mean loss over 0.001, 0.01, 0.1, 1, 10 and 100 for
each regression separately. Keep tuning folds common to all candidates.

## Evaluation

Use ten shuffled five-fold partitions stratified by group with seed 6731.
Average losses across repetitions within row. As a transfer stress test,
hold out each entire group once and summarize separately and pooled.
Use the same stratified inner tuning rule in both tests. Weight all rows
equally in the pooled scores. Do not assign treatment names to numeric codes.

Report root mean squared and mean absolute errors and the percent reduction
in mean squared error (MSE) from adding the extra input. Compare the linked
linear model to both linear and quadratic controls and the linked quadratic
to its matching control. Report paired 95% percentile intervals from 10,000
within-group resamples of whole assay clusters (seed 6732), holding fitted
predictions fixed. These intervals omit training uncertainty and do not treat
repeat splits as independent evidence.

Primary success requires lower MSE and mean absolute error with a positive
lower interval endpoint for linked linear over both controls in the 95-row
weight test. Apply the same descriptive rule to the reciprocal test. Report
sensitivity, quadratic comparisons and each group holdout separately. Require
positive MSE gains against both controls in all three group holdouts to call
the direction consistent across groups. Do not promote a subgroup or secondary
result to replace a failed primary comparison.
