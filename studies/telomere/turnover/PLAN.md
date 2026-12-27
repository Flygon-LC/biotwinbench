# Can one white-cell change predict another?

Retrospective local decision record before cross-cell scores. We know the
papers' findings, chart layouts, sample counts, marginal axes and the numbers of
candidate chart assignments for the surgery study. Earlier TeloBench tests showed
stronger matching of levels than evidence of the correct response magnitude.
No remote registration or unseen recruitment. All work is outside the leaderboard.

## Paired changes

[Rolles et al., Fig. 2](https://doi.org/10.1038/s41598-022-27196-6). The panels
give changes in age-adjusted telomere length in lymphocytes (35) and granulocytes
(32) over the same observation interval, in kb. The horizontal axis is preoperative
BMI in both. Use every injective allocation from the 32 to the 35 marks whose
plotted horizontal values differ by at most 0.05 BMI units. This is over three
times the largest discrepancy needed for an assignment. Repeat at 0.10, 0.20 and
0.30. At 0.50 report the fixed rule's error against a zero-change prediction.
No record linkage outside the paper or choice of an assignment by the vertical
outcomes. Return only aggregates. If a common cohort or axis is unsupported,
do not claim cross-person accuracy.

Can a shared change explain individual differences? Predict the lymphocyte
change from the granulocyte change measured over the SAME interval. Use a
unit slope plus a free intercept and a centered linear and quadratic baseline
BMI effect (BMI from the granulocyte chart). Refit both with and without the
granulocyte term. Hold out each person and also leave out the entire connected
component of horizontally compatible marks. Compare against zero change,
refitted mean change, refitted linear and quadratic BMI, a flexible BMI-only
linear spline with knots 40, 50, 60, 70 and standardized ridge penalty 1, and
the best quadratic BMI fit with access to the evaluation answers. Include
copying the other change, using half strength plus the same controls, and
learning the slope by ordinary regression on training people. No claim of
mechanism if the free regression works as well. Check sign reversal, and the
effect of exchanging cell changes between adjacent baseline BMI neighbors.
Compare against 4,999 random reassignments plus the original, refitting each.
This checks matching, not causal exchangeability.

For a measurement win require at least 5% lower RMSE at every primary assignment
than all BMI-only, zero and mean controls including the in-sample quadratic,
positive gain on every one-person deletion with refitting and the block check,
positive lower 95% paired bootstrap limit vs the refitted quadratic, and at most
5% matching or better random reassignments. Refit both models in 4,000 paired
resamples keeping copies together. For a specific model win additionally require
the same 5% margin, bootstrap and deletion checks over the learned slope. The
absolute gain vs zero and vs the best in-sample quadratic must remain positive
at 0.20. Report the full range of scores and confidence limits. Bootstrap
uncertainty is conditional on the figures, not a guarantee about missing data.
Check vertical readout error by bounding perturbations of ±0.01 kb in each
reading. A useful same-interval comparison does not establish a future prediction.

## Independent time test

[Alter et al., Fig. 3](https://haematologica.org/article/view/6236). Use the
first and last displayed lymphocyte and granulocyte lengths of every unambiguous
DC trajectory. If the chart supports them, use the five family groups as holdouts.
Separate (i) contemporaneous raw changes and (ii) prediction of later lymphocyte
length from measurements available only at the start. Use the shared change rule
with intercept alone for (i). Also apply a slope learned without an intercept on
the surgery study to the independent changes, with no recalibration. Different
age correction, clinical settings and assay procedures limit transport.

For (ii), use first lymphocyte length plus the mean change in other families.
Compare to persistence and separately refitted standardized ridge (sum loss,
penalty 1) on initial lymphocytes, then add initial granulocytes and refit.
No visit-two input or change-derived grouping. Require 5% lower RMSE vs all
controls, every family omission favorable, and positive lower 95% limit in
4,000 paired family resamples with three or more represented families. Include
chart sensitivity. If ambiguous or tiny, mark descriptive. No causal interpretation.

Other literature leads, including two CD14 subsets in a study of distress, are
separate sensitivity checks. No secondary comparison rescues these decisions.
