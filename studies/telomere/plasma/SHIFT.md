# Can a healthy reference predict lengths far from its average?

Secondary analysis, fixed before scoring the child data. The preceding plasma plan
is unchanged. The reference has appeared in earlier TeloBench experiments and we know
the published finding of unusually short telomeres. This is an extrapolation test.

Train separately on each [Aubert reference sheet](https://doi.org/10.1371/journal.pgen.1002696)
with complete age, sex, granulocyte and lymphocyte readings, all ages. In each, fit a
linear mean trajectory per cell type with an intercept, female indicator and age
slopes changing at ages 1 and 18. Assume a common shift in kb from these paths. Predict
lymphocyte length by adding an individual's granulocyte departure to the expected
lymphocyte length. The shared shift could reflect inheritance, turnover, or assay
bias. It simplifies to predicting the difference between the two readings from age
and sex. The mathematical equivalence rules out a unique mechanistic interpretation.

Test on all 12 DC children without adapting to their measured outcomes. Compare to
age and sex alone, a direct copy of the granulocyte reading, a learned mean gap,
ordinary regression with freely estimated granulocyte coefficient, and ridge
on standardized predictors with penalty 1. Fit regression controls using the same
age and sex basis. Repeat with only under-18 reference samples. Score both RMSE and
the SD of errors (centered RMSE), each in kb. Report bias (predicted minus observed)
and resample reference and test people independently with 4,000 paired refits.
Report losses after removing any one test person. Compare the real matching to
all within-first-gene reassignments of granulocytes with the models held fixed.

To count as a meaningful gain require 5% lower RMSE and centered RMSE than **each**
control with positive lower 95% bootstrap bounds in both all-age fits, positive
gains under individual deletions and fewer than 5% ties or wins under reassignment
on raw RMSE. The two fits use the same children. They do not constitute independent
replications. This is a same-visit prediction, not an aging rate.
