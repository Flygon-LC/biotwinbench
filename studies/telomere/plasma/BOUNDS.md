# How much of the link can we trust?

Exploratory after seeing the full and half-strength results for Belgium, RUNX1
and DC. The original criteria still apply to those studies. We observed that the
best weights in hindsight were around 0.85, 0.5 and 0.3 respectively. This explains
why a one-for-one departure can fail. For a new source identified later, lock this
test on the first independent usable cohort with continuous blood lengths in kb
and age. Keep all complete people, latest visit if repeated. Use the strongest
defensible family grouping. Use sex only where reported. No choice by scores.

Predict an age-specific lymphocyte length. Add 40% to 60% of the person's granulocyte
departure from its age expectation. Estimate both curves externally. Recalibrate
only a mean offset on the other blocks as in OFFSET. Take any convex mixture of the
four combinations of preparation and weight. Include the equal-preparation 50% rule.
Compute absolute and centered RMSE.

## Two bounds on the observed sample

* For each preparation, prediction error after calibration is e + w d, where e is
  the held-out age error and d is the change in prediction at full weight. Block
  calibration is a linear operator. The mean square is therefore A + B w + C w².
  Minimize this exactly on [0,1]. This best possible score uses the evaluation
  outcomes. It is a limit on this equation, never a deployable forecast.
* The largest error among all mixtures is attained at a corner, by convexity
  of squared error. Compare this worst case against **both** calibrated age fits
  and a flexible local age fit with unfair access to the outcomes. That fit
  minimizes squared error on the test people themselves over a continuous
  piecewise linear age curve with knots at 1, 5, 12, 18, 30, 45, 60 and 75, a
  free intercept and an additive sex term where available. It includes a straight
  line, either source's age trajectory up to any offset, and all common choices
  of coefficients in this basis. It need not beat a separate refit for each fold,
  trees, a different knot placement or an arbitrary function. Include the two
  calibrated age baselines separately. No assertion of out-of-sample error bounds.
* Bootstrap people or blocks 4,000 times in the target, with all copies excluded
  together in calibration. Refit the age oracle and re-evaluate the worst corner
  and strongest age comparator in each draw. Hold both source fits fixed here.
  Report 95% percentile ranges. These are descriptive and include the artificial
  advantage of fitting the comparator on a smaller effective sample. Require
  at least 5% gain with a positive lower limit on both metrics to favor the link.
  Compare to local linked ridge and transported calibrated free regression for
  context. A measurement finding alone gives no credit to a specific equation.

The interactive weight selector shows the observed errors. It does not fit a
patient, extrapolate a lifespan, or assign a cancer risk.
