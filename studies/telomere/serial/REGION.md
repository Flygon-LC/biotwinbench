# External check of joint error recovery and an eight-channel forecast

The Lin table test missed specificity, and its calibration used the test population. In a separate human cohort use no test outcomes for centering, scale, slopes or penalty selection. This is a new comparison in previously explored CRELES data. Earlier work used the same geographic split for a different functional analysis and already found poor telomere prediction from broad panels. No blind collection or external registration.

## Observations

Require both visits 18–30 months apart, consistent sex, complete positive readings of all channels, and complete baseline age, sex, interview year and month, pressure medication status, DNA storage time, pilot and freshness flags. Keep all eligible Nicoya residents as the test region. Read only analysis fields. Use log T/S, log CRP, log HbA1c, log creatinine, BMI, grip in kg after subtracting the female adjustment, systolic and diastolic pressure. Use log scales only for the first four. Remove a training-only linear prediction of each baseline level and change using the baseline covariates (age and square, sex, year, seasonal sine and cosine, medication and three lab fields). Divide both residuals by training baseline residual SD. Do not include follow-up timing as a predictor. Score uncentered squared error in training units, weighting channels equally. Evaluate only returnees, with equal weight per person. This addresses measured changes including sampling and assay errors.

## Forecasts

Fit a linear update from baseline to residual change, with symmetric off-diagonal coefficients. Allow every diagonal and refit it for each configuration. Build the following comparisons from the start, later and change second moments alone. Use the noncentral version in the test region and separately verify it against actual per-person scores. No matching across files.

1. Own channel only.
2. The two blood pressures together. This is a positive comparison for related measurements. Their connection could reflect shared technique.
3. The pressure pair plus an undirected projection of the prior organ study, excluding lung. Use grip with HbA1c and CRP, systolic with creatinine and HbA1c, creatinine with CRP and HbA1c. Include BMI with HbA1c as a body-composition measure.
4. Add T/S with grip, CRP, HbA1c and creatinine. These links are hypotheses. Also test every four-neighbor assignment among the seven available channels with the same remaining graph. Rank assignments descriptively and do not select one based on results.
5. Use all pairs. Include unrestricted directional ridge and degree-two ridge baselines with the same measurements. For each method, tune the squared slope penalty independently on five development folds with preprocessing redone per fold. Use 0.0001 through 100 in powers of ten, minimizing mean loss in training units across the eight channels.

Score the T/S target separately using direct observations. Compare the proposed model with the refitted graph without T/S links, the full symmetric fit and the directional controls. Require a 2% improvement and positive paired lower bound against all four on both T/S and the joint outcome, plus first place among the assignments on T/S, to call the T/S link promising. Separate pressure comparisons from this test. Also report the joint error of the two pressures and the four lab channels. Include 5,000 paired resamples of test people, holding fits fixed, and a sensitivity to development sampling using 500 paired development and test resamples at the selected penalties. Report the impact of omitting each test person. These ranges ignore geographic clustering and repeated exploration. All tests are unranked and use no restricted data.
