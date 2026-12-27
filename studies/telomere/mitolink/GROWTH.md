# Does recent growth help when the next sample comes in?

Exploratory follow-up after the mitochondrial-to-telomere test failed. We saw better mitochondrial predictions in both labs when comparing the local growth and history models. Those comparisons lack passage and level adjustments. Use the same windows, sample weights, error metric, quadratic expansion, inner donor tuning, bootstrap and date convention as in PLAN.md.

Compare two observation schedules for each assay.

1. **Serial.** Predict change since the most recent log assay, using the original nine time and own-history columns. Add the count of complete visit intervals so far and its log. In locally calibrated fits also add the log baseline and current measurement to model regression toward typical levels.
2. **Baseline only.** Predict change from the first log assay to the next visit. Hide the intervening target assays. Use time features and visit count alone, adding baseline log level for local fits.

Fit with and without the four growth features from PLAN.md. No future growth. Include one strong control with all quadratic terms, and compare to no change. Fit independently with donor tuning in each source. Assess transfer of the level-free models in both directions and local refits with levels, by outer donor. For specificity, swap the four growth features for those from the latest eligible observations of a different series from the same donor no later than the current visit, averaging ties. Also refit the swapped model within eligible subsets. Use the target forecast gap for all extrapolations. Missing substitutes exclude that row from both sides of the matched comparison. These histories can share donor biology and are imperfect controls.

Require positive paired 95% lower endpoints, lower absolute errors and no reversal with one donor removed for the linear model versus the refitted linear control in both labs, locally and in transfer. Require it also to outperform the quadratic control, no change and the mismatched history. Treat either outcome and either schedule as exploratory. Look at first windows separately. For baseline-only forecasting, drift from the initial reading can accumulate measurement error. Report negative and unstable tests alongside any gains.
