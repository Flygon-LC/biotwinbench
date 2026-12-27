# A second, disjoint question

Local follow-up plan dated 2026-12-25 after the accessible pair failed. The results of that attempt influenced this question. Keep the first split and fit pool. The second test uses only test donors who contributed **zero** targets to the first evaluation. We inspected coverage and the published GTEx correlations before writing this plan. These are separate people from the same study, not a replication cohort.

Mask each of the same five internal measurements in turn. Require two or more other internal tissues on different containers from the target and each other. In a container collision use the first eligible source in the original target order. This is interpolation among tissues, with one mask at a time. In particular this is not a whole-person forecast from accessible samples.

Fit the original nuisance model. Estimate one common within-person correlation from standardized pairs in the training set on distinct containers, giving donors equal mass. Use the linear prediction of one tissue from k others under an exchangeable correlation model, multiplying the sum by rho / (1 + (k - 1) rho), with rho limited to [0, 0.95]. Contrast this prediction with the following controls.

* Calibrated demographic and container estimates alone.
* A single available source chosen by highest signed training correlation to that target, with slope and intercept refitted from training pairs.
* Separate multivariable ridge models per target using all available source residuals (mean imputation at zero), presence flags and an intercept. Include a nonlinear alternative with residual squares and pairwise products. Select penalties with training donor folds as in the first test.
* A control with only the presence flags to check sampling effects.

Report the original normalized score and paired donor resampling. Require at least 5% lower normalized MSE with a positive lower bound against nuisance, positive lower bounds against presence and the single-source fit, and improvement over nuisance in four tissues to claim useful multi-tissue reconstruction here. Require positive lower bounds against both joint regressions for a model advantage. Check no container correction, one target omitted at a time, and same-container source substitution among the second test donors (any donor with that source on that plate). Integrate the expected squared error over independent replacements. No claim about mechanism follows from a pass.
