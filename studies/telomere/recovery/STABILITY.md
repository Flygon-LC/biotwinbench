# Post-score check of the overhang model

The liver quadratic model had exploding error when moved across procedures. A training residual SD for total length fell as low as 0.00463 while its test RMSE was 1.66. Dividing by that scale makes the link unreliable. Keep the original results. Before recomputing, specify this repair.

Replace both residual SDs with root mean squared errors from the inner leave-one-out predictions at the selected penalty. This uses the same training donors for tuning and scale estimation. Keep conditional means unchanged. Test against the original rule and the original baseline in both tissues and both split schemes.

As a lower-complexity alternative, transfer the partial coefficient in its original setting with age as the only adjustment and training-only linear calibration. Compare with age alone, and least squares with age and total length. Also score simple regression using only total length. No model selection across these checks. None of these post-score results can change the original gates.
