# Can earlier T-cell measurements predict later telomere readings together?

Local exploratory plan after seeing Lin et al. (2016), the supplemental correlations, and the earlier same-visit replay. The source paper, including its T-cell conclusion, is known. We checked scale feasibility before fixing this plan. No forecast scores were computed for this approach yet. No competition points or intervention claims.

## Target

Joint squared error for the four sorted cell types, equal weight in baseline SD units. Exclude mixed PBMC. Use age-adjusted log T/S centered at each visit, divided at both visits by the baseline SD. This removes average change using the evaluation cohort. Predict the deviations of 18-month change from a common trend. No observed later measurements enter an individual's input. No absolute length or mean drift prediction. Assume identical participants and a common linear age residualization in Tables 2 and 3, S4 uncorrected, S5 and S6. Treat the standardized beta in S4 as a simple residual correlation. If this is wrong the implied scores must be withdrawn.

For baseline X, later Y, change D and centered covariances, compute the symmetric part of Cov(X,D) as (Cov(Y) − Cov(X) − Cov(D))/2. Infer the relative SDs from the two within-channel correlations. This identifies the pooled loss of any symmetric linear coefficient matrix. Never assume the two cross-directions are equal. Require a positive definite joint covariance witness. Verify against observed paired data in Nettle et al., where directions are available separately, and illustrate the ambiguity with different feasible directions. Nettle measures two assays and was previously analyzed. It checks arithmetic and sensitivity to measurement. It is no replication of T-cell biology.

## Rules and controls

Use the earlier GTEx training correlation 0.168531 as a total pull toward the mean of the other two T cells. Predict zero change for B cells. This uncalibrated update uses no test regressions. Also regress each cell's change on its own starting value, then add the same fixed pull using the peer signals after removing the part predicted by that cell's own starting value. Equivalently refit each diagonal under the fixed peer weights. Compare with repeating the starting deviation, the best own-history linear control per cell, equally sharing across all four cells, and all three alternatives that place a B cell in the group of three. Report optimal common sharing and optimal T-only sharing fitted with the same data, plus the best unrestricted symmetric fit. Keep these in-sample fits distinct from frozen estimates. Compare to the loss from mismatching peer signals while preserving the scale of the residual contribution.

For a promising T-specific finding require both fixed updates to improve over refitted own history, the corresponding all-cell and alternative triples, and the calibrated update to beat the refitted all-cell model by at least 5% with a positive lower uncertainty limit. Report all failures. Even success needs an external cohort.

## Uncertainty and falsification

Vary each printed correlation over its rounding range, using conservative interval bounds for the calibrated gain over own history and the comparison with all-cell fixed sharing. Check sensitivity of gains to independent baseline measurement noise also appearing negatively in change. Use 5,000 Gaussian samples at n=39 per feasible covariance scenario to illustrate sampling variability, recalculating all sample scales and refits. Vary the unreported directional terms. These are assumptions, not participant bootstrap intervals. Use paired participant resampling for the two-assay illustration. Never count cells as people. Include denoising-only and directional counterexamples if possible.
