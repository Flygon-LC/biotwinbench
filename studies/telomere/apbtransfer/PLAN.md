# Can two DNA measurements predict an independent microscopy call?

This local design precedes model fitting and predictive scoring for this question. The publications, eligibility counts and class balances are known. The question arose after a related cell-line comparison, so the analysis is exploratory. There is no external registration.

## Populations and labels

Use [Wu et al.](https://doi.org/10.1038/s41467-025-67190-w), Table S2, in the order used by the [cell-line study](../heldpanel/PLAN.md). Apply its contamination, reference and noncancer exclusions first. Use column P, the directly reported ALT-associated PML body (APB) microscopy quadrant. Require a numeric APB index in O. Train on the 36 lines called Positive or Negative. Exclude ND, Dim and Infrequent. In separate sensitivity analyses assign all Dim and Infrequent observations to negative, then to positive. Do not use the panel's composite maintenance classification or select on telomerase activity. The published imaging panels were selected partly on C-circle results. Neither source is a random sample.

Test on [Pérot et al.](https://doi.org/10.1186/s12885-026-16151-7), supplementary Table S1, using the 62 of 98 primary leiomyosarcomas with observed column B APB+ or APB−. The workbook uses a plain hyphen. Ignore ND. Never use columns E or F, whose calls incorporate predictors. This compares different definitions of a microscopy signal. The cell-line call uses intensity and frequency. The tissue call uses counts of colocalized signals. The samples are separate, and tissue and cell-line selection differ.

## Predictions

Use continuous C-circle amount and telomeric DNA content (Wu I and W, Pérot C and D). The latter study's C-circle ratio uses the relative length measurement in its denominator. The two inputs can therefore share measurement error. Their absolute scales differ by study.

Within each eligible batch separately transform each column to (average ascending rank minus 0.5) divided by batch size. Ties receive the same value. This is a batch prediction using other tumors' measurements. No tumor labels enter prediction or calibration. As a sensitivity rank all 98 tumor measurements together and score only the same 62. Fit the published panel code's fixed linear logistic ridge separately for each input and for both, with training-only standardization, summed log loss, unit slope penalty and a free intercept. Also predict the training prevalence. Report the best constant using tumor prevalence only as a hindsight reference.

## Comparison and uncertainty

Report mean prediction, Brier error and AUC (half credit for ties). Compare both against each single input by Brier difference (single minus both), percent reduction relative to single and AUC difference (both minus single). For the primary comparison make 4,000 paired bootstrap draws with NumPy default_rng seed 18307. Sample lines and tumors separately with replacement, resample both features and label together, recompute both sets of ranks and refit all models. Keep Brier comparisons for single-class destination draws but skip AUC on those draws. Skip draws with one training class. Count omissions. Report central 95% percentile ranges. Sensitivities are point estimates.

Require more than 5% improvement in Brier against both singles, both lower paired bounds above zero and both AUC differences above zero to call the two inputs useful together here. Show failures. This does not establish a shared mechanism, validate the cell panel's separate C-circle forecast or support clinical decisions.
