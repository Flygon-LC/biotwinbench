# Post-scoring audit: division-kinematics accuracy and multiplicative bias cancellation

Local post-scoring diagnostic record, written after [the primary three-country evaluation](PLAN.md) returned `passes = false` (`usa_sturm = true`, `korea_prospective = false`, `two_country_known_divisions = true`). The primary failure in South Korea (`PMC4669191`) occurred specifically because undecelerated `sturm_linear_division` achieved `15.9%` lower donor-averaged `log(TL)` MSE (`0.02644`) than `hayflick_gated` (`0.03064`), even though zero-shot `hayflick_gated` beat `repeat_average` by `79.2%`, `repeat_last` by `61.6%`, `sturm_calendar_drift` by `16.3%`, and nearly matched locally trained 7-feature Korean ridge (`0.02958`). Meanwhile, `single_anchor_hayflick` (`0.01654`) outperformed locally trained Korean ridge by `44.1%`, while `known_division_gated` using true future Korean divisions scored `0.05293`.

This follow-up tests an explicit two-stage physical explanation without altering any primary result.

## 1 · Prospective cell-division forecast accuracy (`Delta D_hat` vs `Delta D_true`)

Evaluate how accurately `hayflick_gated` versus undecelerated `linear_gated` (`sturm_linear_division`) predicts future cumulative population doublings `Delta D_k = D_k - D_2` from the two-visit prefix `(t_1, D_1), (t_2, D_2)` and target calendar day `t_k`:
- **USA (`Sturm`, 10-line leave-one-line-out, 65 trajectories, 352 future points)**: trajectory-averaged division MSE, RMSE, mean signed bias (`Delta D_hat - Delta D_true`), and fraction of dividing `TERT-` trajectories improved.
- **South Korea (`PMC4669191`, zero-shot using Sturm's frozen `D_max`, 14 adult donors, 32 future points)**: donor-averaged division MSE, RMSE, mean signed bias, donor win count out of 14, and 5,000 paired two-study donor bootstrap intervals (seed `6411`). Also evaluate an **age-conditioned Hayflick ceiling** `D_max(age) = clip(a_0 + a_1 * age, 10.0, D_max)` fitted strictly on Sturm `TERT-` donor lines' maximum observed `PDL` versus donor age (`a_1 <= 0`, zero Korean outcomes used).

## 2 · Exact three-term error decomposition on `PMC4669191`

For any calendar-prospective model `y_hat_k = y_0 + beta_US * Delta D_hat_k` sharing the two-visit prefix anchor `y_0` with the true-division prediction `y_star_k = y_0 + beta_US * max(0, D_k - D_P3)`, the prediction residual splits identically as:

`y_hat_k - y_k = E_div,k + E_rate,k`

where `E_div,k = beta_US * (Delta D_hat_k - max(0, D_k - D_P3))` is the pure division-projection error and `E_rate,k = y_star_k - y_k` is the per-division rate-mismatch and anchor residual. Consequently, for every donor (and averaged across all 14 donors):

`MSE(y_hat) = MSE(E_div) + MSE(y_star) + 2 * Mean(E_div * E_rate)`

Compute all three terms exactly for `hayflick_gated`, `sturm_linear_division`, and age-conditioned `age_hayflick_gated` across the 14 Korean donors, verifying the algebraic identity to machine precision (`< 1e-15`). Compare the empirical per-division fractional telomere attrition rates `(log L_k - log L_1) / (D_k - D_1)` across all three countries (`Sturm` US fibroblasts, `PMC8035981` Czech dental-pulp MSCs, and `PMC4669191` Korean normoxic-cultured disc chondrocytes).

## 3 · Prefix anchor bias, empirical-Bayes prefix shrinkage, and Czech doubling-time slowdown

1. **Anchor & empirical-Bayes shrinkage diagnostic on `PMC4669191`**: explain why two-visit denoised anchoring (`y_0`) shifted forecasts upward by `0.5 * (y_1 + beta_US * (D_3 - D_1) - y_3)` when Korean `P1 -> P3` attrition (`~ -0.034 / PDL`) exceeded `beta_US` (`-0.0148 / PDL`), and evaluate a zero-calibration empirical-Bayes prefix rate update `beta_eb = min(0, (tau_pdl * beta_US + (y_2 - y_1)) / (tau_pdl + (D_2 - D_1)))` with fixed prior weight `tau_pdl = 20.0` divisions combined with `single_anchor` (`y_2`) on both `Sturm` donor holdouts and `PMC4669191` zero-shot forecasts.
2. **Czech mitotic slowdown check (`PMC8035981`, 10 lineages)**: compute Pearson correlation and 10,000-permutation two-sided tail probability (seed `6412`) between doubling-time slowdown `log(PDT_p7 / PDT_p2)` and physical telomere change `log(T/S_p7 / T/S_p2)` across the 10 lineages `Z01B–Z10B`.

Keep these diagnostics separate from `results.json` so the locked primary verdict (`passes = false`) remains prominent and unmodified.
