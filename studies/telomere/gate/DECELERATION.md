# Two post-scoring diagnostics: 140-CpG DNAmTL decoupling and Hayflick division deceleration

Written after scoring [the primary plan](PLAN.md), where all three 140-CpG `DNAmTL` gates failed (`passes = false`). Inspecting the archived scores revealed two distinct phenomena that this follow-up separates and quantifies without altering the negative primary verdict:

1. **Assay decoupling of 140-CpG `DNAmTL` on EPIC arrays.** In `GSE268145`, `DNAmTL` *increased* with cumulative divisions in both primary `TERT-` trajectories while remaining nearly flat in `hTERT+`, putting the true telomerase gate assignment last (`6th of 6`). In `GSE227160`, `DNAmTL` dropped less at replicative senescence (`-0.044 kb`) than at middle passage (`-0.183 kb`) or zero-division doxorubicin senescence (`-0.094 kb`). In Sturm, `DNAmTL` had zero pooled calendar slope while `PCDNAmTL` (`-0.0091 kb/division`) and physical qPCR `log(T/S)` (`-0.0150 / division`) declined consistently.
2. **Future-passage leakage vs Hayflick proliferative deceleration.** In Test 1, `passage_drift` and `statistical_ridge` received future `Passage_k - Passage_2` (which only increments when cultures reach confluence and stops incrementing as division slows), whereas `gated_division` received only elapsed calendar days `t_k - t_2` and extrapolated the early young division rate `r_hat` linearly without a proliferative ceiling. Meanwhile, supplying actual elapsed divisions (`known_division_diagnostic`) achieved lower trajectory MSE than every comparator—including 6-feature `statistical_ridge`—on both `PCDNAmTL` (`0.00433` vs `0.00662`) and physical `log(T/S)` (`0.06314` vs `0.09881`).

## Diagnostic 1 · Strictly calendar-prospective Hayflick-gated simulator (no future passages or divisions)

At cutoff visit 2, only prefix measurements `(t_1, p_1, D_1, L_1)`, `(t_2, p_2, D_2, L_2)` and the target calendar day `t_k` are observable (`Passage_k` and `D_k` are future outcomes of cell proliferation). For training `TERT-` trajectories, estimate the proliferative ceiling `D_max` as the `95th` percentile of observed `Population_Doublings_DI` in the training folds (no test-donor data). For a held-out trajectory:

- If `g_tert == 1`: telomerase prevents replicative exhaustion, so `delta_D_hayflick = r_hat * (t_k - t_2)` and `eff_rate = 0`.
- If `g_tert == 0` and arrested (`Contact_Inhibition*`): `delta_D_hayflick = 0`.
- If `g_tert == 0` and dividing: let remaining division capacity be `D_rem = max(5.0, D_max - D_2)`. Project saturating divisions:
  `delta_D_hayflick(2 -> k) = D_rem * (1 - exp(-r_hat * (t_k - t_2) / D_rem))`
  so initial velocity at `t_2` equals `r_hat` and cumulative divisions asymptote smoothly to `D_2 + D_rem`.

Compare `hayflick_gated` on `log(Telomere_Length)` (`log_ts`), `PCDNAmTL` and `DNAmTL` across the 10 Sturm leave-one-line-out folds against all **strictly calendar-prospective** comparators (using no future `Passage_k` or `D_k`):
1. `repeat_last` (`L_2`),
2. `repeat_average` (`0.5 * (L_1 + L_2)`),
3. `calendar_drift` (training rate per day `t_k - t_2`),
4. `linear_gated` (the undecelerated `gated_division` forecast from `PLAN.md`),
5. `hayflick_ungated` (Hayflick division projection with `g_tert` forced to `0`),
6. `prospective_ridge` (inner leave-one-line-out ridge over `0.01, 0.1, 1, 10, 100` predicting `L_k - L_2` from standardized `[L_2, L_2 - L_1, D_2, r_hat, t_k - t_2, donor_age, female_indicator]` — replacing future `p_k - p_2` with prefix state `D_2` and `r_hat`).

Compute 5,000 whole-line bootstrap draws (seed `6305`) and all 10 single-line omissions on trajectory-averaged MSE and donor-balanced (`line_mse`) MSE.

## Diagnostic 2 · Fair state-equation comparison when future step counters are observed

Compare the 1-parameter `known_division_gated` state equation (`L_0 + beta_div * (1 - g_tert) * max(0, D_k - D_2)`) directly against the step-informed models (`passage_drift` using `p_k - p_2`, `known_division_ungated`, and 6-feature `statistical_ridge` using both `t_k - t_2` and `p_k - p_2`) across `log_ts`, `PCDNAmTL` and `DNAmTL`, with 5,000 whole-line bootstrap draws (seed `6306`) and all 10 single-line omissions.

## Diagnostic 3 · Quantitative three-lab audit of 140-CpG `DNAmTL` directionality

Summarize OLS per-division slopes and correlation signs across all three cohorts (`Sturm` 57 dividing `TERT-` trajectories comparing `DNAmTL`, `PCDNAmTL` and `log_ts`; `GSE268145` four trajectories; `GSE227160` six donors comparing `RS` minus `Young` against `Dox_SIPS`/`IRR_SIPS` minus `Young`) so researchers can inspect where 140-CpG `DNAmTL` diverges from physical telomere attrition. Release aggregate figures only.
