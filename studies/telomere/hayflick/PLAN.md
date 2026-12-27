# Pre-registered three-country test of a 2-parameter Hayflick-gated physical telomere simulator

Local pre-scoring decision record. After [our earlier three-laboratory study](../gate/README.md) found that the 140-CpG `DNAmTL` clock reversed direction on EPIC arrays while physical qPCR `log(T/S)` in Sturm et al. followed a Hayflick-decelerated, telomerase-gated division counter in an exploratory diagnostic, we identified two untouched open-access longitudinal physical-telomere cohorts from independent laboratories in South Korea (`PMC4669191`, 14 adult human chondrocyte donors measured in kilobases) and the Czech Republic (`PMC8035981`, 10 human dental-pulp stem-cell donor lineages measured by qPCR `T/S`). We verified file checksums, donor counts and visit headers before running any predictions, slopes or outcome comparisons on either external cohort.

## Biophysical equations and dimensionless log invariance

Any physical telomere readout proportional to mean tract length (`M(t) = kappa_lab * L(t)`) satisfies `log M(t) - log M(t_0) = log(L(t) / L(t_0))`, cancelling the laboratory scale `kappa_lab` without destination calibration. From Sturm et al. (`Figshare 18441998`) primary telomerase-negative (`g_tert = 0`) human fibroblast trajectories (`Cell_Line != "HEK293"`), estimate two physical constants on natural-log `Telomere_Length` (`log(T/S)`):

1. **Per-division fractional attrition `beta_div <= 0`**: ordinary least squares through the origin of within-trajectory change `log(L_k / L_1)` on elapsed cumulative divisions `D_k - D_1`, clipped to `(-inf, 0]`.
2. **Proliferative division ceiling `D_max > 0`**: the `95th` percentile of observed `Population_Doublings_DI` across training `g_tert = 0` observations.

Also estimate Sturm's pooled calendar-day slope `beta_cal <= 0` (on `t_k - t_1`) and passage slope `beta_pas <= 0` (on `p_k - p_1`) for zero-shot drift comparators.

Given a two-visit prefix `(t_1, D_1, L_1)` and `(t_2, D_2, L_2)` with `t_2 > t_1`:
- Observed prefix division velocity is `r_0 = 0` for contact-inhibited arrest, else `clip((D_2 - D_1) / (t_2 - t_1), 0, 2)` doublings/day.
- For `g_tert == 1`, replicative attrition is gated to zero (`eff_beta = 0`) and divisions proceed linearly (`r_0 * (t_k - t_2)`).
- For `g_tert == 0`, remaining division capacity is `D_rem = max(5.0, D_max - D_2)`, and projected calendar-prospective divisions saturate smoothly:
  `delta_D_hat(t_2 -> t_k) = D_rem * (1 - exp(-r_0 * (t_k - t_2) / D_rem))`.
- Using the symmetric two-visit prefix anchor `y_0 = 0.5 * ((log L_1 + eff_beta * max(0, D_2 - D_1)) + log L_2)` (applied identically to all two-visit drift comparators with their respective prefix step), forecast `y_hat_k = y_0 + eff_beta * delta_D_hat(t_2 -> t_k)`. Report single-visit `log L_2` anchoring (`single_anchor`) as sensitivity.

## Cohort 1 · USA development donor holdout (Sturm et al. 2022)

Include all trajectories grouped by `(Study_Part, Cell_Line, Replicate_Line, Treatment)` (excluding empty `Cell_Line` technical controls) with finite `Days_Grown`, `Passage`, `Population_Doublings_DI` and positive `Telomere_Length`, averaging same-day duplicates and requiring at least three distinct days (`10` cell lines: 9 primary fibroblast donors + `HEK293` with `g_tert = 1`). Hold out all trajectories of one `Cell_Line` per fold (`10` outer folds). Score trajectory-averaged and line-balanced `log(T/S)` MSE and MAE across all post-prefix visits (`k >= 3`) against `repeat_last`, `repeat_average`, `own_trend`, `calendar_drift`, `linear_gated` (no ceiling), `hayflick_ungated` (`g_tert = 0`), and 7-feature inner-CV `prospective_ridge` (`[log L_2, log(L_2/L_1), D_2, r_0, t_k - t_2, donor_age, female]`). Compute 5,000 whole-line bootstrap draws (seed `6401`) and all 10 single-line omissions.

## Cohort 2 · South Korea zero-shot calendar-prospective transfer (Lee et al. 2015, PMC4669191)

Parse `pone.0144177.s001.docx` (calendar `Days` and cumulative `cPDL` across `P1..P14`) and `pone.0144177.s002.docx` (physical `TL (Kb)` and relative telomerase activity `TA (RTA)` across `P1, P3, P5, P7, P9, P11`, taking the printed mean before parenthetical SD) for all `14` adult human nucleus pulposus chondrocyte donors (ages `32–72`, all `g_tert = 0` primary somatic donors). Use `P1` and `P3` as the observed prefix (`t_1, D_1, L_1` at `P1`; `t_2, D_2, L_2` at `P3`) and forecast all subsequent physical `log(TL)` measurements (`P5..P11`, `32` future readings across `14` donors) at their target calendar days `t_k` with **no future `cPDL` or passage count supplied** and **zero Korean outcomes used for fitting**.

Score donor-averaged MSE and MAE across the 14 donors. Compare zero-shot `hayflick_gated` against:
1. `repeat_last` (`log L_P3`),
2. `repeat_average` (`0.5 * (log L_P1 + log L_P3)`),
3. `own_trend` (extrapolating `(log L_P3 - log L_P1) / (t_P3 - t_P1)`),
4. `sturm_calendar_drift` (zero-shot Sturm `beta_cal` over `t_k - t_P3`),
5. `sturm_linear_division` (zero-shot Sturm `beta_div` with undecelerated `r_0 * (t_k - t_P3)`).

As secondary local-cohort benchmarks (which see 13 Korean donors' outcomes via leave-one-donor-out inner-CV ridge over `0.01, 0.1, 1, 10, 100`), evaluate 7-feature `local_prospective_ridge` and 8-feature `local_telomerase_ridge` (adding prefix mean `log(TA)` at `P1` and `P3`) to test whether zero-shot biophysical transfer is competitive with locally trained multivariable regression and whether measured somatic telomerase activity improves held-out donor forecasts. Compute 5,000 paired two-study donor bootstrap draws (seed `6402`, independently resampling Sturm training lines and the 14 Korean donors) and all single-donor training and test omissions.

## Cohort 3 · Two-country zero-shot division-state transfer (Korea PMC4669191 + Czech Republic PMC8035981)

Test Sturm's single frozen `beta_div` when elapsed cumulative divisions `delta_D` are observed across both external cohorts without destination calibration:
1. **Korea (`PMC4669191`, 14 chondrocyte donors, 32 future points)**: `y_0 + beta_div * max(0, D_k - D_P3)` versus `repeat_last`, `repeat_average`, and zero-shot `sturm_passage_drift` (`beta_pas * (p_k - 3)`).
2. **Czech Republic (`PMC8035981` Table 2, 10 human dental-pulp stem-cell lineages `Z01B–Z10B`, two visits `p2` and `p7`)**: from baseline `p2`, predict `log(T/S_p7) = log(T/S_p2) + beta_div * max(0, PD_p7 - PD_p2)` versus `repeat_p2` (`log(T/S_p2)`) and zero-shot `sturm_passage_drift` (`log(T/S_p2) + 5 * beta_pas`). Compute 5,000 paired two-study donor bootstrap draws (seed `6403`) and all single-donor training and test omissions.

## Primary pass criteria and boundaries

Declare `passes = true` only if all three pre-registered gates hold simultaneously:
1. **USA Sturm prospective holdout**: `hayflick_gated` achieves lower trajectory-averaged MSE and MAE than `repeat_last`, `repeat_average`, `own_trend`, `calendar_drift`, `linear_gated`, `hayflick_ungated` and 7-feature `prospective_ridge`, with positive gains under all 10 single-line omissions and positive 95% bootstrap lower bounds against `repeat_last`, `repeat_average`, `calendar_drift` and `linear_gated`.
2. **South Korea zero-shot prospective transfer**: `hayflick_gated` (seeing zero Korean outcomes) achieves lower donor-averaged MSE and MAE than `repeat_last`, `repeat_average`, `own_trend`, `sturm_calendar_drift` and `sturm_linear_division`, improves at least 10 of 14 donors over `repeat_average` and `sturm_calendar_drift`, maintains positive MSE gain under every Sturm training-line omission and every Korean test-donor omission, and has positive 95% paired two-study bootstrap lower bounds against `repeat_last`, `repeat_average` and `sturm_calendar_drift`.
3. **Two-country division-state transfer**: Sturm's frozen `beta_div` reduces donor-averaged MSE over persistence (`repeat_last` / `repeat_p2`) in both South Korea and the Czech Republic, remaining positive under every Sturm training-line omission in both cohorts.

Keep all negative or secondary findings visible (including whether local somatic telomerase activity helps in `PMC4669191` and whether any Czech donor exhibits apparent `T/S` lengthening). Bundle no individual donor records. Cultured primary cells from human donors do not establish in-vivo clinical aging reversal, telomerase-therapy safety or cancer-risk claims. Leave official BioTwinBench leaderboards unchanged.
