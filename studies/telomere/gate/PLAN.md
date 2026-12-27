# Does telomere attrition count mitotic divisions or calendar time, and does telomerase gate it across laboratories?

Local pre-scoring decision record. We inspected public sample metadata, trajectory lengths, probe coverage against the 140-CpG Lu et al. `DNAmTL` table, and published culture protocol descriptions before computing any `DNAmTL` scores or fitting any forecast models. No external registration. Prior TeloBench work evaluated four RNA panels on short-horizon qPCR T/S in seven untreated Sturm fibroblast lines; neither `DNAmTL` forecasting across arrested and metabolic regimes nor external transfer to `GSE268145` or `GSE227160` was previously tested.

## Biophysical state model

Model telomere-associated state `L` (in kilobases for `DNAmTL`) from a causal prefix ending at cutoff `t_2` using one physical parameter `beta_div <= 0` (change per cell division in telomerase-negative cells) and a binary telomerase gate `g_tert in {0, 1}` (`1` for `HEK293` and `hTERT`-transduced trajectories, `0` for primary telomerase-negative human fibroblasts and mesenchymal stem cells):

1. Estimate `beta_div` solely on training `g_tert == 0` trajectories by ordinary least squares through the origin of within-trajectory change `(L_k - L_1)` on elapsed cumulative divisions `(D_k - D_1)` across training observations, clipped to `(-inf, 0]`.
2. Given a two-observation prefix `(L_1, L_2)` with predicted prefix drift `delta_12`, form the denoised cutoff state `L_0 = 0.5 * ((L_1 + delta_12) + L_2)`. Use the exact same two-point anchor formula for every drift comparator (`gated_division`, `ungated_division`, `calendar_drift`, `passage_drift`) so comparisons isolate the future clock. Also report `L_2`-anchored (`single_anchor`) forecasts as a sensitivity check.
3. Predict future state `L_hat_k = L_0 + beta_div * (1 - g_tert) * delta_D_hat(2 -> k)`.

## Test 1 · Prospective donor-holdout forecasting in Sturm et al. (2022)

From `Lifespan_Study_Data.csv` (`Figshare 18441998`), group longitudinal records by `(Study_Part, Cell_Line, Replicate_Line, Treatment)`, excluding empty `Cell_Line` control rows. Average technical duplicates sharing the exact same `Days_Grown`, requiring finite `Days_Grown`, `Passage`, `Population_Doublings_DI`, `DNAmTL`, `PCDNAmTL` and positive `Telomere_Length`. Keep trajectories with at least three distinct timepoints (`65` trajectories across `10` cell lines, `351` post-prefix observations).

Hold out all trajectories of one `Cell_Line` at a time (`10` outer folds). At cutoff visit 2, do **not** read future `Population_Doublings_DI`. Project future divisions strictly from prefix data: set projected division rate `r_hat = 0` for `Contact_Inhibition_21` and `Contact_Inhibition_3`; otherwise `r_hat = clip((D_2 - D_1) / (t_2 - t_1), 0, 2)` doublings per day, and `delta_D_hat = r_hat * (t_k - t_2)`. Report known elapsed divisions `D_k - D_2` only as a separate state-equation diagnostic.

Primary metric is trajectory-averaged `DNAmTL` MSE (mean squared error within each trajectory, then averaged equally across all 65 trajectories; also report equal-line-weighted MSE across the 10 lines and pooled observation MSE). Compare `gated_division` against:
- `repeat_last` (`L_2`), `repeat_average` (`0.5 * (L_1 + L_2)`), and `own_trend` (extrapolating prefix slope `(L_2 - L_1) / (t_2 - t_1)`),
- `calendar_drift` (training OLS rate per elapsed day `t_k - t_2`),
- `passage_drift` (training OLS rate per elapsed passage `p_k - p_2`),
- `ungated_division` (`g_tert` forced to `0` for all lines),
- `statistical_ridge` (inner leave-one-line-out ridge over penalties `0.01, 0.1, 1, 10, 100` predicting `L_k - L_2` from standardized `[L_2, L_2 - L_1, t_k - t_2, p_k - p_2, donor_age, female_indicator]`, replacing missing `HEK293` donor age by training mean).

Repeat the exact same prospective comparison on `PCDNAmTL` and `log(Telomere_Length)` (qPCR T/S), and report subset breakdowns on quiescent/arrested (`Contact_Inhibition*`), telomerase-positive (`HEK293`), and actively dividing `TERT-` trajectories. Compute 5,000 whole-line bootstrap draws (seed `6301`, resampling the 10 cell lines with replacement) and all 10 single-line omissions.

## Test 2 · Zero-shot cross-laboratory transfer to GSE268145 (`hTERT` vs primary trajectories)

Compute `DNAmTL` from the pinned Lu et al. 140-CpG weights on `GSE268145_PCN_BetaMatrix2_DNAm.csv.gz` (`101 / 140` probes present, absolute weight share `c_268 = 0.8316`). Group the 64 trajectory-labeled `BJ-CRL-2522` profiles into the four serial trajectories (`Primary_A`, `Primary_B`, `hTERT_A`, `hTERT_B`), averaging replicates at identical `PDL` and ordering by `PDL` (`DeepSen_PDL_104` has no `A/B` label and is evaluated separately as an extreme-horizon sensitivity check). Use the first two `PDL` levels of each trajectory as the prefix and forecast all remaining future stages (`PDL > 4`).

Freeze `beta_div` from all Sturm `TERT-` trajectories, scaled solely by the deterministic probe-weight coverage `c_268` (with unscaled `c = 1.0` reported as sensitivity). Use no `GSE268145` outcomes for fitting or calibration. Compare `gated_division` against `repeat_last`, `repeat_average`, `own_trend`, `ungated_division` (`g_tert = 0`), and `unconditional_drift` (Sturm division rate pooled across all 10 lines with `g_tert = 0`). Score trajectory-averaged MSE across the four trajectories, test all `C(4, 2) = 6` assignments of the two `hTERT` gates, all 9 single-Sturm-donor training omissions, and 5,000 paired bootstrap draws (seed `6302`, resampling Sturm training lines and `GSE268145` post-prefix stages).

## Test 3 · Zero-shot multi-donor, multi-tissue senescence specificity in GSE227160

Compute `DNAmTL` from all `140 / 140` Lu et al. probes (`c_227 = 1.0`) in `GSE227160_series_matrix.txt.gz` across all `6` human donors (`DSF2`, `DSF3`, `hBM_MSC1`, `hBM_MSC2`, `hAd_MSC1`, `hAd_MSC2`). Average technical replicates within each `(donor, condition)` (`Young`, `Middle_passaged`, `RS`, `IRR_SIPS`, `Dox_SIPS`). Anchor at each donor's `Young` reading (`L_Young`) and apply the frozen Sturm `beta_div` to the published protocol doublings from Section 2.3 of `PMC10047656` (`RS`: `65, 35, 45` doublings for `DSF`, `hBM-MSC`, `hAd-MSC`; `Middle_passaged`: half of `RS`, `32.5, 17.5, 22.5`; acute `IRR_SIPS` and `Dox_SIPS`: `0`, with `2` doublings checked as sensitivity for post-exposure subculturing).

Score donor-averaged MSE across the four non-baseline conditions per donor (`24` donor-condition pairs). Compare `gated_division` against `repeat_young` (zero change), `generic_senescence` (assigning full `RS` attrition to all three senescent states `RS`, `IRR_SIPS`, `Dox_SIPS` and half to `Middle_passaged`), and `uniform_shift` (assigning the average Sturm shift equally to all four states). Compute 5,000 within-donor condition-permutation draws (seed `6303`), 5,000 paired donor bootstrap draws (seed `6304`, resampling Sturm training donors and `GSE227160` test donors independently), and all single-donor training and test omissions.

## Success criteria and boundaries

Require all three studies to pass before claiming a validated cross-laboratory mechanistic forecast gain:
1. **Sturm prospective donor holdout**: `gated_division` beats `repeat_last`, `repeat_average`, `calendar_drift`, `passage_drift`, `ungated_division` and `statistical_ridge` on trajectory-averaged `DNAmTL` MSE and MAE, with positive 95% paired bootstrap lower bounds against `repeat_average`, `calendar_drift` and `statistical_ridge`, and positive MSE gain under all 10 single-line omissions.
2. **GSE268145 zero-shot transfer**: `gated_division` achieves at least 25% lower trajectory-averaged MSE than `repeat_last`, `repeat_average`, `ungated_division` and `unconditional_drift`, ranks uniquely `#1` of the 6 `hTERT` gate assignments, and stays positive under every Sturm donor omission and 95% paired bootstrap lower bound.
3. **GSE227160 zero-shot multi-tissue specificity**: `gated_division` achieves lower donor-averaged MSE and MAE than `repeat_young`, `generic_senescence` and `uniform_shift`, improves all 6 human donors (`3` cell types), has permutation tail `< 0.01`, and keeps positive 95% paired bootstrap lower bounds against both `repeat_young` and `generic_senescence`.

Keep all negative or discordant assay results (including noisy qPCR `T/S` if weaker). Distribute no individual donor rows or beta slices. These cultured-cell experiments do not establish in-vivo human aging interventions, clinical telomerase safety or cancer risk. Leave official BioTwinBench leaderboards unchanged.
