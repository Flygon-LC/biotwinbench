# BioTwinBench-Hard v0.1 (`hard_frontier`)

**Layer:** `L5_cross_organ_coupling` (Cross-Scale Frontier Stress Test)  
**Version:** 0.1.0  
**As of:** 2026-12-20

Constructed directly in response to blind 5-model red-teaming on BioTwinBench Core v0.1 (where non-refused agentic Python models scored 96–100% on explicit-formula tasks). Every task in `hard_frontier` removes explicit shortcuts and tests genuine frontier capabilities:

1. **`hard_h1_blind_sequence_motif_mutagenesis`** — Blind 60-aa domain sequences (zero gene names) testing Exo I/III, Pol-B palm `YGDTDS`, RT `VVDD`, and OB-fold TEL-patch motif diagnosis.
2. **`hard_h2_simpsons_paradox_ltl_confounding`** — Leukocyte telomere cohort with cell-composition Simpson's paradox reversing the naive drug effect (`+402 bp` → `-219 bp`).
3. **`hard_h3_inverse_ode_senescence_extrapolation`** — Nonlinear inverse parameter inference of hidden `(eta, beta, kappa)` from noisy age observations + out-of-sample forecast.
4. **`hard_h4_mtdna_absolute_wt_copy_trap`** — Single-fiber mtDNA dataset where relative `% heteroplasmy` fails (`AUROC 0.62`) while absolute WT copy number solves biochemical deficiency (`AUROC 1.00`).
5. **`hard_h5_reciprocal_sign_epistasis_design`** — 4-mutation polymerase DMS landscape with strong reciprocal sign epistasis (`eps_AB = +1.35`) and speed-constrained held-out triple optimization.
6. **`hard_h6_nonlinear_mm_pbpk_extrapolation`** — Inverse estimation of hidden saturable Michaelis-Menten hepatic + renal clearance from two doses and extrapolation to an unseen super-proportional 200 mg dose.
7. **`hard_h7_immortal_time_bias_longevity_cohort`** — Observational cohort where immortal time bias creates an illusory 36% mortality reduction (`IRR 0.64`) that reverses (`IRR 1.84`) upon proper person-time reallocation.
8. **`hard_h8_benjamini_hochberg_fdr_multiplicity`** — 18-biomarker post-hoc aging reanalysis where 2 raw `p < 0.05` hits vanish completely under Benjamini-Hochberg FDR (`min q = 0.252`).
9. **`hard_h9_multiorgan_causal_phase_lag_diagnosis`** — Temporal lead-lag isolation of primary initiating organ failure across 4 multi-organ cascades.
10. **`hard_h10_constrained_multiorgan_pareto_control`** — Constrained continuous intervention optimization where oncogenic hazard binds at the boundary (`u_tert = 0.50`) while senolytic efficacy hits an interior optimum (`u_sen = 0.6221`) strictly inside liver and platelet safety floors.
