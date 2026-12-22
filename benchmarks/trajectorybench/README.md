# TrajectoryBench v0.12.2 (`trajectorybench`)

Layer 5 cross-organ longitudinal state-transition benchmark suite (`L5_cross_organ_coupling`), as of 2026-12-21.

Fulfills `spec/registry.json`'s `trajectorybench` contract (`S_t_plus_dt`, `intervention_response`, `calibration_brier`, `transition_error`) across 6 `tier: "apex"` tasks combining:
- **Primary U.S. CDC NHANES 2011–2012 & Disjoint 2015–2016 Multi-Organ Transitions** (`traj_01` 4-organ sub-clock cross-cycle risk transfer with Cholesky covariance-preserving DP perturbation and strict `0/180` participant overlap with `clin_01` and `clin_08`; `traj_02` quasi-longitudinal birth-cohort biological aging slope vs inter-cycle NIST QC drift and 4-year NCHS selective-mortality bias).
- **Coupled Multi-Organ Digital-Twin Filtering, N-of-1 Hysteresis, Lead-Lag Cascades & Markov Calibration** (`traj_03` Kalman filtering of missing renal/pulmonary clinic visits; `traj_04` N-of-1 delayed-start hysteresis, withdrawal rebound, and age-62 regimen switch with conserved competing COD partition; `traj_05` 60-patient 6-organ cross-lagged pacemaker inference and 8-year failure forecast; `traj_06` inhomogeneous 4-state Markov transition MLE with row-stochastic conservation, Brier score, and 5-bin ECE).

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_trajectorybench_v0122.py
python3 -m biotwinbench.cli grade trajectorybench benchmarks/trajectorybench/examples/gold.json
python3 -m biotwinbench.cli grade trajectorybench benchmarks/trajectorybench/examples/adversarial_overclaim.json
```

## 6 Apex Tasks

1. **`traj_01_real_nhanes_organ_clock_divergence_transition`** (`variant_scoring`, `tier: "apex"`, `human-observational-cohort`) — family `nhanes_organ_subclock_cross_cycle_transfer`.
2. **`traj_02_real_nhanes_multi_cycle_age_slope_drift`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `nhanes_quasi_longitudinal_drift_and_survivor_bias`.
3. **`traj_03_irregular_kalman_multiorgan_state_filtering`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `irregular_missing_organ_kalman_state_filtering`.
4. **`traj_04_nof1_intervention_switching_counterfactual`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `nof1_crossover_hysteresis_and_regimen_switching`.
5. **`traj_05_lead_lag_organ_cascade_pacemaker_inference`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `cross_lagged_granger_organ_pacemaker_inference`.
6. **`traj_06_calibrated_multistate_transition_brier_audit`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `inhomogeneous_multistate_markov_brier_calibration`.

Upstream CDC NHANES SHA-256 checksums, zero-overlap guarantees, and generated fixture digests are recorded in [data/PROVENANCE.json](data/PROVENANCE.json).
