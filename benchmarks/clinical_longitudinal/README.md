# ClinicalTwinBench v0.5.0 (`clinical_longitudinal`)

Layer 5 longitudinal human clinical & 4-scale cross-modal coupling benchmark suite (`L5_cross_organ_coupling`), as of 2026-12-21.

Combines:
1. **Primary U.S. CDC NHANES 2011–2012 & 2015–2016 Multi-Organ Clinical Cohorts + 2019 NCHS Linked Mortality** (`clin_01` cross-cycle age/sex-matched mortality transfer with privacy-preserving clinical-analyzer perturbation and strict participant disjointness from `clin_08`, `clin_02` Aalen–Johansen competing-risks organ mortality, `clin_08` hs-CRP confounding & acute-phase causal-surrogate audit).
2. **4-Scale Cross-Modal Atomic → Kinetic → Tissue → Organ Digital Twin Cascades** (`clin_06` rotated `9B8T`/`4ZTZ` polymerase 3D + held-out kinetic calibration + GTEx v8 → 30-year organ failure; `clin_07` rotated `7BG9`/`5H65` telomerase/shelterin 3D + 92-end attrition → 10-organ digital twin & oncogenic ceiling).
3. **Experimental Wet-Lab, Catheter/Sensor & Informative Covariate-Dependent Dropout Clinical QC Traps** (`clin_03` GTEx sex/organ swaps & 50/50 mixtures; `clin_04` 60-month renal trial informative covariate-dependent sequential MAR dropout vs sequential IPCW; `clin_05` 200-Hz 3-element Windkessel waveform & Seahorse XF OCR hardware artifact rejection).

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_clinical_longitudinal_v05.py
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli grade clinical_longitudinal benchmarks/clinical_longitudinal/examples/gold.json
python3 -m biotwinbench.cli grade clinical_longitudinal benchmarks/clinical_longitudinal/examples/adversarial_overclaim.json
python3 -m biotwinbench.cli audit
python3 -m unittest discover -s tests -v
```

## 8 Apex Tasks

1. **`clin_01_real_nhanes_multiorgan_mortality_transfer`** (`variant_scoring`, `tier: "apex"`, `human-observational-cohort`) — family `nhanes_cross_cycle_multiorgan_mortality`.
2. **`clin_02_real_nhanes_competing_risks_organ_mortality`** (`pipeline_computation`, `tier: "apex"`, `human-observational-cohort`) — family `nhanes_aalen_johansen_competing_risks`.
3. **`clin_03_messy_gtex_sample_swap_and_sex_qc_trap`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `gtex_wetlab_sample_swap_and_mixture_qc`.
4. **`clin_04_mnar_censored_longitudinal_egfr_dropout_trap`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `longitudinal_informative_dropout_ipcw`.
5. **`clin_05_corrupted_waveform_windkessel_seahorse_qc`** (`ode_conservation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `physiological_waveform_and_seahorse_artifact_qc`.
6. **`clin_06_crossmodal_pdb_kinetics_to_crypt_organ_cascade`** (`ode_conservation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `crossmodal_3d_polymerase_gtex_organ_cascade`.
7. **`clin_07_crossmodal_telomere_3d_to_10organ_patient_twin`** (`ode_conservation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `crossmodal_telomere_3d_to_10organ_twin`.
8. **`clin_08_real_nhanes_biomarker_proxy_vs_causal_audit`** (`pipeline_computation`, `tier: "apex"`, `predictive-not-surrogate`) — family `nhanes_hscrp_confounding_and_surrogate_audit`.

Primary CDC NHANES, GTEx v8, and RCSB PDB SHA-256 digests and generated fixture checksums are recorded in [data/PROVENANCE.json](data/PROVENANCE.json).
