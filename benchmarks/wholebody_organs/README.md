# OrganTwinBench v0.4.0 (`wholebody_organs`)

Layer 4 whole-body 10-organ physiology & aging benchmark suite (`L4_organ_systems`), as of 2026-12-21.
Expands BioTwinBench across **all 10 major human organ systems** coupled into a closed-loop RK4 whole-human simulator (`biotwinbench/simulators/human_body_engine.py`) alongside primary human GTEx v8 multi-organ donor transcriptomics and experimental human MaveDB deep mutational scans (`GCK`, `CYP2C9`, `RHO`).

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_organtwinbench_v04.py
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli grade wholebody_organs benchmarks/wholebody_organs/examples/gold.json
python3 -m biotwinbench.cli audit
```

## 12 Apex Tasks

1. **`org_01_neuro_real_gtex_cross_organ_aging_transfer`** (`ranking`, `tier: "apex"`, `human-observational-cohort`) — family `neuro_gtex_cross_organ_aging`.
2. **`org_02_immune_hsc_thymus_chip_clearance_tipping`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `immune_thymus_chip_tipping`.
3. **`org_03_metabolic_hepatic_real_mavedb_gck_cyp2c9_dms`** (`variant_scoring`, `tier: "apex"`, `cellular-model`) — family `metabolic_hepatic_mavedb_dms`.
4. **`org_04_renal_nephron_raas_epo_hypoperfusion_paradox`** (`ode_conservation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `renal_autoregulation_epo_paradox`.
5. **`org_05_pulmonary_aec2_telomere_ipf_gas_exchange`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `pulmonary_aec2_telomere_ipf`.
6. **`org_06_musculoskeletal_polg_sarcopenia_bone_mechanostat`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `msk_polg_mechanostat`.
7. **`org_07_gi_microbiome_barrier_lps_hepatic_axis`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `gi_barrier_kupffer_lps`.
8. **`org_08_integumentary_sensory_real_mavedb_rho_and_ecm`** (`variant_scoring`, `tier: "apex"`, `cellular-model`) — family `sensory_retinal_mavedb_rho`.
9. **`org_09_reproductive_real_gtex_ovary_follicle_hormone_cascade`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `reproductive_gtex_ovary_menopause_cascade`.
10. **`org_10_wholebody_10organ_cascade_paradox_raas_vs_ipf`** (`ode_conservation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `wholebody_10organ_raas_ipf_paradox`.
11. **`org_11_wholebody_senolytic_lsec_vs_immune_clearance_pareto`** (`ode_conservation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `wholebody_senolytic_lsec_pareto`.
12. **`org_12_wholebody_confounded_observational_geroprotector_audit`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`) — family `wholebody_observational_confounding_audit`.

Upstream cache SHA-256 digests and generated fixture checksums are recorded in [data/PROVENANCE.json](data/PROVENANCE.json).
