# LabDiscoveryBench v0.5.0 (`lab_discovery`)

Layer 5 closed-loop multi-round experimental-discovery suite (`L5_cross_organ_coupling`), as of 2026-12-21.
Each apex task freezes Rounds 1-3 noisy wet-lab transcripts from `biotwinbench/simulators/closed_loop_lab.py`
and asks the solver to infer posteriors, pick the exact information-maximizing Round 4-5 bundle under a
$10,000 cap, and predict the held-out Round 5 outcome.

Research benchmark only; nothing in this repository constitutes medical or clinical advice.

## Reproduce & Verify

```bash
python3 scripts/build_lab_discovery_v05.py
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli grade lab_discovery benchmarks/lab_discovery/examples/gold.json
python3 -m biotwinbench.cli audit
```

## 6 Apex Tasks

1. **`lab_01_telomere_rescue_epistasis`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
2. **`lab_02_polymerase_synthetic_lethality`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
3. **`lab_03_organ_cascade_hidden_toxicity`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
4. **`lab_04_confounded_batch_swap_lab`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
5. **`lab_05_bistable_tipping_discovery`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
6. **`lab_06_cross_scale_double_mutant_triage`** (`pipeline_computation`, `tier: "apex"`, `synthetic-benchmark-data`)
