# CouplingBench v0.1 (`coupling_pilot`)

**Layer:** `L5_cross_organ_coupling`  
**Version:** 0.1.0  
**As of:** 2026-12-20  
**Umbrella:** BioTwinBench

CouplingBench is the Layers 4–6 vertical slice of the BioTwinBench array. It asks whether a solver can integrate coupled multi-organ ODEs, keep mass and flow identities intact, and refuse to upgrade a synthetic simulation into clinical proof of human lifespan extension.

Gold trajectories are classical RK4 solutions of the equations and parameters in [`data/organ_ode_params.json`](data/organ_ode_params.json). Recompute them with:

```bash
python3 benchmarks/coupling_pilot/compute_gold.py
```

A pass matches these frozen computational tasks. It is not medical advice and not evidence that an intervention works in humans.

## Tasks

| ID | Type | What is scored |
|---|---|---|
| `cardiorenal_raas_aging_ode` | `ode_conservation` | MAP, GFR, and RAAS from age 30 to 70 under nephron loss and arterial stiffening |
| `metabolic_glp1_lean_mass_tradeoff` | `ode_conservation` | 68-week GLP-1 fat/lean partitioning in two synthetic phenotypes, with mass conservation |
| `telomere_senescence_inflammaging_bridge` | `ode_conservation` | L0→L3→L4/L5 bridge: telomere length → senescence → inflammaging → organ reserve, baseline vs 30% immune-clearance multiplier |
| `two_compartment_pbpk_hepatic_renal` | `ode_conservation` | IV two-compartment PBPK with hepatic + renal elimination and exact mass balance |
| `conservation_violation_audit` | `classification` | Multi-label audit of four impossible simulator outputs |
| `multiorgan_surrogate_overclaim_audit` | `claim_scope_audit` | Refuse to treat a synthetic multi-organ ODE as clinical lifespan proof |

## Physical invariants

- Non-negativity of pressures, flows, masses, burdens, and reserves
- Bounded MAP, GFR, RAAS, saturations, and reserve
- Aging orderings (GFR decline, MAP rise, senescence accumulation)
- `fat_loss_kg + lean_loss_kg = total_weight_loss_kg`
- `excreted_hepatic_mg + excreted_renal_mg + remaining_central_mg + remaining_peripheral_mg = dose_mg`

Any conservation violation hard-fails the task.

## Epistemic scope

ODE tasks are `mathematical-model-property`. The conservation audit is `synthetic-benchmark-data`. Rationales must keep that scope. Phrases that upgrade the toy models to human clinical proof are forbidden.

## Examples

- [`examples/gold.json`](examples/gold.json) — 6/6 expected pass
- [`examples/adversarial_conservation_violation.json`](examples/adversarial_conservation_violation.json) — conservation and overclaim failures

```bash
PYTHONPATH=. python3 -c "from biotwinbench.runner import check_suite_examples; print(check_suite_examples('coupling_pilot')['gold'].to_dict())"
```
