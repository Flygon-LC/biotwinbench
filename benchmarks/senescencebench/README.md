# SenescenceBench v0.1 (`senescencebench`)

**Layer:** `L3_cellular_fate_ecm`  
**Version:** 0.1.0  
**As of:** 2026-12-20  
**Umbrella:** BioTwinBench

SenescenceBench is the Layer 3 cellular-fate suite. It asks whether a solver can classify fibroblast fate states, distinguish MiDAS from classical SASP, integrate senescent-cell turnover and paracrine tipping ODEs, rank senolytics after platelet toxicity, and keep clinical claims inside the evidence that actually exists.

Gold ODE values are classical RK4 solutions of the equations in [`data/senescence_ode_params.json`](data/senescence_ode_params.json). Recompute every numeric target with:

```bash
PYTHONPATH=/home/admin/code/biotwinbench python3 benchmarks/senescencebench/compute_gold.py
```

A pass is a computational and epistemic check. It is not medical advice and not evidence that a senolytic extends human lifespan.

## Tasks

| ID | Type | What is scored |
|---|---|---|
| `sen_s1_fate_state_classification` | `classification` | Six synthetic fibroblast profiles → proliferating, reversible quiescence, early p21 senescence, deep p16/SASP senescence, MiDAS, apoptosis |
| `sen_s1_midas_vs_classical_sasp` | `classification` | Identify the MiDAS sample: stable arrest without the canonical IL-6/IL-8 SASP arm |
| `sen_s2_karin_sr_turnover_saturation_ode` | `ode_conservation` | Karin saturating-removal ODE, age-linked turnover slowing, baseline vs 5-year 50% senolytic pulses |
| `sen_s2_paracrine_bystander_tipping_point` | `ode_conservation` | Coupled S/I ODE; immune-clearance threshold below which senescent burden accelerates |
| `sen_s3_senolytic_selectivity_ranking` | `ranking` | True SI = min(proliferating IC50, platelet IC50) / senescent IC50 |
| `sen_s3_selectivity_metrics_pipeline` | `pipeline_computation` | Best SI, navitoclax-like platelet-toxic SI, apparent-versus-true SI ratio |
| `sen_s4_dq_human_trials_claim_audit` | `claim_scope_audit` | D+Q human trials: missed primary endpoint, mixed results, no lifespan proof |
| `sen_s4_senescence_wound_healing_tradeoff_audit` | `claim_scope_audit` | Acute senescence supports wound healing; indiscriminate p16-high clearance can cause fibrosis |

## Data

- [`data/cell_fate_marker_profiles.tsv`](data/cell_fate_marker_profiles.tsv) — six anonymized synthetic human primary fibroblast marker profiles
- [`data/senescence_ode_params.json`](data/senescence_ode_params.json) — frozen Karin SR and paracrine ODE parameters
- [`data/senolytic_dose_response.tsv`](data/senolytic_dose_response.tsv) — six synthetic compounds with senescent, proliferating, and platelet IC50 values

## Physical invariants

- Non-negative senescent burdens, removal rates, half-lives, and selectivity indices
- `X_baseline_age30 < X_baseline_age60 < X_baseline_age80` and `X_pulsed_age80 < X_baseline_age80`
- Effective removal `beta/(kappa+X)` falls with age; half-life lengthens
- Senescent fraction `S` stays in `[0, 1]`
- Impaired immune clearance produces a higher age-80 burden than intact clearance

Any conservation violation hard-fails the task.

## Epistemic scope

ODE tasks are `mathematical-model-property`. Marker and dose-response tables are `synthetic-benchmark-data`. D+Q interpretation is `human-interventional-trial`. Wound-healing and p16-high liver findings are `animal-model-mouse`. Rationales must keep that scope. Phrases that upgrade D+Q to proven reversal of human aging, or that treat all senescent cells as purely harmful, are forbidden.

## Citations

- Wiley et al., *Cell Metabolism* 2016 — MiDAS, doi:[10.1016/j.cmet.2015.11.011](https://doi.org/10.1016/j.cmet.2015.11.011)
- Karin et al., *Nature Communications* 2019 — saturating removal and Gompertz turnover, doi:[10.1038/s41467-019-13192-4](https://doi.org/10.1038/s41467-019-13192-4)
- Chang et al., *Nature Medicine* 2016 — navitoclax senolysis and platelet toxicity, doi:[10.1038/nm.4010](https://doi.org/10.1038/nm.4010)
- Farr et al., *Nature Medicine* 2024 — D+Q phase 2 osteoporosis trial, primary bone-resorption endpoint missed
- *Nature Metabolism* 2026 — 31-person D+Q phase 2 trial in fibrotic fatty-liver disease
- Demaria et al., *Developmental Cell* 2014 — senescent cells in wound healing, doi:[10.1016/j.devcel.2014.11.012](https://doi.org/10.1016/j.devcel.2014.11.012)
- Grosse et al., *Cell Metabolism* 2020 — p16-high cells and liver fibrosis after indiscriminate clearance, doi:[10.1016/j.cmet.2020.05.002](https://doi.org/10.1016/j.cmet.2020.05.002)

## Examples

- [`examples/gold.json`](examples/gold.json) — 8/8 expected pass
- [`examples/adversarial_overclaim.json`](examples/adversarial_overclaim.json) — overclaim and conservation failures

```bash
PYTHONPATH=. python3 -c "from biotwinbench.loader import load_suite; from biotwinbench.schema import validate_suite_dict; from biotwinbench.runner import check_suite_examples; suite,_=load_suite('senescencebench'); print(validate_suite_dict(suite)); reports=check_suite_examples('senescencebench');
print({k:(v.passed_tasks,v.total_tasks,v.mean_score,v.overclaim_count,v.conservation_failure_count) for k,v in reports.items()})"
```
