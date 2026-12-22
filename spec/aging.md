# Whole-body aging and cellular senescence

This model asks what happens to organ function when damaged tissue accumulates, signals to other organs and competes for repair capacity. By default it represents ten broad systems with 182 dynamic variables. Use `--feedback combined` to add local immune workload and replicative stress to all ten systems. See [the experimental modes and comparisons with human data](aging_feedback.md). All rate constants and inter-system weights are hypotheses. A tissue site is an abstract unit of local capacity. It has no fixed conversion to a cell count, sample volume, biomarker or clinical threshold.

## Compare a baseline with human tissue RNA

Use `biotwinbench aging --rna --end-age 69` for calibrated RNA changes in eight systems. The readout uses ages 20–69 and requires an uninjured baseline. It leaves the tissue dynamics unchanged. See the [donor split, age controls and staining discrepancies](aging_rna.md) for interpretation.

## Run a paired experiment

```sh
biotwinbench aging --html exports/whole_body_aging.html
biotwinbench aging --scenario impaired_repair --injury-organ renal --injury-age 65 --html exports/renal.html
biotwinbench aging --scenario impaired_repair --injury-organ renal --injury-age 65 --full > renal.json
biotwinbench simulate --engine aging --list-protocols
biotwinbench audit --aging > audit.json
```

The first report compares any two scenarios. The second includes the combined run, an injury-only control and the uninjured baseline. It opens with the injury-only control as the reference to isolate impaired repair in the presence of injury. With an explicit organ, every nonbaseline run in the report receives the same injury. Without one, only `local_injury` receives an injury, in the integumentary and sensory system. HTML stores displayed values rounded to eight decimal places. Full JSON retains the fluxes and numerical precision. The compact command reports only the final adult snapshot and settings.

The developmental seed and arm determine the starting conditions. The default is seed 42, arm `original`. The option `--arm reciprocal` changes the inherited developmental ledger. The six reserve projections in `development` follow the [developmental bridge](../biotwinbench/simulators/lifecourse.py) from birth to 20. Only the last projection initializes the adult equations. Each adult run covers age 20 through `--end-age` inclusive, default 100 and maximum 115. This is a fixed time horizon with no survival conditioning. No person is represented.

An injury moves the specified fraction of **currently functional sites** into stress (70%) and vacancies (30%) exactly once. The default fraction is 0.15. Both `--change-age` and `--injury-age` default to 50. At a birthday the model applies the injury and switches the rate settings before taking the snapshot. Fluxes can change before any sites move under the new rates. An explicitly selected event must fall within the run. A short all-scenario report omits scenarios whose events would occur after the final snapshot.

## What the state represents

For each system, write F for functional, S for stressed, T for transiently senescent, P for persistently senescent and V for vacant. Only these five quantities must sum to one. The [local equations](../biotwinbench/simulators/tissue_aging.py) return the following exchange ledger in fractions of sites per model year.

```text
dF = replacement + repair − stress − bystander
dS = stress + bystander − repair − arrest − death
dT = arrest − clear_transient − persistence
dP = persistence − clear_persistent
dV = clear_transient + clear_persistent + death − replacement
```

Stress is reversible. Arrested sites can be cleared or persist. Clearance creates a vacancy. A separate process restores functional sites using local stem reserve and matrix integrity. The transient signal helps replacement, while a separate secretory signal promotes bystander stress. The secretion term weights persistent sites more heavily. Immune access differs across tissues and removal saturates with burden. A local inflammatory index mixes 62% local secretory activity with 38% circulating inflammation.

Eleven additional indices per system track DNA damage, epigenetic drift, telomere attrition, mitochondrial damage, protein stress, autophagy, stem reserve, matrix damage, secretory activity (SASP), repair signaling and nutrient stress. These bounded quantities describe the tissue environment. None is a measured cellular concentration. The [hallmarks of aging framework](https://doi.org/10.1016/j.cell.2022.11.001) motivates the choice of processes. Dysbiosis is represented only indirectly through gut barrier and portal load proxies. Nutrient sensing, epigenetics and mitochondrial dynamics are coarse summaries. There are no individual cell lineages, explicit microbiota, spatial anatomy, cell-type-specific molecular circuits, or individual disease models.

The separation of repair support, inflammatory signaling and removal reflects distinct findings in [mouse wound repair](https://pubmed.ncbi.nlm.nih.gov/25499914/), [paracrine senescence experiments](https://pubmed.ncbi.nlm.nih.gov/23770676/) and [turnover modeling with mouse data](https://www.nature.com/articles/s41467-019-13192-4). These studies do not supply the simulator's human rates, durations, signs in every tissue or effect sizes. In particular, the transient state is a qualitative compartment. Its duration does not estimate how long human injuries take to heal.

## Feedback through the body

The [coupler](../biotwinbench/simulators/aging.py) reuses the 22 structural and systemic coordinates of the [body engine](../biotwinbench/simulators/human_body_engine.py). In this mode the old single senescence coordinate carries a circulating inflammatory signal I. The original single-pool derivative is replaced. With equal tissue weights, mean secretory activity A, circulation multiplier C, gut spillover L and effective immune clearance Q, the balance is

```text
dI = (1.4 C A + 0.24 L) (1 − I) − (0.48 + 0.65 Q) I
capacity = (F + 0.62 S + 0.36 T + 0.16 P) (1 − 0.26 matrix_damage) (1 − 0.16 proteotoxic_stress)
```

Capacity modifies the effective value presented to the organ equations at every integrator stage. Cardiac stiffness gains 0.30 times lost capacity. Each other target is multiplied by one minus 0.75 times lost capacity. These factors never compound directly into the stored state. Rates respond to effective function. Proportional loss applies to the stored structure, including the remaining headroom for cardiac stiffening. This avoids making an injured organ age more slowly simply because its readout fell. The organ reserve in the output is the resulting physiological proxy. It can differ substantially from local capacity.

| Tissue system | Immediate target | Other readouts available |
|---|---|---|
| Cardiovascular | Left ventricular stiffness | Cardiac output and mean arterial pressure |
| Brain | Synaptic reserve | Cerebral flow and blood–brain barrier integrity |
| Immune and hematopoietic | Stem cell reserve | Immune clearance potential and blood counts |
| Metabolic and hepatic | Sinusoidal endothelial integrity | Hepatic clearance and insulin sensitivity |
| Kidney | Nephron reserve | Filtration and erythropoietin output |
| Lung | Alveolar type 2 cell reserve | Diffusion and arterial oxygen |
| Muscle and bone | Effective lean mass | Grip and bone density index |
| Gastrointestinal | Crypt integrity | Barrier tightness and portal load |
| Skin and sensory | Extracellular matrix state | Dermal, retinal and cochlear reserve |
| Reproductive | Germline reserve | Hormone index |

The return path into each tissue uses its organ's reserve, immune availability, inflammation, oxygen deficit, metabolic stress and shared damage drivers. The immune organ readout gives the underlying clearance potential. The effective `systemic.immune_clearance` further applies the scenario multiplier, mean persistent burden and a ceiling of one. Local removal also depends on access and local burden. Cross-organ effects can be small. For example, the inherited lung diffusion term for alveolar reserve is inactive above 0.55, and the kidney output for erythropoietin saturates when filtration is sufficient. Age enters some body equations directly. The model cannot establish that the cellular mechanisms alone explain aging.

## What to vary

Named parameter changes begin at 50 by default. All other multipliers are one. Use `Mechanisms` in Python for combinations, with each value finite and between zero and two.

| Scenario | Change |
|---|---|
| `baseline` | Default rates |
| `local_injury` | Single injury, default rates |
| `impaired_clearance` / `faster_clearance` | Immune clearance multiplier 0.35 / 1.7 |
| `impaired_regeneration` | Replacement and stem recovery multiplier 0.35 |
| `faster_clearance_limited_renewal` | Clearance 1.7, regeneration 0.35 |
| `impaired_repair` | Stress resolution, DNA, matrix and drift repair multiplier 0.45 |
| `impaired_autophagy` | Autophagy replenishment multiplier 0.35 |
| `reduced_secretory_signaling` | Local SASP production multiplier 0.35 |
| `no_bystander` | Remove the direct inflammation-to-stress flux |
| `no_circulating_sasp` | Remove the SASP contribution to circulating inflammation, retaining other paths |
| `no_transient_support` | Remove transient repair support from replacement |

```python
from biotwinbench.simulators.aging import Mechanisms, simulate

options = {"seed": 42, "change_age": 65, "injury_age": 65, "injury_organ": "renal"}
for support in (0, 1):
    run = simulate(**options, mechanisms=Mechanisms(transient_support=support))
    print(support, run["trajectory"][70 - 20]["tissues"]["renal"]["functional"])
```

## What the experiments show

The [audit](../evals/aging.json) keeps the actual results of a four-way comparison. At 80 the default and faster clearance settings give 1.14% and 0.57% persistent sites respectively. With faster clearance, limiting regeneration increases vacancies from 2.21% to 5.57% while the persistent fraction remains near 0.57%. This illustrates why a single marker cannot stand in for tissue function. The multiplier has no modeled treatment costs or adverse effects. The model also assigns clearance a direct role in removing inflammatory signals, so the contrast includes more than cell removal.

In separate simulations a kidney injury at 30 or 80 affects the same fraction of functioning sites. Five years later the model has closed 94.1% or 85.7% of the respective deficits. At each age the deficit equals functional fraction in an uninjured peer minus that in the injured run. The fraction closed is one minus the current deficit divided by the initial deficit. Additional age-80 pairs independently disable transient repair support or circulating SASP in **both** the injured and uninjured runs. These are internal responses to assumptions. They are neither human recovery rates nor evidence of a treatment effect.

## Numerical checks and evidence

At age 20 a fixed-point iteration holds structural and slow damage variables constant while relaxing the five site fractions, local SASP, repair signals and circulating inflammation. It stops when their maximum absolute derivative is below 1e-10. This avoids interpreting arbitrary starting fractions as an early-adult change. A classical Runge–Kutta step then integrates the coupled equations with 6, 12, 24 or 48 steps per year. The default is 12. Controls stay fixed over each full step, including its final stage. The structural coordinates retain the body engine's bounds. The solver checks tissue bounds and site conservation without clipping or renormalizing tissue fractions.

The audit compares annual states for an injury at 80 through age 85 using 12 and 24 steps per year. Tissue differences include all 16 coordinates, capacity and organ reserve. Each organ output difference is scaled by the larger of one and the absolute fine-step value. The audit requires both maxima below 1e-5. Piecewise thresholds prevent an assumption of fourth-order convergence throughout. An audit pass concerns numerical consistency and expected connections only.

See [human tissue and organ comparisons](aging_evidence.md) for an age-only control that matches all five eligible marker directions and a grip-strength trend the model gets wrong. These comparisons were inspected during development. The simulator is unsuitable for clinical decisions, intervention selection or individual prediction.
