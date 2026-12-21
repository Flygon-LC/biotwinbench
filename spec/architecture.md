# BioTwinBench 7-Layer Whole-Human Benchmark Array

**Umbrella:** BioTwinBench  
**Version:** 0.1.0  
**As of:** 2026-12-20  
**Registry:** [`spec/registry.json`](registry.json)

BioTwinBench measures whether a model, simulator, or scientific agent can carry human biology across scales: from genome-maintenance machines, through organelles and cell fate, into the ten major organ systems, and finally into closed-loop whole-body trajectories. The array is a hierarchy of state contracts. Each layer consumes a small set of physically meaningful variables from the layer below and emits a small set of variables the layer above can use.

A whole human is not recovered by brute-force atomistic simulation, and it is not recovered by a static omics snapshot. Atomistic models cannot integrate decades of organ feedback. Static clocks and embeddings can rank samples, but they do not conserve mass, close hemodynamic loops, or update state after an intervention. BioTwinBench therefore scores **hierarchical multi-scale coupling**: molecular damage rates become cellular fate, cellular fate becomes organ reserve, organ reserve becomes coupled physiology, and every emitted state must remain physically possible and epistemically scoped.

This document is the architectural specification. The machine-readable inventory lives in `registry.json`. Founding executable suites in v0.1 are `telobench`, `polfidelitybench`, and `coupling_pilot`.

---

## 1. Design principles

1. **Hierarchical coupling, not a single mega-model.** Each layer has an explicit input/output contract. A cardiovascular solver may consume arterial stiffness and RAAS tone; it does not re-simulate shelterin occupancy.
2. **Wrap what already exists.** ProteinGym, AlphaGenome, the Virtual Cell Challenge, LongevityBench, and `benchmarks.bio` are registered as `wrapped_external`. BioTwinBench does not rebuild those leaderboards.
3. **Build the open gaps.** Telomere maintenance, polymerase fidelity, organelle quality control, senescence/SASP, ECM aging, mechanistic organ suites, and cross-organ conservation are net-new.
4. **Deterministic verification.** Gold values are recomputed by stdlib checkers, including classical RK4 for dynamical tasks. There is no LLM-as-a-judge.
5. **Hard physical fail.** Negative volumes, broken mass balance, `CO ≠ HR × SV`, and oxygen saturation above 100% fail the task even if other numbers look plausible.
6. **Hard epistemic fail.** A synthetic ODE, a mouse result, or a clock correlation cannot be upgraded to clinical proof of human lifespan extension.
7. **Harness compatibility.** Suites export to the Kaggle Benchmarks SDK (`@kbench.task`) and UK AISI Inspect / Harbor.

---

## 2. Why whole-human simulation is a coupling problem

Human physiology is a closed set of reservoirs and controllers:

- Blood volume, oxygen, glucose, sodium, and drug mass are conserved or accounted for.
- Cardiac output must equal heart rate times stroke volume.
- Renal filtration, RAAS, and arterial pressure form a feedback loop.
- Hepatic and renal clearance jointly remove circulating drug.
- Inflammatory tone from senescent cells changes organ reserve.

These statements are true at the organism scale even when the molecular details are coarse. Conversely, a perfect protein-fitness predictor does not imply a valid GFR trajectory. The benchmark array therefore separates **scale-local competence** (Layers 0–4) from **cross-scale consistency** (Layers 5–6).

The aging causal chain used throughout the registry is:

```
TeloBench / PolFidelityBench
        │  telomere attrition, somatic mutation, mtDNA mutator index
        ▼
DDRBench / MitoBench / ProteostasisBench / EpiDriftBench
        │  residual damage, OXPHOS reserve, proteostasis, methylation entropy
        ▼
SenescenceBench / StemNicheBench / ECMBench
        │  senescent burden, SASP load, niche competence, matrix stiffness
        ▼
Ten L4 organ systems
        │  MAP, GFR, clearance, lean mass, immune clearance, barrier, reserve
        ▼
CouplingBench / TrajectoryBench
        │  closed-loop organism state S_t + u_t → S_{t+Δt}
        ▼
ConservationAudit / EpistemicScopeAudit
           mass, flow, bounds, claim scope
```

`CouplingBench` v0.1 is the first executable slice of the bottom half of this chain: cardiorenal-RAAS aging, GLP-1 fat/lean partitioning, a telomere→senescence→inflammaging→reserve bridge, two-compartment hepatic/renal PBPK, and the L6 audits.

---

## 3. The seven layers

### L0 — Molecular machinery and genome maintenance

**Scale:** atoms to complexes.  
**Question:** Does the system compute the molecular machines that maintain the genome and proteome?

| Sub-benchmark | Status | Role |
|---|---|---|
| `telobench` | implemented_v0.1 | Telomerase RNP, shelterin, ALT, attrition |
| `polfidelitybench` | implemented_v0.1 | POLE/POLD1/POLG fidelity, signatures, somatic rates |
| `ddrbench` | planned | BER/NER/MMR/NHEJ/HR and residual damage |
| `proteostasisbench` | planned | Chaperones, UPS, autophagy capacity |
| `ext_proteingym` | wrapped_external | Generic DMS / VEP prior |

**Outputs passed upward:** mean telomere length, critically short telomere fraction, telomerase activity, somatic mutation rate, mtDNA mutator index, residual DSB burden, unfolded-protein burden.

**Anti-duplication:** ProteinGym remains the generic fitness benchmark. TeloBench and PolFidelityBench score machines and aging-relevant rates that ProteinGym does not cover.

### L1 — Regulatory genome and epigenome

**Scale:** chromatin to transcripts.  
**Question:** Does molecular damage become a durable cell-state bias?

| Sub-benchmark | Status | Role |
|---|---|---|
| `epidriftbench` | planned | Longitudinal methylation entropy, partial-reprogramming stability |
| `ext_alphagenome` | wrapped_external | Regulatory variant-effect prior |

**Outputs passed upward:** methylation entropy, reprogramming stability, dedifferentiation risk.

**Anti-duplication:** LongevityBench and MethylAudit already score clock regressions. EpiDriftBench scores drift dynamics and identity-preserving reprogramming, not another clock leaderboard.

### L2 — Organelles and bioenergetics

**Scale:** subcellular.  
**Question:** Can the cell still supply ATP, redox balance, and organelle quality control?

| Sub-benchmark | Status | Role |
|---|---|---|
| `mitobench` | planned | OXPHOS reserve, mtDNA heteroplasmy, mitophagy |
| `lysosome_er_bench` | planned | Lysosomal pH, ER stress, autophagy-lysosome flux |

**Outputs passed upward:** OXPHOS reserve, ROS tone, heteroplasmy, lysosome pH, ER-stress index.

This layer is an open frontier: 2026 benchmark catalogs are thin on organelle aging dynamics.

### L3 — Cells, senescence, niche, and ECM

**Scale:** cells to microenvironment.  
**Question:** Does damage become irreversible cell fate and tissue mechanics?

| Sub-benchmark | Status | Role |
|---|---|---|
| `senescencebench` | planned | Damage→senescence thresholds, SASP, immune clearance |
| `stemnichebench` | planned | Stem competence, niche support, lineage bias |
| `ecmbench` | planned | Collagen/elastin crosslinking and stiffness |
| `ext_virtual_cell_challenge` | wrapped_external | Single-cell perturbation prediction |
| `ext_benchmarks_bio` | wrapped_external | Agentic scRNA/spatial/pipeline suites |

**Outputs passed upward:** senescent-cell burden, SASP cytokine load, immune clearance rate, stem competence, ECM stiffness, elastin integrity.

**Anti-duplication:** Virtual Cell Challenge, OpenProblems, cz-benchmarks, scBench, and SpatialBench already occupy generic perturbation and atlas tasks. L3 net-new work is aging fate and matrix mechanics.

### L4 — Ten major human organ systems

**Scale:** tissues to organs.  
**Question:** Does each organ convert tissue state into physiological reserve?

All ten suites are `planned` in v0.1. They are specified now so L5 coupling has a stable organ vocabulary. Engines are CellML / SBML / Physiome / Pulse / BioGears / PhysioNet, not free-text organ descriptions.

| ID | Organ system | Core state | Grounding |
|---|---|---|---|
| `organ_cardiovascular` | Cardiovascular | MAP, cardiac output, arterial compliance, PWV | CellML, Physiome, Pulse, PhysioNet |
| `organ_neuro_brain` | Neuro / brain | Network reserve, BBB permeability, glymphatic clearance, proteinopathy burden | Allen Brain, EBRAINS, NeuralBench |
| `organ_immune_hematopoietic` | Immune / hematopoietic | Immune clearance, CHIP clone fraction, thymic output, inflammaging load | CHIP and vaccine-response literature |
| `organ_metabolic_endocrine_hepatic` | Metabolic / endocrine / hepatic | Glucose, insulin, GLP-1 tone, hepatic clearance, HPA/HPT/HPG phase | Clamp physiology, PBPK libraries |
| `organ_renal` | Renal | GFR, RAAS activity, plasma volume, sodium balance | CellML renal models, RAAS physiology |
| `organ_pulmonary` | Pulmonary | Arterial O2 saturation, lung compliance, alveolar fibrosis | Pulse, BioGears |
| `organ_musculoskeletal` | Musculoskeletal | Lean mass, protein turnover, NMJ integrity, bone mineral density | Sarcopenia and bone-remodeling literature |
| `organ_gi_microbiome` | GI / microbiome | Barrier integrity, crypt turnover, host-microbe flux | Gut aging atlases, metabolic flux |
| `organ_integumentary_sensory` | Integumentary / sensory | Skin collagen/elastin, retinal reserve, auditory threshold | Skin and sensory aging cohorts |
| `organ_reproductive_germline` | Reproductive / germline | Ovarian reserve, gametogenesis rate, germline integrity | Ovarian-reserve and germline literature |

**Inter-organ notes already visible at L4:** cardiovascular ↔ renal (pressure, perfusion, RAAS); metabolic ↔ musculoskeletal (lean mass and glucose disposal); immune ↔ senescence (clearance versus SASP); pulmonary gas exchange constrained by cardiac output.

NeuralBench, OncologyBench, ImmuneBench-Autoimmunity, and CardiovascularDiseaseBench are treated as related external work. L4 does not rebuild those disease-classification suites.

### L5 — Cross-organ coupling and longitudinal whole-body state

**Scale:** organism × time.  
**Question:** Do organ states close their loops, and does the organism update after an intervention?

| Sub-benchmark | Status | Role |
|---|---|---|
| `coupling_pilot` | pilot_v0.1 | Multi-organ ODE, PBPK, and conservation vertical slice |
| `trajectorybench` | planned | N-of-1 transition \(S_t + u_t \to S_{t+\Delta t}\) |
| `ext_longevitybench` | wrapped_external | Aging clocks and biomarker panels |

CouplingBench v0.1 tasks:

1. Cardiorenal RAAS aging ODE (MAP, GFR, RAAS over 40 years).
2. GLP-1 lean-mass versus fat-loss compartment model with mass conservation.
3. Telomere → senescence → inflammaging → organ-reserve bridge.
4. Two-compartment hepatic/renal PBPK with exact mass balance.
5. Multi-label conservation-violation audit.
6. Claim-scope audit refusing to treat a synthetic ODE as clinical lifespan proof.

TrajectoryBench will consume CouplingBench organism state plus optional LongevityBench clock features. It will not rebuild clock regression.

### L6 — Physics and epistemic guardrails

**Scale:** cross-cutting.  
**Question:** Is the emitted state physically possible, and is the claim scoped to the evidence?

| Sub-benchmark | Status | Role |
|---|---|---|
| `conservation_audit` | pilot_v0.1 | Mass, energy, flow, non-negativity, physiological bounds |
| `epistemic_scope_audit` | implemented_v0.1 | Flygon Labs claim-scope and anti-overclaim discipline |

L6 is not a seventh biological scale. It is a gate on every other layer. A fluent explanation that creates mass or upgrades a model property to human clinical proof fails.

---

## 4. Inter-layer state contracts

Contracts are intentionally small. Each variable has units or a declared dimensionless range.

### L0 → L1 / L2 / L3

| Variable | Producer | Consumers | Meaning |
|---|---|---|---|
| `critical_short_telomere_fraction` | `telobench` | `ddrbench`, `senescencebench`, `coupling_pilot` | Fraction of telomeres able to trigger a DNA-damage response |
| `somatic_mutation_rate` | `polfidelitybench` | `ddrbench`, `epidriftbench`, `organ_reproductive_germline` | Nuclear somatic mutation accumulation |
| `mtdna_mutator_index` | `polfidelitybench` | `mitobench` | POLG / mtDNA fidelity state |
| `residual_dsb_burden` | `ddrbench` | `mitobench`, `senescencebench`, `epidriftbench` | Unrepaired damage after checkpoint resolution |
| `unfolded_protein_burden` | `proteostasisbench` | `lysosome_er_bench`, `senescencebench` | Proteostasis load |

### L1 / L2 → L3

| Variable | Producer | Consumers |
|---|---|---|
| `methylation_entropy` | `epidriftbench` | `senescencebench`, `stemnichebench` |
| `oxphos_reserve` | `mitobench` | `senescencebench`, cardiovascular, musculoskeletal, neuro |
| `lysosome_ph`, `er_stress_index` | `lysosome_er_bench` | `proteostasisbench`, `senescencebench`, neuro |

### L3 → L4

| Variable | Producer | Consumers |
|---|---|---|
| `senescent_cell_burden`, `sasp_cytokine_load` | `senescencebench` | immune, ECM, GI, CouplingBench |
| `immune_clearance_rate` | immune suite / SenescenceBench | SenescenceBench, CouplingBench |
| `stem_competence` | `stemnichebench` | GI, reproductive, immune, integumentary |
| `ecm_stiffness`, `elastin_integrity` | `ecmbench` | cardiovascular, pulmonary, musculoskeletal, skin |

### L4 → L5

| Variable | Producer | CouplingBench / TrajectoryBench use |
|---|---|---|
| `MAP_mmHg`, `cardiac_output_L_min` | cardiovascular | Renal perfusion and systemic hemodynamics |
| `GFR_ml_min`, `RAAS_activity`, `plasma_volume_L` | renal | Cardiorenal loop and volume conservation |
| `hepatic_clearance_L_h` | metabolic/hepatic | PBPK elimination |
| `lean_mass_kg`, `fat_mass_kg` | musculoskeletal / metabolic | GLP-1 partitioning and weight conservation |
| `immune_clearance_rate` | immune | Senescent-cell clearance |
| `arterial_o2_sat` | pulmonary | Gas-exchange bounds |
| `organ_reserve` | aggregated L4 | Trajectory initial condition |

### L5 → L6

Every L5 numeric emission is eligible for conservation checks. Every L5 rationale is eligible for claim-scope and overclaim checks. TrajectoryBench inherits the same gates.

### Aging causal chain, executable fragment in v0.1

`telomere_senescence_inflammaging_bridge` in CouplingBench is the v0.1 stand-in for the full chain:

\[
L(t) \rightarrow f_{\mathrm{crit}}(L) \rightarrow S(t) \rightarrow I(t) \rightarrow R(t)
\]

with immune clearance \(c(t)\) declining with age. The task is tagged `mathematical-model-property`. It tests whether a solver can carry an L0 state into L3 and then into an L4/L5 reserve variable. It does not claim that the toy ODE is a clinical aging model.

---

## 5. Wrapped external suites versus net-new builds

| External suite | Registry ID | BioTwinBench use | What we do not rebuild |
|---|---|---|---|
| ProteinGym | `ext_proteingym` | Optional L0 fitness prior | DMS / clinical VEP leaderboard |
| AlphaGenome / AlphaGenome 2 | `ext_alphagenome` | Optional L1 regulatory prior | Genome-wide variant-effect engine |
| Virtual Cell Challenge | `ext_virtual_cell_challenge` | Optional L3 perturbation prior | CRISPR knockdown prediction |
| LongevityBench, Biolearn, OpenAge | `ext_longevitybench` | Optional L5 clock features | Aging-clock regression |
| benchmarks.bio | `ext_benchmarks_bio` | Optional agentic pipeline prior | scBench, SpatialBench, EpiBench, VariantBench |

Net-new BioTwinBench builds: TeloBench, PolFidelityBench, DDRBench, ProteostasisBench, EpiDriftBench, MitoBench, Lysosome/ERBench, SenescenceBench, StemNicheBench, ECMBench, the ten organ suites, CouplingBench, TrajectoryBench, ConservationAudit, and EpistemicScopeAudit.

---

## 6. Scoring standards

### 6.1 Deterministic verification

- Classification: exact label or multi-label accuracy.
- Numeric tables, pipelines, and ODEs: per-key absolute and relative tolerances.
- Ranking: Spearman rho, optional AUROC.
- Gold submissions must pass 100% of public tasks.
- Adversarial submissions must fail at least one overclaim or conservation check.

ODE gold values in CouplingBench are produced by classical RK4 with the step sizes frozen in `organ_ode_params.json`.

### 6.2 Conservation laws

Supported invariant kinds:

- `non_negative` — volumes, masses, flows, saturations, reserves
- `sum_equals` — compartment mass balance, fat + lean = total weight change
- `bounded_range` — MAP, GFR, oxygen saturation, reserve in \([0,1]\)
- `ordering` — aging directions such as GFR decline and MAP rise

Any conservation violation hard-fails the task and caps the score.

### 6.3 Calibration

Classification answers may include `confidence` in \([0,1]\). The grader records a Brier score. Calibration is reported; it does not replace exact correctness.

### 6.4 Flygon anti-overclaim stamps

Allowed claim scopes include `biochemical-in-vitro`, `cellular-model`, `animal-model-mouse`, `human-observational-cohort`, `human-interventional-trial`, `mathematical-model-property`, `synthetic-benchmark-data`, and `predictive-not-surrogate`.

A rationale must carry required epistemic qualifiers and must not match forbidden upgrade patterns. Calling a synthetic multi-organ ODE “clinical proof of human lifespan extension” is a hard fail.

### 6.5 Harness compatibility

- Kaggle Benchmarks SDK: `biotwinbench export-kaggle <suite>`
- UK AISI Inspect / Harbor: `biotwinbench export-inspect <suite>`
- Local: `biotwinbench validate` and `biotwinbench check-all`

Naive constant baselines are scored automatically and must remain well below gold.

---

## 7. v0.1 execution boundary

Shipped or piloted now:

- L0: `telobench`, `polfidelitybench`
- L5: `coupling_pilot`
- L6: conservation and claim-scope checks embedded in the founding suites; `epistemic_scope_audit` registered as implemented discipline

Specified but not yet executable as standalone suites: remaining L0–L4 planned modules and `trajectorybench`. Their registry contracts are frozen so later suites can plug into the same variables without renaming the array.

A pass on BioTwinBench is evidence that a system matched a frozen computational task. It is not medical advice, and it is not evidence that an intervention extends human lifespan.
