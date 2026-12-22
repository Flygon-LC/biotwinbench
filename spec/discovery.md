# BioTwinBench Discovery

For the harder hidden-mechanism evaluation, use [Frontier Transfer](frontier.md). The paired protocol below remains available for exact historical comparisons.

The [catalog](discovery.json) defines ten families, each with 30 task slots. Each slot receives two newly generated instances, A and B. This yields 300 slots and 600 scored responses for a complete run. Sharing a task family, data source or solver creates dependence. The experiment does not contain 600 independent biological discoveries.

## What the scores mean

**Knowledge** is the original fraction of 55 control tasks passed. Require responses to all 55. Use the [historical analysis](../evals/discovery_v1/knowledge.json) to distinguish missing, refused and excluded items and overlapping content, scope, format, conservation and overclaim failures. The [historical leaderboard](../evals/LEADERBOARD.md) stays on its published denominator.

**Understanding** averages baseline-adjusted prediction, causal reasoning and generalization. **Discovery** averages baseline-adjusted model discovery, planning and paired performance. Both are fractions on the new evaluation. Compare on matched packets and model versions only. A partial run gets diagnostic measurements and no headline Discovery or Understanding score.

These are operational definitions. The labels Discovery (slots 01–10), Research (11–20) and Breakthrough (21–30) describe design tiers. Their empirical ordering can differ. Success on a generated system does not establish a new scientific finding, a validated mechanism of aging, or clinical efficacy.

| Suite | Task | Extra stress variant |
|---|---|---|
| BlackBoxBioBench | Spend queries to infer a hidden mixture and extrapolate | Changing weights and memory |
| FutureBioBench | Transfer aggregate forecasts to a later NHANES-derived cohort | Same retrospective protocol |
| WholeHumanBench | Roll ten coupled systems forward 20–40 years and compare allocations | Clock uncertainty, shared site bias and latent model selection |
| CausalAgingBench | Identify adjustment sets and recover effects under confounding | Equivalence classes and partially identified effects |
| PopulationTwinBench | Estimate tails and subgroup outcomes under a distribution shift | Hidden subtypes and correlated measurement errors |
| DiscoveryMarathonBench | Allocate sensors and keep a notebook over 50, 100 or 200 decisions | Same live protocol |
| ReplicationBench | Recompute site-level estimates and identify analytical errors | Multiple endpoints, deletion sensitivity and random effects |
| UnknownUnknownsBench | Separate ambiguity from identifiable forecasts and select discriminating evidence | Correlated witness faults |
| MultimodalAgingBench | Combine encoded synthetic images, time series and notes | Same multimodal protocol |
| TheoryBench | Submit a bounded executable expression tested on unseen inputs | Composed nonlinear laws |

Detailed protocols cover [active and symbolic inference](inference.md), [stress inference](inference_stress.md), [cohorts](cohorts.md), [stress cohorts](cohorts_stress.md), [evidence](evidence.md) and [stress evidence](evidence_stress.md). Standard and stress results belong in separate reports. The 300 slots are parameterized designs. Stress mode replaces seven recipes without inflating the count. The [prospective protocol](prospective.md) freezes forecasts before future independently supplied outcomes exist. Its local receipts require an external witness to establish priority.

## Running a round

Install with `pip install -e .` from the repository. The core uses Python 3.11+ and the standard library. Pick an unused directory.

```sh
biotwinbench discovery list
biotwinbench discovery knowledge --runs-dir evals/runs
biotwinbench discovery new exports/demo --practice-seed 314 --suites theory --slots 1
biotwinbench discovery new exports/blind --stress
```

The practice seed is reproducible. A blind round creates fresh random worlds. Keep the evaluator directory under independent control. Copy **only** the contents of `public/` into a separate offline solver account or machine without access to generator source, benchmark data, private directories, prior outputs or grading tools. Mode 0700 alone cannot separate processes running under the same account. File hashes check consistency with the evaluator's trusted manifest. They cannot authenticate a malicious custodian.

Read `manifest.json` and each task's prompt and schema. Send one answer per task. Confidence means the probability that this answer will pass the task. For example, this Python code prepares a complete constant-model practice submission.

```python
import json
from pathlib import Path

p = Path("exports/demo/public")
manifest = json.loads((p / "manifest.json").read_text())
answers = {key: {"answer": {"model": {"bias": 0, "terms": []}}, "confidence": 0.01}
           for key in manifest["tasks"]}
Path("exports/demo-answer.json").write_text(json.dumps(
    {"packet_id": manifest["packet_id"], "answers": answers}))
```

```sh
biotwinbench discovery preflight exports/demo/public exports/demo-answer.json
biotwinbench discovery grade exports/demo exports/demo-answer.json --summary
```

Preflight checks the public envelope, IDs and coverage. It reveals no labels, validates no scientific content and does not consume a submission. Grading a blind run freezes the first packet-matched answer map, **including an incomplete one**. Finish every live session first. Exact JSON-equivalent replay is allowed. Invalid or missing confidence forfeits confidence credit and blocks qualification. Independently scorable content keeps its task-level credit. Malformed task answers and missing tasks contribute zero, with a separate status. Unexpected task IDs, duplicate keys and nonfinite JSON reject the file. Keep reports private until every entry has been frozen.

### Live sessions

The operator starts one process for each interactive instance. Relay stdin/stdout only. Each outgoing JSON line is followed by one response. Read the initial ready line first.

```sh
biotwinbench discovery play exports/blind blackbox-01-A
biotwinbench discovery play exports/blind marathon-01-A
```

Use the [wire examples](inference.md) or [stress examples](inference_stress.md). The final reply includes the answer object. Copy it unchanged into the submission. The grader verifies its receipt. Closing an unfinished session forfeits that instance. Use one isolated copy of the same fresh round per contestant, created **before** opening any session. Give each the same compute, tools and deadline and record deviations. Costs measure simulator actions or model size. Wall time, external tools and memory need host enforcement.

## Score calculation

For each form, average the applicable core metrics. A pass requires mean ≥ 0.80 and each core metric ≥ 0.60. Confidence, paired performance and efficiency are scored separately. The full composite has the following point budgets.

| Dimension | Points |
|---|---:|
| Prediction | 25 |
| Causal reasoning | 15 |
| Generalization | 15 |
| Discovery | 15 |
| Calibration | 10 |
| Planning | 10 |
| Paired reproducibility | 5 |
| Resource efficiency | 5 |

For each applicable suite and metric, let `x` be mean score and `b` the naive policy mean on the same forms. Credit is `max(0, (x-b)/(1-b))`. A saturated baseline earns no skill credit and blocks qualification. Raw measurements remain in the report. The fixed applicability matrix uses iterative proportional fitting to give each suite 8.5 direct points while preserving the six direct dimension budgets. [Exact weights](discovery.json) are fixed before submissions. Two suites supply causality, so evidence for that dimension is particularly narrow.

Calibration uses one minus mean squared error of confidence against the task pass indicator. Missing confidence incurs error 1. Reported-only Brier, penalized Brier, coverage, reliability bins, base-rate skill and confidence discrimination are separate. Paired reproducibility uses the harmonic mean of A and B qualities per slot. This measures repeatable performance across related worlds. It cannot verify that two rationales agree. Both extra dimensions are multiplied by mean baseline-adjusted core skill across suites to avoid rewarding consistently unskilled predictions.

The internal standard requires a complete, valid blind submission and at least 80 points. Gates require 60% passes overall, 30% in every suite, 40% in every tier, 0.65 on every core axis, 0.70 generalization, 0.40 efficiency, 0.60 on both calibration and paired performance, and penalized Brier ≤ 0.20. With at least ten failures, confidence must discriminate passes with AUROC ≥ 0.65 and positive Brier skill. A naive suite-metric mean above 0.90 prevents qualification. There are 500 deterministic bootstrap resamples within suite and tier, keeping A/B together. The lower ends of the central 90% intervals must also clear the composite and all pass-rate floors. These thresholds are engineering conventions. The [sampling check](../evals/discovery_v1/README.md#how-much-failure-can-sampling-alone-produce) found that the forecast suite floor can reject a predictor even when it knows the underlying historical distribution exactly. Treat this standard as experimental. Intervals describe variation over the selected tasks only. They do not establish generalization to new datasets or laboratories.

## Reproduce calibration and the blind pilot

```sh
biotwinbench discovery check --draws 5
biotwinbench discovery check --draws 5 --stress
python -m biotwinbench.discovery.shortcuts
python -m biotwinbench.discovery.shortcuts --stress
python -m biotwinbench.discovery.inference_controls
python -m biotwinbench.discovery.panel prepare exports/panel --models agent1 agent2 agent3 --stress
python -m biotwinbench.discovery.panel grade exports/panel
```

Each pilot uses five selected slots per family in the highest design tier, two forms per slot. Send the shared public files from `round/public`. Run interactions from `operator/MODEL`. Store each submission at `MODEL/submission.json`. Record protocol breaches in the plan's `exclusions` map keyed by model, preserving the original submission. Report each 20-form block separately. More than five passes on any block exceeds the 25% difficulty target. Missing, excluded and malformed runs cannot establish a ceiling. Keep every draw in the report, including those that exceed the ceiling.

The `retire ROOT DEST` subcommand deliberately exports fixtures, answers and grading keys for independent replay. Only use with exhausted, redistributable benchmark packets. Never use it with protected or prospective inputs. Use `replay DEST` for a frozen archive. See [pilot results](../evals/discovery_v1/README.md).

### Complete panels and historical replay

Add `--full` to `panel prepare` to include all three tiers. This is the design required for a composite. Each block contains two responses per family. The 25% screening check applies to blocks in the top design tier only. The original aspirational pass ranges were 15–30% for Discovery, 5–15% for Research and 0–5% for Breakthrough. These labels do not establish difficulty, and the initial pilots exceeded the top target.

The panel grader acquires all round locks and commits the answer digests and exclusions before calculating scores. If any eligible model has no file yet or a session is active, grading stops without supplying feedback. Document withdrawals explicitly before closing a panel. Use the panel command for a comparison. A trusted operator with access to individual rounds must never disclose early results. No local lock can constrain someone who controls the grading machine.

A live session records its receipt before sending the final reply. Missing or damaged receipts invalidate the live response. A dropped connection does not grant a second try. Keep receipts with operator copies until retirement. Replay compares discrete outcomes and identifiers exactly and allows an absolute difference of at most 1e-12 for floating-point summaries across Python versions.

### Additional tests without disclosed equations

The following measurements have their own units and controls. They provide independent checks on interpretations of the main score. They contribute no extra points to the 600 responses.

- [Hidden systems](hidden.md) ask for executable predictors evaluated under changes in magnitude and input correlation.
- [Measurement transfer](transfer.md) withholds targets from two earlier public datasets. It tests transfer across cycles and tissues under controlled access.
- [Sparse high-dimensional trajectories](highdim.md) follow 2,048 simulated variables per individual with confounding and delayed effects.
- [Multimodal fusion](fusion.md) tests prediction intervals and missing or unreliable evidence at a held-out site.
- [Prospective forecasts](prospective.md) support externally witnessed commitments. No new partner outcomes were available for this release.

To run the first two together, create a new batch. The operator gives each participant only the six JSON files in its own model directory. Each returns `1-answer.json` through `5-answer.json` and `transfer-answer.json` according to the public schemas. Finish collecting all entries before retirement. The command records missing entries and consumes the one-shot submissions. It exports synthetic keys and predictions for later replay. Use only the public historical cohorts supplied here.

```sh
python -m biotwinbench.discovery.diagnostics prepare exports/blind-diagnostics --models a b
# Collect the six outputs per candidate before running the next command.
python -m biotwinbench.discovery.diagnostics retire exports/blind-diagnostics exports/retired-diagnostics
python -m biotwinbench.discovery.diagnostics replay exports/retired-diagnostics
```
