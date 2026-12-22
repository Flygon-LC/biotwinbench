# Stress variants for causal reasoning, replication and unresolved evidence

The optional stress mode replaces the [ordinary evidence tasks](evidence.md) in three suites for that round. It retains 30 slots per suite, two independently generated forms per slot and the same skill names. Label the mode when reporting results. A stress round and a standard round differ in both questions and scoring details.

Create a reproducible practice round in an unused directory with the following command.

```sh
biotwinbench discovery new exports/evidence-practice --stress --practice-seed 237 --suites causal replication unknowns
```

For blind runs omit the seed and give participants only the public packet. Each public task includes all conventions and a schema for the answer. Every case contributes equally within a form. Discrete fields require exact answers. Floating predictions have an absolute tolerance of 0.000001.

## CausalAgingBench

Several causal explanations can imply the same observations. Each case supplies a population covariance matrix, a partially directed graph and the complete set of unshielded colliders. The investigator must enumerate admissible acyclic graphs and decide whether they all imply the same effect. A graph counts once even if it has multiple topological orderings.

The simulation assumes linear Gaussian structural equations with independent noise and observed nodes. Each graph gives a population slope after adjustment for the exposure's parents. If the outcome is itself a parent, the total causal effect is zero. The minimum and maximum describe the sharp range of slopes across compatible orientations. They are not a sampling interval. Some instances have a unique effect even with many admissible graphs.

* Causality averages three indicators for the graph count, distinct exposure-parent-set count and identification decision.
* Prediction averages the two effect bounds.

## ReplicationBench

Each case gives paired summaries for multiple endpoints at several independently simulated study sites. Within-pair correlation changes precision, and a shared site offset perturbs multiple endpoints together. A new cohort draws fresh site offsets with possible signal attenuation. One endpoint has an additional site-specific disturbance.

The protocol estimates between-site heterogeneity with a nonnegative DerSimonian–Laird estimate and applies a two-sided normal test followed by Holm's step-down rule across endpoints. Remove each replication site separately and rerun the entire analysis, including all variance estimates and multiplicity corrections. A deletion counts as unstable if the effect ceases to meet the criterion or differs in sign from the initial estimate. This test measures sensitivity to a single site's contribution under the specified simulation.

* Discovery scores the initial mean, heterogeneity variance and acceptance decision.
* Generalization scores the replication mean, exact list of unstable deletions and robustness decision.
* Each endpoint has equal weight within a case.

## UnknownUnknownsBench

Several readings can share a corrupted source. In each candidate world the shared offset and identity of the potentially faulty source persist from past observations into future probes. A trusted measurement lies inside a bounded interval. Each reading from a faulty source can take any value.

The investigator must retain every compatible world and find the lowest-cost panel that distinguishes conflicting forecasts across all such worlds. A test trusted in just one world cannot separate the pair. Closed intervals that touch can still give the same reading. Multiple surviving models can agree on a forecast, and adding all available measurements can still leave ambiguity.

* Discovery requires both the feasible model set and the distinct feasible forecasts.
* Planning requires both the evidence status and the minimum-cost measurement set. Equal costs are resolved by panel size and then sorted probe IDs.

## Checks and interpretation

Run `python3 -m unittest discover -s tests -p test_evidence_stress.py -v`. Tests compare graph search against exhaustive orientation and cycle checks, verify a hand-computed heterogeneity estimate, exercise multiplicity and deletion sensitivity, and check measurement plans under correlated faults.

All observations are synthetic. The generator uses exact covariance for causal questions, random site and endpoint effects for replication, and bounded errors with possible adversarial readings for measurement planning. Baselines assume a unique crude slope, unconditional replication of an unweighted mean, or that every candidate model is viable and every probe should be purchased. Control checks establish implementation behavior. Estimating model difficulty requires fresh blind submissions.
