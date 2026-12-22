# Discovery track — evidence and inference

These four suites use simulated cohorts, measurement errors and aging indices. The quantities have no clinical interpretation. Passing a task demonstrates a specific calculation or inference under stated assumptions. It does not show that a model has identified a mechanism of human aging.

The [generator and evaluator](../biotwinbench/discovery/evidence.py) use the Python standard library. Each suite has 30 slots. The first ten use the Discovery configuration, the next ten use Research, and the last ten use Breakthrough. Each slot specifies a profile within that configuration. A fresh evaluator seed generates new observations and answer keys. Difficulty labels describe the design, with empirical calibration left to blind runs.

## What changes between tiers

| Suite | Discovery | Research | Breakthrough |
|---|---|---|---|
| CausalAgingBench | 4 graphs with latent variables, selection and mediation | 5 graphs with added common causes and downstream paths | 6 graphs with additional latent ancestry and colliders |
| ReplicationBench | 2 paired reports, 6 sites per study | 3 paired reports, 8 sites | 4 paired reports, 10 sites |
| UnknownUnknownsBench | 4 decisions, 5 probes each | 5 decisions, 7 probes each | 6 decisions, 9 probes each |
| MultimodalAgingBench | 10 training records, 4 shifted queries, 4 regression terms | 11 training records, 5 queries, 5 terms | 12 training records, 6 queries, 6 terms |

Every public packet includes a prompt, field guide and ordered cases. The answer object has a single `results` list with one record per case in that order. The outer submission wrapper supplies confidence separately. Scoring uses absolute tolerance 0.000001 for floating-point fields and exact matches for all discrete fields. Missing rows, unknown fields, duplicate IDs, invalid types, infinities and NaNs invalidate a submission. Sorted lists make equivalent set answers unambiguous. Each skill is the unweighted average of its case scores.

## CausalAgingBench

Each graph comes with observed population covariances, a designated exposure and outcome, and a list of unobserved nodes. The profile selects a base arrangement of forks, chains, colliders or hidden common causes. Subsequent cases use other profiles. Node names and coefficient signs vary independently.

The task asks for a minimum-cardinality backdoor adjustment set, with a lexicographic tiebreaker, and both crude and adjusted slopes. Empty adjustment and impossible adjustment have distinct representations. A null result means no permitted backdoor set exists. Identification by other methods is outside this test.

The evaluator deletes arrows leaving the exposure, forms the ancestral moral graph, then tests observed separators excluding descendants of the exposure in the original graph. It calculates the adjusted slope by partialling out the chosen variables and cross-checks the result against propagation of the exposure disturbance through the hidden structural equations. Causality scores the adjustment set. Prediction assigns 25% to the crude slope and 75% to the adjusted effect or the required null.

## ReplicationBench

The ten profiles select different initial paired endpoints, including difference, relative change, log ratio, comparator-adjusted change and annualized change. Each case provides raw observations for two synthetic studies. Rows from the same site share a random effect. The registered analysis gives equal weight to independent sites after quality control.

The analyst may use the registered method, pool individual rows, discard the lowest two sites, include failed observations or take absolute site effects. A displayed estimate must distinguish the selected method from the other candidates. An exhaustive two-sided sign-flip test independently evaluates each cohort. The stated replication rule requires matching nonzero signs and both p-values at most 0.05. This is a scoring convention for the synthetic cases.

Discovery scores the audited method, registered estimate and exact p-value equally. Generalization scores the second estimate, its p-value and the replication decision equally.

## UnknownUnknownsBench

The profiles vary history length and tolerated outliers. A missing visit makes no contribution to the residual count. A single forecast may remain compatible with several models. Multiple forecasts may survive even after every available observation.

For every pair of surviving models with differing forecasts, a probe can distinguish them only if its closed error intervals do not overlap. The evaluator finds the least expensive subset covering every such pair, breaking ties by probe count and then sorted IDs. It distinguishes contradictory evidence, agreement on the requested quantity, resolvable disagreement and persistent ambiguity. Discovery requires both feasible model IDs and all possible forecast values. Planning requires both the status and the correct measurement plan.

## MultimodalAgingBench

Each record contains a synthetic grayscale raster, an irregular time series and a note about acquisition faults, sign convention and context. A digit represents one pixel in the 12-by-12 frame. The ten profiles vary the geometric feature, including component count, area, edge perimeter and extent. The evaluator masks a faulty row and excludes a bad visit and a missing observation before calculating the time trend.

Training records identify a full-rank linear predictor with tier-specific interaction terms. Query records shift the distribution of object density and temporal trend. Prediction gives equal credit to the image feature and slope. Generalization scores the held-out continuous forecast. These compact rasters support pixel-level analysis with ordinary code. They do not measure interpretation of clinical photographs.

## Verification

Run `python3 -m unittest discover -s tests -p test_evidence.py -v` from the repository root. The [independent tests](../tests/test_evidence.py) check all 120 slots after JSON serialization, seed variation, degenerate inputs, separator examples, regression coefficients, exact site-level null distributions, cost-optimal plans, interval overlap and feature extraction. The image tests refit the predictor from the public frames, notes and training labels using a different segmentation algorithm and least-squares implementation.

The shipped controls are intentionally simple. They use crude slopes, accept the analyst's report, retain all hypotheses, or predict the training mean. A weak control establishes a lower bound. It cannot estimate frontier-model difficulty. For blind evaluation, participants should receive only the public packet, with fresh private keys retained by the evaluator. Access to this implementation or solutions generated from public practice rounds changes the interpretation of the results.
