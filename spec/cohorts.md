# Forecasting and cohort transfer

The discovery track has three cohort suites, each with 30 task slots. Each slot has a different focus within its tier. A new seed changes the generated world or the retrospective analysis. Two forms of the same task test transfer to another instance.

| Suite | Discovery, slots 1–10 | Research, slots 11–20 | Breakthrough, slots 21–30 |
|---|---|---|---|
| WholeHumanBench | 20 years, known graph, 5 plans | 30 years, hidden graph, noisy incomplete observations, 7 plans | 40 years, more hidden edges, twice as much noise and missingness, 9 plans |
| PopulationTwinBench | 100,000 weighted twins, 10th percentile | 500,000 weighted twins, 5th percentile, 2 corrupted readings | 1,000,000 weighted twins, 1st percentile, 4 corrupted readings |
| FutureBioBench | Single-marker transfer | Two-marker composite | Three-marker composite with a nonlinear interaction |

Each packet gives an ordered schema. Submit `prediction` and `generalization` as arrays of finite numbers, using the names in the schema to determine order. Where present, `choice` is a zero-based integer selecting one of the supplied plans. All reserves, probabilities, and utility weights in the simulation are fictional. No score predicts a person's health or establishes clinical utility.

## WholeHumanBench

Each hidden network has a directed path through all ten systems and additional cross-links. In the two higher tiers the feedback follows one hidden nonlinear response among three or six candidates. A solver can estimate annual losses and feedback from paired measurements, discard missing responses one system at a time and roll the estimated process forward. Missing measurements and independent Gaussian noise appear only in the calibration set. Noise makes several nearby parameterizations plausible. Scores use the latent trajectories. The state transition always uses the entire previous state, so an in-place update introduces spurious dependence on the system order.

The first forecast follows an unforced trajectory. The transfer forecast begins at a different state with new time-localized shocks. A solver must also evaluate each zero-sum redistribution in that second environment. The objective balances a focal system, the weakest system and the average reserve. Both prediction vectors include mid-horizon and final states. The transfer vector appends utility for every alternative. The baseline assumes the starting level persists and selects the first plan.

## PopulationTwinBench

The simulator uses a finite mixture of 64, 96 or 128 distinct profiles with exact integer multiplicities per panel. The largest panel represents one million people without simulating a million independent histories. Increasing the number of represented people does not increase the statistical sample size to one million.

The transfer panel shifts the feature support and raises the rare-group share from 2% to 5%. Each slot assigns different weights to average and rare-group results. Higher tiers include a latent interaction selected from two or four candidate features. A hidden nonlinear response can become important when markers move beyond the calibration range. Estimate the response from examples with latent Gaussian measurement noise and unlabelled corruption, then estimate the distribution for the two panels at zero allocation. To evaluate the nine plans on the shifted panel, compute the weighted mean, lower quantile, median, upper quantile, share below the floor and rare-group mean. Quantiles use the smallest value whose cumulative mass reaches the requested fraction. The floor comparison excludes exact equality. A constant baseline uses the unweighted mean calibration response and the first plan.

## FutureBioBench

Inputs come from the [ClinicalTwinBench provenance record](../benchmarks/clinical_longitudinal/data/PROVENANCE.json) and its [earlier](../benchmarks/clinical_longitudinal/data/clin01_nhanes_train_2011_2012.tsv) and [later](../benchmarks/clinical_longitudinal/data/clin01_nhanes_test_2015_2016.tsv) NHANES-derived panels. The code reads baseline columns only. The public packet contains aggregate statistics and no participant identifiers. All feature centering, scaling and historical summaries use 600 earlier observations. Only the private scoring stage reads the 180 later observations. The two selected samples differ in their composition and the later panel includes measurement perturbations.

Forecast the later mean, median, upper quantile and threshold exceedance share under two sets of stratum weights. One mix preserves the earlier sample's demographic composition. The other upweights a selected stratum. Seeded choices vary the age boundary, marker combinations, probabilities, weights and threshold. The baseline carries the earlier summaries forward. An unchanged distribution can sometimes be a good forecast.

This is retrospective cross-sectional transfer. The original data are public and may have been seen during training. Isolate evaluators from the source repository and prohibit lookup. The reference is the realized later sample, an oracle for grader checks. Sampling variation precludes perfect inference in general. Repeated variants reuse the same cohorts and cannot provide independent evidence of new biological discoveries. A prospective claim requires a separate future release with independent data custody.

## Scoring and checks

Each coordinate receives `max(0, 1 - absolute_error / scale)`. Each forecast dimension averages its coordinate scores. These error scales are benchmark design choices.

| Suite | Error scales in output order |
|---|---|
| WholeHumanBench | 0.035 per reserve and 0.02 per plan utility |
| PopulationTwinBench | 0.025, 0.035, 0.03, 0.035, 0.03, 0.035 and 0.02 per plan utility |
| FutureBioBench | 0.15, 0.19, 0.32 and 0.065 for each mix |

The planning dimension is achieved utility above the minimum divided by the available utility range. A tie across all plans scores one. Scoring rejects invalid shapes, non-finite numbers, booleans, infeasible ranges, inconsistent quantile order and invalid action indices.

Run `python3 -m unittest discover -s tests -p test_cohorts.py -v`. The [tests](../tests/test_cohorts.py) recover both synthetic systems from public data, check exact population counts, exercise malformed answers and replace every later measurement to verify that no future value changes the public packet or baseline. The public-only solvers are positive controls for feasibility. Noisy settings admit uncertainty, so the checks require useful approximate forecasts rather than exact reconstruction. Models that can access the test code can copy them, so use isolated, packet-only evaluation.
