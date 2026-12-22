# Frontier Transfer results

**Two frozen programs passed 25 and 13 of 100 unseen fictional systems.** Their only passes came from paired contrasts. This is evidence of a challenge in the other three families. It does not establish their ranking or show how much either model could improve with more time. The [earlier composite](../discovery_v1/README.md) and these pass counts use different tasks, scales and protocols.

## Five fresh packets

Each program made 9,600 predictions. It had to reduce RMSE by at least 25% compared with the strongest generic baseline in each of two unfamiliar settings. The [protocol](../../spec/frontier.md) specifies all four controls. [Full results](summary.json) include sensitivity to the cutoff.

| Program | Paired contrasts | Instrument | Memory | Transport | Passed |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 Sol | 25/25 | 0/25 | 0/25 | 0/25 | 25/100 |
| Claude Opus 5.5 | 13/25 | 0/25 | 0/25 | 0/25 | 13/100 |
| Developer fits with knowledge of the mechanism family | 25/25 | 25/25 | 25/25 | 25/25 | 100/100 |

Sol's program beat the best comparator by any positive amount in both settings on 39 systems. Opus's did so on 36. At a 10% threshold, the counts were 27 and 24. The median skill on the weaker setting was slightly negative for both programs. A zero pass count in a family can conceal partial progress.

The developer fits know which structural assumptions to use. They estimate the parameters from the same public examples without reading seeds or test labels. They also passed [64 practice systems](calibration.json). These controls show that strong predictions are possible given the right assumptions. They do not establish that the public descriptions uniquely identify those assumptions. The generic controls are included in the denominator, so their failure to beat themselves provides no independent evidence of difficulty.

## What happened during collection

1. In the [initial pilot](pilot/results.json), fresh model sessions received the same public file and instructions to work locally without source access or feedback. Both returned valid predictions for all 20 systems. Host contention interrupted refinement. The Opus submission contained only its ridge baseline. The Sol file contained its initial regression predictions. Both scored 0/20. This pilot is excluded from the table. The sessions shared a host, with instruction-based isolation and a soft time target.
2. The two sessions had written more complete programs before the interruption. We reviewed and froze their source files without changing the predictions code. The initial scores were already known to the operator. Neither author received grading feedback. We ran the programs offline, sequentially and single-threaded, on [one fresh packet](frozen/results.json) before deciding to repeat on [four](frozen2/results.json) [more](frozen3/results.json) [fresh](frozen4/results.json) [packets](frozen5/results.json). All five were retained. Their results describe transfer by the same programs, not five independent model attempts.
3. Sol's programs used signed response contrasts, calibrated landmarks, lagged interactions and circular-motion features, followed by kernel selection on training splits. Opus used random saturating features and regularized regression with family-specific transformations. Test covariates were visible. Test labels were withheld. Shared generator families limit independence across systems.

## Replay

Run these commands from the repository. Replay recalculates scores from saved forecasts and the original synthetic cases without executing participant code.

```sh
python3 -m biotwinbench.cli discovery frontier replay evals/frontier_v1/pilot
python3 -m evals.frontier_v1.verify > /tmp/frontier-summary.json
diff -u evals/frontier_v1/summary.json /tmp/frontier-summary.json
python3 -m unittest discover -s tests -p 'test_frontier*.py'
```

The compressed source record [frozen-programs.json.gz](frozen-programs.json.gz) contains the original program text keyed by relative path. [File hashes](frozen-solvers.sha256) identify the sources. Treat participant code as untrusted. The original executions used separate directories containing only the programs and public packet. Opus ran final.py. Sol ran fit.py followed by refine.py. No reference program, earlier submissions or private keys were supplied to the fixed programs. Numerical dependencies included NumPy, SciPy and scikit-learn. The scorer itself uses the standard library.

These mathematical systems are synthetic. For genuine prospective evidence, see the [partner pilot](../../spec/prospective_pilot/README.md).
