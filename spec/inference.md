# Inference suites

These three suites use fictional, dimensionless systems. Each has 30 design slots, with ten per tier. A fresh random world determines each instance. Public evidence and live observations are sufficient to build a solution. Release examples and local controls are for practice. Keep evaluator code, the private directory and the solutions inaccessible during blind runs.

## Interaction protocol

The host launches one JSONL session per interactive task. The participant receives the public packet, then an initial line with `ready` and `schema`. Send one JSON object per line. Invalid actions return `error` without consuming a decision or budget. Each action line, including its line ending, has a limit of 65,536 characters. The final line includes `answer`. Submit this object unchanged as the answer alongside a separate confidence. The discovery round supervisor records the answer receipt. Closing an unfinished session forfeits that blind instance.

### BlackBoxBioBench

Historical rows have the same control value for every channel. Exchanging channel weights leaves the passive observations unchanged. The task is to infer which channels matter by querying them separately or in mixtures. All contexts use one hidden simplex of channel weights. Context response curves vary. The last half of the test cases require extrapolation beyond allowable query amplitudes.

For a packet with eight channels a probe looks like this.

```json
{"probe":{"context":0,"controls":[0.35,0,0,0,0,0,0,0]}}
```

A valid probe returns a response and remaining budget. Submit `{"submit":{"mix":[...],"predictions":[...]}}` with one nonnegative weight per channel summing to one within 0.00001, and a finite number in [-100,100] per test case. The session appends all probes to the answer.

Prediction and transfer each use one minus the ratio of candidate RMSE to equal-weight RMSE, floored at zero. The equal-weight comparator knows the response curves. Causality measures one minus the total variation distance between channel mixtures. Efficiency multiplies the lower of the two forecast skills by a budget factor. Up to one probe per channel earns a factor of one. Each extra probe reduces it by 0.25. The maximum is four extra probes.

### DiscoveryMarathonBench

A single run lasts 50, 100 or 200 ticks. Epoch boundaries mark new hidden states and a new sensor library. Each candidate state predicts a different profile over time. Buy a sensor or wait, commit the current state estimate and forecast, and retain a short notebook entry. One example action is shown below.

```json
{"sensor":null,"state":0,"prediction":0.12,"note":"Await pending reading from tick 2"}
```

The reply contains the next tick, remaining budget and observations with original source ticks. A delay of two makes a purchase at tick zero usable for a tick-two action. Purchases late in an epoch may deliver readings during a later epoch. Missing readings are null. Source tick determines which library and state generated a reading. The final answer is the full action history, including notes. Text quality receives no separate score.

Prediction uses absolute error reduction relative to predicting the mean profile. Discovery is the fraction of correct state calls. Both start at the first scored tick in each epoch. Planning measures log reduction in the possible state count by that deadline, averaged over epochs. It considers the ideal partitions induced by delivered, non-missing sensor choices before accounting for flipped readings. This isolates sensor selection from decoding. Efficiency multiplies the lower of forecast skill and identification accuracy by the remaining fraction of the emergency reserve, capped at one.

### TheoryBench

Fit a low-complexity executable expression to a noisy, correlated training set. The grader evaluates the expression over unseen samples, independently varied features and paired single-feature changes. A model uses a bias and up to sixteen additive terms. All terms reference columns directly. The public operation map supplies each formula and arity. Coefficients and bias must be finite in [-50,50]. The evaluator interprets only predefined numeric operations.

```json
{"model":{"bias":0.1,"terms":[{"op":"interaction","args":[0,2],"coef":1.25}]}}
```

For each test distribution, credit measures relative RMSE reduction over the better of a linear ridge fit and a constant training-mean predictor. For paired changes the constant comparator predicts no change. Skill is floored at zero. Efficiency multiplies the lower of interpolation and transfer skills by the ratio of generating term count to submitted term count, capped at one. Equivalent expressions can receive full forecast credit.

## Reproduce the shortcut checks

Run from the repository root with Python 3.11 or later. No optional dependencies are required.

```sh
python3 -m unittest discover -s tests -p test_inference.py -v
python3 -m biotwinbench.discovery.inference_controls --seed 181
```

The controls see public fields and, where applicable, one live session's observations. The table reports a single practice draw for each slot under the discovery pass rule. These are developer controls, separate from blind model rankings.

| Suite | Control | Passes | Mean task quality |
|---|---|---:|---:|
| BlackBoxBioBench | Uniform mixture and linear interpolation, no probes | 0/30 | 0.0848 |
| BlackBoxBioBench | Isolated channel probes and polynomial interpolation | 30/30 | 1.0000 |
| DiscoveryMarathonBench | Fixed sensor order, updates from delayed replies | 0/30 | 0.3138 |
| DiscoveryMarathonBench | Adaptive balanced partitions | 30/30 | 1.0000 |
| TheoryBench | Linear ridge | 0/30 | 0.0000 |
| TheoryBench | Eight steps of matching pursuit | 5/30 | 0.4633 |

### Residual shortcuts and interpretation

The active suites test whether an agent can find and execute a sufficient algorithm. The polynomial response family permits one-channel calibration. The marathon includes reliable sensors enabling a balanced decision tree. An agent familiar with these recipes could reuse them on fresh seeds. TheoryBench exposes its operation dictionary, so a structured search can already solve some cases. Linear ridge earns zero incremental skill by construction. Future held-out families should test transfer beyond these assumptions, including alternative response laws, imperfect partitions and operations outside the fitted dictionary. These results do not establish biological validity or independent scientific discovery.
