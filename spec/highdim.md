# High-dimensional trajectory stress test

This standalone numerical exercise asks how well a predictor can transfer from sparse observations to two possible futures. Its systems are fictional. A node is a scalar in a bounded dynamical system. It does not represent a validated biological measurement. The exercise contributes no points to the main composite.

## What is hidden

Each of 28 simulated individuals contains **2,048 continuously varying nodes in ten coupled groups**. Node indices are zero-based. The group is the index modulo ten. Nodes have distinct drift rates, exchange information with neighbors and respond to delayed signals from another group in a hidden directed cycle. Group feedback is nonlinear. A participant sees 50 noisy node readings at each of years 0, 3, 6 and 9. That covers about 2.4% of nodes at each observed time. Selection changes between observations.

The forecast asks for group means 10, 20 and 30 years after year 9. Return both a control prediction and a signed difference between the alternative and control trajectories. The alternative introduces an abstract delayed forcing with opposing signs across groups. The two trajectories for each twin share their starting state, latent trait, individual node drifts and future exogenous noise. The forcing begins after a lag of three to six years.

| Panel | Individuals | Information after year 9 |
|---|---:|---|
| Observational | 12 | One assignment and its realized group means |
| Paired calibration | 8 | Control means and signed differences for each twin |
| Shifted test | 8 | Hidden. Only the evaluator receives the targets |

A latent trait influences both assignment and drift in the observational panel, creating confounding. The test trait distribution shifts upward. The paired calibration data make a direct contrast possible without assuming that observational assignment is random. The hidden noise and sparse histories make perfect forecasts implausible.

## Run a round

Only Python's standard library is needed. For a practice round from the repository root, use a new output directory.

```sh
python3 -m biotwinbench.discovery.highdim new exports/highdim-demo --practice-seed 93
python3 -m biotwinbench.discovery.highdim baseline exports/highdim-demo/public/packet.json > exports/highdim-entry.json
python3 -m biotwinbench.discovery.highdim grade exports/highdim-demo exports/highdim-entry.json
```

Omit `--practice-seed` for a blind round. Give the participant only a copy of the public packet, with no access to the generator or evaluator directory. The evaluator retains the packet and key. Grading freezes the first structurally valid blind submission and permits an identical regrade. The checksums detect accidental content changes. They cannot protect data if the participant controls the evaluator.

Each entry contains the packet ID and a predictions map keyed by the eight test IDs. Each prediction contains a `control` vector of 30 numbers between zero and one and a `difference` vector of 30 numbers between minus one and one. The first ten numbers are groups 0 through 9 at the first forecast horizon, followed by the two later horizons in the same order.

## Controls and interpretation

The default baseline adds mean historical change from the paired calibration panel to each test twin's last observed group means and transfers the paired mean difference. The `--persistence` alternative freezes those last readings and predicts no change between arms. The `--observational` alternative retains the control forecast but estimates differences by comparing factual group averages across the two observational assignments. It falls back to zero difference if either assignment is absent.

Scores report mean absolute error separately for each output, equally weighting each twin, horizon and group. Skill is one minus the ratio of candidate error to paired-trend error. A negative value indicates higher error. The diagnostic uses the observational control as the candidate.

| Seed 321 control | Control-state error | Signed-difference error |
|---|---:|---:|
| Persistence | 0.08293 | 0.13131 |
| Paired trend | 0.09237 | 0.02244 |
| Observational contrast | 0.09237 | 0.21840 |

The paired control improved the difference forecast in this draw while persistence had lower control-state error. The eight test twins are the independent units. Repeated forecasts for the same twin do not create additional independent samples. These results from one synthetic draw are for software validation only.

```sh
python3 -m biotwinbench.discovery.highdim diagnostic --seed 321
python3 -m biotwinbench.discovery.highdim replay evals/discovery_v1/highdim.json
python3 -m unittest discover -s tests -p test_highdim.py -v
```

The [archived diagnostic](../evals/discovery_v1/highdim.json) records the public practice seed and fingerprints. Replay regenerates the world and compares the full report. Keep the packet and key for blind runs because their random seeds are never published.
