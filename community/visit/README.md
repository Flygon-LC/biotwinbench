# Try BioTwinBench locally

From the repository root, run these commands with Python 3.11 or newer. The simulator example and score replay use only the standard library.

```sh
python3 -m biotwinbench.cli visit --example
python3 -m biotwinbench.cli visit --check
```

The first command shows invented observations and forecasts the next clinic visit. The second checks the ten-test [leaderboard](../../evals/visit/LEADERBOARD.md). For a different numerical example, save this invented case as `case.json` locally.

```json
{"age":68,"sex":2,"first":[25,42,21],"second":[24,41,22]}
```

Use `python3 -m biotwinbench.cli visit --forecast case.json`. Each visit lists grip strength, subtotal lean mass and subtotal fat in kg, in that order. Age is at the first visit. Sex codes 1 and 2 are the original study codes. See the [data notes](../../spec/extension_people.md) for their interpretation. The step length represents a nominal study wave. The model has been checked only for one step in the study setting. This is a research demonstration. Keep personal or clinical data out of contributions.

## Try a different combination of forecasts

```sh
python3 -m biotwinbench.cli visit --init my-visit
(cd my-visit && python3 -B visit_engine.py)
python3 -m biotwinbench.cli visit --submission my-visit/answer.json
```

Edit the weights in `my-visit/answer.json` using the [instructions](../../evals/visit/INSTRUCTIONS.md). Then repeat the last two commands. The first score uses development summaries. The last command scores the published test moments without assigning a rank. The starter uses only the calibrated simulator. Compare the matched fit by moving its unit weight from position seven to position eight for all three outcomes.

For a reproducible contribution, include only your answer and a short description of how you chose the weights. Disclose any use of published test results. See [what the checks measure](../../spec/visit_results.md).
