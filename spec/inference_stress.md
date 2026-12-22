# Stress variants for active and symbolic inference

Use `--stress` when creating a new discovery round. Stress replaces the recipes for these slots, retaining their metric names and the same external answer envelope. Report stress results separately. These fictional systems test composition, identifiability and extrapolation. A symbolic solver can exploit prior knowledge of the family.

## BlackBoxBioBench

Each channel weight changes as a function of a memory state. The command advances that state before the current reading. The public packet specifies the state recurrence, polynomial blending weights and two independent forecast sequences. Identify three to five distributions over channels, one for each anchor of the blend. An unknown quartic sensor maps the resulting scalar to a reading. A synchronized calibration history supplies nine points. General smooth responses outside this family need not be identifiable from those records.

One interaction session starts at `initial`. Each probe has a command in [0,1] and a vector of `width` controls in [-1,1]. Each probe costs one. Invalid actions leave both state and budget unchanged. Test sequences each restart at `initial`, independent of the live probe stream. Flatten predictions for sequence one followed by sequence two. Submit a matrix with `anchors` rows and `width` columns, rows nonnegative and summing to one within 0.00001. Prediction magnitudes must be at most 100.

### Exact JSONL example

Use a new practice directory for each run. The following shell pipeline sends two JSON objects to the host, each on its own line. The submission uses deliberately naive numbers to illustrate array dimensions.

```sh
python3 -m biotwinbench.cli discovery new trial --suites blackbox theory --slots 1 --stress --practice-seed 181
python3 - <<'PY' | python3 -m biotwinbench.cli discovery play trial blackbox-01-A
import json
print(json.dumps({"probe":{"command":0.6,"controls":[0.2,0,0,0,0,0,0,0]}}))
print(json.dumps({"submit":{"mix":[[0.125]*8]*3, "predictions":[0]*64}}))
PY
```

The host first reports readiness. Its first two lines on this example are

```jsonl
{"ready":"blackbox","schema":{"probe":{"command":"number","controls":"array length width"},"submit":{"mix":"anchors by width matrix","predictions":"flat array"}}}
{"response":0.5560748005674112,"remaining":26}
```

The last line has a single `answer` field. Preserve its content exactly, including `probes`, as the answer value for that slot. The round supervisor verifies this transcript against a private receipt on blind runs. Keep the evaluator directory inaccessible to participants. Relay only the public packet and interactive stream. The live protocol, unlike practice grading of reference fixtures, limits each task to one interaction.

For each sequence, forecast skill is relative RMSE reduction against a uniform-channel model that knows the sensor response. Anchor recovery averages one minus total variation distance. Efficiency credits the lower forecast skill, with full credit up to `anchors * width` probes and a one-third discount for each additional probe, to zero after three extras.

## TheoryBench

The model is a sum of weighted nonlinear projections plus a bias. Each nested term takes three distinct columns, computes `z = (x[i] + gain * x[j]) * x[k]` and applies a sine, hyperbolic tangent or signed square. The gain is one of the four values in the packet. A linear term takes one input with gain zero. The bounded interpreter permits at most sixteen terms, with bias and coefficients in [-50,50]. A valid answer value is

```json
{"model":{"bias":0.1,"terms":[{"op":"wave","args":[0,1,2],"gain":-0.5,"coef":1.4},{"op":"linear","args":[1],"gain":0,"coef":0.2}]}}
```

The scorer separately measures fit to new observations, extrapolation to independent features and prediction of single-feature changes. All three skills measure RMSE reduction against the better of a constant model and linear ridge. Compactness multiplies the lower interpolation and transfer skill by the generating term count divided by the submitted term count, capped at one.

## Feasibility and limitations

The following development controls use public inputs for symbolic fitting, or public inputs and one legal interaction stream for active identification. The hidden target is read only at evaluation. The seed here is passed directly to each recipe, so this check differs from a CLI round whose practice seed initializes a sequence of independent draws.

```sh
python3 -m unittest discover -s tests -p 'test_inference*.py'
python3 - <<'PY'
from statistics import fmean
from biotwinbench.discovery import inference_stress as s
for suite in ("blackbox", "theory"):
    count = 0
    for index in range(30):
        p, g = s.make(suite, index, 181)
        if suite == "blackbox":
            answer = s.identify(p, s.Session(p, g).step)
        else:
            answer = s.symbolic(p)
        metrics = s.evaluate(p, g, answer)
        skills = [v for k, v in metrics.items() if k != "efficiency"]
        count += min(skills) >= .6 and fmean(skills) >= .8
    print(suite, count)
PY
```

At this seed the active control solved 30 of 30 by calibrating the shared curve and solving for each channel across several memory states. The symbolic control solved 24 of 30 with greedy dictionary search and joint refitting. Several failures had strong interpolation but poor extrapolation. These developer checks show that a reusable algorithm can still solve active identification and that the symbolic search space is tractable. They do not estimate frontier model pass rates, justify scientific claims or establish that every symbolic draw has a unique minimal representation.
