# Inquiry

A model controls three inputs to a simulated system and observes one output. How much does yesterday's input matter? Which input triggers a change of behavior? Can the model design an experiment where its answer and a plausible alternative make different predictions? These are questions about a mathematical model. A pass gives no evidence of a biological discovery.

## Run one episode

Use the first command for a worked example with the included solver. Use the second to act as a contestant. The operator prints a packet as one JSON line and flushes each reply. Use a fresh process for each episode.

```sh
biotwinbench inquiry --seed example --reference
biotwinbench inquiry --seed example
biotwinbench inquiry --seed example --track inquiry-1 --reference
biotwinbench audit --inquiry
```

For a blind evaluation use `--seed-file` with a new, operator-only random seed, as in the [challenge guide](challenge.md). Relay only the packet and JSON lines between two isolated environments. Keep seeds, the generator, the solver, transcripts from other runs, and the option to restart a session away from contestants. The command itself provides no isolation. Record the packet ID, every accepted action and reply, the model and tool settings, the time allowance and any interruption. Keep invalid requests and transport errors in a separate operator log. If no action was accepted, omit the transcript and record the reason separately. Replay counts that episode as missing. Never reuse published seeds as hidden tests.

## Protocol

The default is `inquiry-2`. Four passive 16-step records have constant input. For any lag, the delayed inputs on those records equal the current inputs. Even a perfect fit therefore cannot identify the delays.

1. Submit up to nine lines of the form `{"run":X}`. Replace `X` with 16 rows of three numbers in [−1,1]. Each experiment starts from zero output. If a delay reaches before the first input, use the first input. A successful reply includes a zero-based `id`, all 16 output values in `y`, and the number of experiments `remaining`. Invalid experiment requests return an error without spending a run.
2. Identify which input controls a switch, its integer threshold on a grid of 4,095 possibilities and a delay of 1–3 steps for each input. Submit the two response laws as flat arrays of 43 numbers. The packet specifies all coefficient ranges and term order. The threshold and its immediate neighbors must be distinguishable by branch choices on the passive or completed traces.
3. In the same final message propose three **unseen** experiments and commit to their final outputs. A and B have identical endpoints and the same input rows in different orders. C repeats A with a one-grid change to the final input across the threshold. A must differ from both B and C by at least 0.02 in final output. Each single-delay alternative and each adjacent threshold must also differ from the truth by at least 0.02 on one or more of these three tests.
4. The operator also simulates eight withheld 32-step experiments. At each step the submitted model consumes its own preceding prediction. All predictions, including the three committed forecasts, must have absolute error at most 0.00001. One recognized final submission closes the episode, including a malformed coefficient array. An incomplete episode returns a nonzero exit code.

The following Python example records a complete successful episode using only the public interface for the solver.

```python
from biotwinbench.challenge.inquiry2 import Inquiry2
from biotwinbench.challenge.inquiry2_reference import solve

lab = Inquiry2("example")
history = []

def send(action):
    result = lab.step(action)
    history.append({"action": action, "result": result})
    return result

answer = solve(lab.packet(), lambda rows: send({"run": rows}))
print(send(answer))
```

## What a pass establishes

The solver must recover a member of a disclosed, noiseless family. The [reference](../biotwinbench/challenge/inquiry2_reference.py) uses six experiments balanced on both sides of every possible switch. For fixed delays and gate, multiplying through by the denominator makes the unknown coefficients enter linearly. The solver tests 81 structures. Each subsequent experiment makes 16 comparisons that can divide the remaining threshold range into 17 intervals. Three adaptive experiments suffice because 17³ exceeds 4,095. The solver checks the proposed tests against each alternative before submitting.

The [calibration](../evals/inquiry_calibration.json) uses 50 public seeds per version. Controls include a different delay that perfectly reproduces passive observations. Other controls remove the threshold evidence, change a forecast, collapse the ordering test or shift the threshold. Each begins with an otherwise successful solution. Passing this audit shows solvability and rejection of those specific controls. A strong contestant can also solve the underlying algebra. This benchmark does not measure discovery of arbitrary equations, measurement noise, or the quality of a scientific explanation.

## Pilot and replay

The original `inquiry-1` has one shared delay, a known switch at zero, and eight experiments. It checks a pair of completed experiments with equal endpoints and equal multisets of rows. It checks explanation length only. It remains available for [replay](../evals/PROCEDURAL.md#inquiry-pilots). The second version replaces that length check with prospective tests and predictions. After the second pilot, packet text clarified the branch arrays and the evidence window. Its original packet IDs are preserved with `packet_revision` set to `pilot` in the retired plan. Dynamics and scoring are unchanged.

```sh
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry_pilot
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry2_pilot
```

Each archive holds a plan with retired seeds, packet IDs and transcript hashes, one JSON Lines file per recorded episode and a summary. Replay checks the complete inventory against the plan, regenerates the packet and applies every action to a fresh operator. It rejects mismatched replies, duplicate keys and actions after closure. A digest checks consistency with the published plan. It cannot prove isolation, authorship or time of submission. Missing logs and unfinished episodes are distinct from submitted failures.
