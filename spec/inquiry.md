# Inquiry

In Inquiry 1–4 a model controls three inputs to a simulated system and observes one output. How much does yesterday's input matter? Which input triggers a change of behavior? Can the model design an experiment where its answer and a plausible alternative make different predictions? These are questions about a mathematical model. A pass gives no evidence of a biological discovery.

## Run one episode

For [hidden device discovery](#discover-a-hidden-device-in-inquiry-5), pass `--track inquiry-5`. The default is the eight-experiment `inquiry-4` track. Use the first command for a worked example with the included solver. Use the second to act as a contestant. The operator prints a packet as one JSON line and flushes each reply. Use a fresh process for each episode.

```sh
biotwinbench inquiry --seed example --reference
biotwinbench inquiry --seed example
biotwinbench inquiry --seed example --track inquiry-1 --reference
biotwinbench audit --inquiry
```

For a blind evaluation use `--seed-file` with a new, operator-only random seed, as in the [challenge guide](challenge.md). Relay only the packet and JSON lines between two isolated environments. Keep seeds, the generator, the solver, transcripts from other runs, and the option to restart a session away from contestants. The command itself provides no isolation. Record the packet ID, every accepted action and reply, the model and tool settings, the time allowance and any interruption. Keep invalid requests and transport errors in a separate operator log. If no action was accepted, omit the transcript and record the reason separately. Replay counts that episode as missing. Never reuse published seeds as hidden tests.

## Discover a hidden device in Inquiry 5

The packet tells a contestant how many states the device has and what its display shows at reset. It gives no transition diagram, candidate equations or training trajectories. Two states can look identical initially and still respond differently to the same next two commands. The contestant has to decide which histories to repeat and how to tell the resulting states apart.

```sh
biotwinbench inquiry --track inquiry-5 --seed example --reference
biotwinbench inquiry --track inquiry-5 --seed example
```

The device has 9–12 states. Each state displays either 0 or 1 and has one destination for each command 0, 1 and 2. Any state can reach any other. From reset, every state is within eight commands. Every pair differs in its display either immediately or after the same sequence of one or two commands. At least one pair requires two. The packet's `trial` value distinguishes public packets with the same state count and reset bit. The generator uses separate random streams for the trial identifier, transition rules and missing readings.

### Learning the rule

Send a line such as `{"run":[0,2,1]}`. Each experiment starts at reset, takes 2–12 commands and costs one of 120 runs. A possible reply is `{"id":0,"y":[1,null,0],"remaining":119}`. The device displays a bit **after** each command. One uniformly chosen reading per experiment is lost. The command still takes effect. A repeated experiment follows the same path and can lose a different reading. The operator accepts JSON integers only for commands, state indices and bits. A rejected run consumes neither a run nor a sensor draw.

The final object has exactly three fields. Its `model` contains `bits`, a list of one bit per state, and `next`, one three-element row per state. For instance, a row `[4,0,2]` at index 3 means command 0 takes state 3 to state 4, command 1 resets it and command 2 takes it to state 2. State 0 denotes reset. Its bit goes in `model.bits[0]` and is excluded from the forecasts. Choose the other labels freely. The `tests` field contains six distinct 48-command sequences from reset. The `forecast` field contains their six corresponding lists of 48 clean bits. All three fields together end the episode, including when their contents are invalid.

### Check a final object offline

The state count can change between episodes. Use each packet's own `states` value. A run below the maximum earns no bonus. The final action is recognized by the exact top-level key set `model`, `tests`, `forecast`, in any order. The operator rejects other key sets without closing the episode. Once a final action is recognized, even a wrong array length ends the episode.

The operator can supply [the standalone format checker](../biotwinbench/challenge/inquiry5_format.py) alongside the public packet. Copy those two files into the contestant directory. Before submitting, run

```sh
python3 inquiry5_format.py packet.json answer.json
```

This command checks the packet digest, field names, dimensions and integer ranges locally. It spends no runs and sends no answer. It cannot verify experimental evidence, correctness, distinct tests or detection of alternatives. The grader checks behavioral equivalence directly. No extra points are awarded for satisfying individual generator constraints.

For example, this Python snippet builds a correctly shaped but deliberately poor answer. It illustrates the wire format. Its constant predictions and self-loops will fail the grade.

```python
import json
from pathlib import Path

n = json.loads(Path("packet.json").read_text())["states"]
example = {
    "model": {"bits": [0] * n, "next": [[i, i, i] for i in range(n)]},
    "tests": [[i // 3, i % 3] + [0] * 46 for i in range(6)],
    "forecast": [[0] * 48 for _ in range(6)],
}
Path("answer.json").write_text(json.dumps(example))
```

### What the grader verifies

* **Mechanism** checks every possible command history. Starting from both reset states, follow each command in both machines together. Compare the two displayed bits at every reachable pair. With n states this visits at most n² pairs, even for histories of unbounded length. An arbitrary renaming of nonreset states can pass.
* **Evidence** requires the active experiments to traverse all 3n transitions, including steps with lost readings. Proposed tests cannot fill a gap in this record.
* **Design and forecast** require six distinct future experiments and all 288 predicted bits correct. Training runs end after at most 12 commands.
* **Falsification** checks every alternative formed by redirecting one transition and leaving everything else fixed. There are 3n(n−1) alternatives, including those that break connectivity, reachability or two-command distinguishability. Each must differ from the true device on at least one forecast bit. Merely visiting every transition can miss a wrong destination that has the same display.

The [reference learner](../biotwinbench/challenge/inquiry5_reference.py) uses only the public packet and experiment replies. It records continuations of each observed history, looks for conflicting displays and requests experiments to distinguish remaining candidates. Once it has a full set of distinguishable states, it can assign each transition to its only consistent destination. The [test designer](../biotwinbench/challenge/inquiry5_design.py) simulates redirections on the learned machine and searches for short continuations that expose them. It combines several such checks in each prospective test.

The [calibration](../evals/inquiry_calibration.json) tests 50 fixed seeds. Negative controls remove all active evidence, flip the reset display, redirect a transition, change a forecast bit, duplicate a test or submit distinct but uninformative tests with correct forecasts. A reference run can still exhaust the experiment budget or need a longer command sequence than the 12-step limit allows. The CLI exits with an error in those cases. The grader and experiment budget stay the same for every participant. Performance measures discovery within this finite class of devices.

The [retired pilot](../evals/PROCEDURAL.md#hidden-device-pilot) used the original packet text. Its plan specifies `packet_revision` as `pilot` so the original packet IDs replay exactly. The live packet now names the five checks, reminds entrants to read the state count for every episode, and defines when a final submission closes the session. Dynamics, budget and grading are unchanged.

```sh
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry5_pilot
```

Replay also reports `passes_by_run_count`. It counts successful submissions using at most 30, 60, 90 or 120 runs. These cumulative counts describe resource use after the pilot. A contestant facing a shorter budget from the start might choose a different strategy. The grade still uses the original budget of 120 runs.

The design comparison keeps the reference learner's observations, gives the designer the correct machine and supplies perfect predictions. Six independent uniform random tests per device exposed every single redirection on **6 of 50** devices. On average they missed 12 alternatives per device. The reference designer passed on all 50. This comparison isolates the value of choosing tests after learning the machine. The random designs are scored separately from deliberately invalid submissions.

## Noisy discovery in Inquiry 3 and 4

The operator accepts one JSON object per line. A run sends `{"run": X}` where X is a 16 by 3 array with all entries in [−1,1]. It returns `id`, `y` (16 sensor readings) and `remaining`. IDs begin at zero. Every run resets the hidden system. Each contestant may use offline computation, including its own mock simulator. Each run consumes one experiment even if the contestant loses the reply. Save each result before continuing. Malformed requests without a recognized action produce an error and consume no experiments. The first final object ends the session. Do not wrap it in another object.

| Feature | Inquiry 3 | Inquiry 4 |
|---|---|---|
| Active runs | 12 | 8 |
| Passive data | Four random constant inputs | Four zero-input traces |
| Independent uniform sensor noise | ±0.003 | ±0.006 |
| One extra sensor error per trace | ±0.09 | Random sign and magnitude from 0.025 to 0.08 |
| Grading target | Clean predictions | Clean predictions |

The system starts off. A hidden input controls a switch that retains its state between two thresholds. Switching requires one or two consecutive qualifying readings. The switch updates before the current output. Three independently delayed inputs can each enter as a single sample, the average of two samples, or half their difference. Another unknown selects which delayed signal interacts with each current input. This yields 2,187 possible filter and interaction arrangements before identifying the switch. Each state also has 11 unknown coefficients, including feedback from the preceding clean residual.

The output adds a known positive or negative offset to the residual. The offset makes the switch state observable through the sign even under the allowed noise. Each sensor error is added after the clean update. The closed-loop system never sees the measurement error. The header packet gives the complete equations, coefficient order and ranges. The task tests identification within a specified family, with unknown structure and coefficients.

### Evidence and forecasts

The contestant must collect observations that distinguish each switching threshold from its legal neighbors. A qualifying experiment causes a different switch state at some step when just one threshold changes by one grid unit. Proposing a future test cannot supply that evidence.

Submit one final object with `model`, `tests` and `forecast`. The model includes the gate, dwell, positive on and off threshold magnitudes, three lags, three filter modes, interaction shift, and two flat arrays of 11 fitted coefficients. The four prospective experiments form two pairs. The first pair differs only in the last gate input and must separate switching on from staying off. The second pair similarly tests switching off. All four must be new and distinct by exact row comparison. Every single change to one lag, one mode or the interaction shift must change some clean prediction across those tests by at least 0.025.

The grader checks all discrete settings, threshold evidence and test design. It also scores four sets of errors against clean signals, separately. These are the four submitted forecast arrays, recursive model predictions on all observed inputs, model predictions on the four proposed experiments, and model predictions on eight hidden 32-step sequences. Each set must have pooled root mean square error at most 0.012 and largest absolute error at most 0.055. A model can pass without reproducing exact coefficients. These limits apply to signal units.

### Reproduce the audits

```sh
biotwinbench inquiry --track inquiry-3 --seed example --reference
biotwinbench inquiry --track inquiry-4 --seed example --reference
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry3_pilot
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry4_pilot
```

The [reference solver](../biotwinbench/challenge/inquiry3_reference.py) identifies the switch with signed inputs, narrows grid intervals with successive ramps, and collects varied inputs for fitting. In Inquiry 4 it searches both threshold ranges within the same run. It screens candidate structures, suppresses likely sensor errors and refits using simulated feedback. The public solver is a heuristic. Its success on a finite set does not establish solvability for every seed.

[Calibration results](../evals/inquiry_calibration.json) cover 50 seeds per track. For each noisy track the seven controls per seed include a corrupted forecast, no active evidence, a duplicated test, adjacent on and off thresholds, the relay without residual dynamics, and a wrong lag indistinguishable under constant inputs. Actual [contestant results](../evals/PROCEDURAL.md#noisy-inquiry-pilots) remain separate.

## Inquiry 2 protocol

For the noiseless second protocol, use `--track inquiry-2`. Four passive 16-step records have constant input. For any lag, the delayed inputs on those records equal the current inputs. Even a perfect fit therefore cannot identify the delays.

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

## What a pass on Inquiry 2 establishes

The solver must recover a member of a disclosed, noiseless family. The [reference](../biotwinbench/challenge/inquiry2_reference.py) uses six experiments balanced on both sides of every possible switch. For fixed delays and gate, multiplying through by the denominator makes the unknown coefficients enter linearly. The solver tests 81 structures. Each subsequent experiment makes 16 comparisons that can divide the remaining threshold range into 17 intervals. Three adaptive experiments suffice because 17³ exceeds 4,095. The solver checks the proposed tests against each alternative before submitting.

The [calibration](../evals/inquiry_calibration.json) uses 50 public seeds per version. Controls include a different delay that perfectly reproduces passive observations. Other controls remove the threshold evidence, change a forecast, collapse the ordering test or shift the threshold. Each begins with an otherwise successful solution. Passing this audit shows solvability and rejection of those specific controls. A strong contestant can also solve the underlying algebra. This benchmark does not measure discovery of arbitrary equations, measurement noise, or the quality of a scientific explanation.

## Pilot and replay

The original `inquiry-1` has one shared delay, a known switch at zero, and eight experiments. It checks a pair of completed experiments with equal endpoints and equal multisets of rows. It checks explanation length only. It remains available for [replay](../evals/PROCEDURAL.md#inquiry-pilots). The second version replaces that length check with prospective tests and predictions. After the second pilot, packet text clarified the branch arrays and the evidence window. Its original packet IDs are preserved with `packet_revision` set to `pilot` in the retired plan. Dynamics and scoring are unchanged.

```sh
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry_pilot
python3 -m biotwinbench.challenge.inquiry_replay evals/inquiry2_pilot
```

Each archive holds a plan with retired seeds, packet IDs and transcript hashes, one JSON Lines file per recorded episode and a summary. Replay checks the complete inventory against the plan, regenerates the packet and applies every action to a fresh operator. It rejects mismatched replies, duplicate keys and actions after closure. A digest checks consistency with the published plan. It cannot prove isolation, authorship or time of submission. Missing logs and unfinished episodes are distinct from submitted failures.
