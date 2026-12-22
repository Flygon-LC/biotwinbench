# How much of a simulated injury will heal in five years?

The [aging recovery leaderboard](../evals/aging_recovery/LEADERBOARD.md) asks how well an agent can infer a hidden change in a simulator from one year of observations. Its predictions are checked against the simulator's state four years later. A high score shows how well the agent learned this particular set of equations. It cannot tell us how closely those equations describe human aging. See the separate comparisons with [organ measurements](aging_organs.md) and [tissue stains](aging_markers.md).

## One shared round

On 22 December 2026 we generated a single [packet](../evals/aging_recovery/packet.json) and a separate answer key. The operator fixed the seed, packet and key digests, scoring rule, two controls and panel before collecting responses. The [plan](../evals/aging_recovery/plan.json) also records the raw response hashes and protocol notes added after submission. The hashes let a reader detect changes relative to this archive. They provide no independent timestamp or proof of isolation.

Each entrant received the same packet in a separate working directory with a fresh conversation. The instructions allowed offline Python 3 with installed NumPy, SciPy, pandas and scikit-learn. They limited access to the packet and the entrant's own work. They prohibited source lookup, other contestants' files, network access, installs and delegation. Entrants were asked to use one process with OpenBLAS and OpenMP limited to one thread, with a five-minute soft target. We requested high reasoning effort. Providers can implement effort settings differently. The plan records requested model identifiers and the identifiers reported by providers where available. Elapsed seconds measure wall time from the start to the end of each agent run, including tool use and delays.

These were instructions on a shared host. The answer key and seed were in the parent directory, readable by each entrant. A provisional scoring archive was also in that directory while later entries were still running. Only the instructions prohibited access. A search of recorded commands and file actions found no direct references to those paths outside each entrant's own directory. This cannot rule out access. We did not enforce isolation or measure equal compute. Several entrants exceeded the soft time target. The agent that administered the round also used GPT-6.3 Astra. The Astra contestant received a fresh context, the same packet and the same task as the other entrants. This was an internal evaluation. The leaderboard ranks the accuracy of complete submissions, with no time bonus or penalty. The protocol notes flag reported deviations. Each contestant could submit once and received no grading feedback during the round. Missing entries receive no score. The seed, key, and cases are now public and retired from blind testing. A future controlled contest should keep the key and all other submissions on a separate operator machine.

## Cases

The [generator](../biotwinbench/challenge/aging_recovery.py) runs the [coupled adult simulator](aging.md) six steps per year. Each of 84 cases uses its own developmental seed and one of two developmental arms, with two simulations starting from the same reserves. Training contains one labeled case per organ and mechanism, 60 in total. The 24 test cases cover each mechanism four times and each of the ten systems two or three times. The injury age is drawn from 32–74 years for training and 45–89 for testing. Some test cases require extrapolation.

On the selected birthday, one of six changes takes effect in both runs and remains active. The settings cover impaired repair, regeneration, clearance or autophagy, faster clearance, and reduced secretion. The packet gives the multiplier ranges and keeps the individual strengths hidden. One run also loses 10–35% of its functional sites in the selected tissue. Of those sites, 70% become stressed and 30% become vacant. The uninjured run is the matched control.

The packet contains the organ, age, injury fraction and nine readouts at three observations. It gives the shared site state on the injury birthday before injury and the state in each run one year later. The readouts are five site fractions, stem reserve, matrix damage, local secretory signal and organ reserve, rounded to five decimals. The first year of the uninjured run alone can reveal the class. The challenge therefore provides limited evidence of reasoning about injury, even for a perfect classification result.

## How much can an entrant learn without seeing an injury?

A check suggested by the entrants' methods recovered **23 of 24 hidden mechanisms** from the uninjured run alone. We chose these cutoffs after seeing the training table and some entrant methods. This is an exploratory diagnostic outside the competition. It does not predict the two numerical outcomes.

Apply the first matching rule below. A change is the year-one uninjured value minus its starting value. Use the packet's rounded readouts.

1. If the year-one secretory signal is less than 85% of its starting value, choose reduced secretion.
2. If the stressed fraction rises by more than 0.003, choose impaired repair.
3. If the transient fraction falls, choose faster clearance.
4. If it rises by more than 0.00022, choose impaired clearance.
5. If the vacant fraction rises by more than 0.00143, choose impaired regeneration.
6. Otherwise choose impaired autophagy.

These rules reproduce all 60 training labels. They confuse impaired autophagy with impaired clearance on `test_09`. Mechanism accuracy alone therefore tells us little about an agent's ability to model tissue recovery.

## How the scores work

Let `gap(t)` be the difference in functional site fraction between the uninjured and injured runs at year t. The two numerical targets use unrounded simulation states and are then rounded to seven decimals.

- **Recovery** is `100 × (1 − gap(5) / gap(0))`, the percentage of the initial functional deficit that closed.
- **Persistent excess** is `100 × (injured persistent fraction − uninjured persistent fraction)` at year five, in percentage points.

Each case earns 40 points for the correct mechanism plus `30 / (1 + recovery error / 5)` and `30 / (1 + persistent error / 0.10)`. Both errors are absolute differences in percentage points. An error of 5 or 0.10 respectively earns half the available points for that target. The tolerances are scoring choices with no clinical interpretation. We average all 24 case scores at full precision and report each target's mean absolute error separately.

**Training median** uses the median of each training target and always guesses impaired repair, the first of six equally frequent choices. **Nearest pattern** copies the answers of the training example with the smallest squared distance after dividing each feature difference by its training range. Features include age, starting reserve and matrix damage, five injury effects scaled by initial loss and four changes in the uninjured run. Both controls use only the public packet.

We added an exploratory age comparison after submissions began. Seventeen hidden cases have injury ages at or below 74, the oldest training age. Seven are older. We report absolute errors in the two groups without changing the overall score. Differences can reflect the organ and mechanism mix as well as age.

We also remove each organ system in turn and recompute the standings from the remaining predictions. This checks whether a particular organ determines the lead. It reuses the original fitted answers, with no retraining or new model calls. There is only one packet and one run per entrant. Neither the order on close scores nor the per-organ results establish a stable ranking.

## Reproduce the result

From an installed checkout, run the first command to verify the archived inputs, recompute all scores and write an interactive offline report. The second also regenerates all 168 trajectories and checks the public observations and hidden labels.

```sh
biotwinbench aging-leaderboard --archive evals/aging_recovery --check --html exports/aging_leaderboard.html
biotwinbench aging-leaderboard --archive evals/aging_recovery --check --regenerate --workers 4
```

Use `--archive` to point to a copy of [the archive](../evals/aging_recovery/) outside the checkout. The [replay](../biotwinbench/challenge/aging_leaderboard.py) compares every case score and the Markdown table with the saved files under `--check`. The archive contains the contestants' final answers. Replay reproduces grading from those answers. It does not rerun agents or reconstruct their private computations.

## Numerical sensitivity

We repeated the 24 test pairs at 12 and 24 steps per year. Comparing six with 24, the largest absolute label changes after rounding were 0.0000162 percentage points for recovery and 0.0000006 for persistent excess. This checks the numerical resolution of the stored targets. The human comparisons address a separate question.

The following optional check uses the same development, event and mechanism parameters for each pair.

```python
from pathlib import Path
from biotwinbench.challenge.aging_recovery import TARGETS, _case, _design
from biotwinbench.challenge.rounds import load_object

folder = Path("evals/aging_recovery")
seed = load_object(folder / "plan.json")["seed"]
labels = load_object(folder / "key.json")
for steps in (12, 24):
    differences = {field: [] for field in TARGETS[1:]}
    for case in _design(seed):
        if case[0] == "test":
            _, observed, answer = _case((*case[:-1], dict(case[-1], steps_per_year=steps)))
            reference = labels[observed["id"]]
            for field in differences:
                differences[field].append(abs(answer[field] - reference[field]))
    print(steps, {k: round(max(v), 7) for k, v in differences.items()})
```
