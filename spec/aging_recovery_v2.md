# Which changes can a model infer from one year of tissue recovery?

[Round 2 leaderboard](../evals/aging_recovery_v2/LEADERBOARD.md) · [Public results](https://labs.flygonlc.com/aging/bench#recovery-v2) · [Case scores](../evals/aging_recovery_v2/results.json)

In the [first round](aging_recovery.md), a rule chosen after seeing training data and some entrants’ methods identified 23 of 24 hidden changes using only the uninjured trajectory. This time we withheld both year-one trajectories. Entrants received the initial state and the **injured minus uninjured difference** one year later. They had to identify the hidden change and estimate two outcomes four years beyond that observation. We also switched on [immune workload and replicative stress](aging_feedback.md) and drew new cases. With three changes at once, differences between rounds cannot tell us the effect of masking alone.

## Cases and observations

The [packet](../evals/aging_recovery_v2/packet.json) contains 60 labeled examples, one for each pairing of ten systems and six mechanisms, followed by 24 held-out cases. Each mechanism occurs four times in the test set. Each organ system occurs two or three times. Entrants knew the mechanism counts and could use the entire set of unlabeled inputs together. Five test injuries occurred above age 74, the oldest training age.

The [generator](../biotwinbench/challenge/aging_recovery.py) runs each case twice from the same developmental draw at six integration steps per year. Each case has a separate seed. Starting on the injury birthday, both runs share one persistent change to repair, regeneration, clearance, secretion or autophagy. Clearance can change in either direction. The packet gives ranges for the multipliers. In one run a single injury moves 10–35% of the selected tissue's functional sites into the stressed and vacant pools in a 70 to 30 split.

Each observation contains five site fractions, stem reserve, matrix damage, secretory signal and organ reserve. We calculate the year-one differences before rounding to five decimal places. Neither the local workload nor the replicative stress state is directly visible. The birthday values precede the injury and any integrated effects of the change.

## Points and controls

Let the functional gap at each age be the uninjured fraction minus the injured fraction. Recovery is the percentage of the original gap closed at five years. Persistent excess is the five-year difference in persistent site fractions, injured minus uninjured, in percentage points. Targets use unrounded states and are stored to seven decimal places.

A correct mechanism earns 40 points. For absolute errors `r` in recovery and `p` in persistent excess, both in percentage points, the two numerical awards are `30 / (1 + r/5)` and `30 / (1 + p/0.10)`. The ranking uses the full-precision arithmetic mean of all 24 scores. Ties share a rank. Missing submissions receive no score.

* **Training median** always picks impaired repair and uses the training median for each outcome.
* **Nearest pattern** copies a training answer. It uses age, initial reserve and matrix damage, plus the nine one-year differences divided by the initial functional loss. It divides feature differences by their training ranges and minimizes the sum of squares.

We also report errors separately for the 19 and five injuries within and above the training age range. The groups have different mixes of organs and mechanisms. We re-rank the same submissions ten times, omitting one system each time. The [evaluation plan](aging_feedback_plan.md) specified both checks. These overlapping subsets provide no independent replications.

## How the pilot ran

The operator recorded the [packet and key digests, panel, instructions and controls](../evals/aging_recovery_v2/commitment.json) before collecting responses. The key and seed stayed off the shared filesystem until the entrants had finished. Each entrant worked from an identical packet in its own folder and a new conversation, without score feedback. The instructions forbade access to other folders, the project, external data, the internet and other agents. Folder isolation was by instruction on one host. We cannot independently prove compliance or equal compute.

We requested high effort and one process with one OpenBLAS and OpenMP thread. The five-minute target was soft. Four of the seven runs exceeded it. Elapsed times in the [recorded settings](../evals/aging_recovery_v2/plan.json) include tool and provider delays. A missing reported model ID means the provider supplied no separate execution ID. Opus reported using multiple threads for about 23 seconds during an exploratory run and one thread for its final fit. The administrator also used GPT-6.3 Astra. Its contestant had a fresh context and the common task. A separate Opus 5.6 session reviewed the software before grading and reported that it did not inspect any live submissions. The leaderboard ranks response accuracy only.

Several entrants reported that impaired autophagy was easiest to infer by eliminating the other classes. The known class counts can help resolve close calls. A high score does not establish that a model recovered the simulator's internal equations or that those equations predict human recovery.

## Reading the scores

Five of seven entrants identified all 24 mechanisms. GPT-6.3 Astra had the highest mean score (94.00), while Gemini 4 Neon had the lowest recovery error (0.182 percentage points) and Claude Fable 5.2 the lowest persistent excess error (0.0143 percentage points). The score rewards accuracy separately on each case, so the order can differ from the order by mean absolute error. Astra led nine of the ten organ omission checks. Claude Opus 5.6 led when we omitted the musculoskeletal cases.

We repeated the 24 test pairs at 12 and 24 integration steps per year. Comparing six with 24, two of the 432 rounded input readings changed by one unit in the fifth decimal place. The largest target shifts were 0.0000356 percentage points for recovery and 0.0000055 for persistent excess. Rescoring the same submissions against the finer targets changed no rank and moved every score by less than 0.00011 points. This check holds the submitted answers fixed. To reproduce the target comparison, use the [first round's numerical sensitivity check](aging_recovery.md#numerical-sensitivity) with folder `evals/aging_recovery_v2` and `dict(case[-1], steps_per_year=steps, feedback="combined")`.

## Can the measurements distinguish impaired autophagy from no change?

In response to entrant feedback, we ran an [exploratory comparison](../scripts/check_aging_response.py) outside the contest. We simulated a 15% injury in each system at ages 50 and 80 with seed 42 and the original developmental arm. We used the combined dynamics, six steps per year and the packet's five-decimal rounding. At injury, we set one multiplier to 0.4 in both members of each pair and compared their response with the corresponding pair at default settings.

| Multiplier reduced | Identical year-one responses | Changed readouts | Median absolute change in five-year recovery |
|---|---:|---:|---:|
| Autophagy | 19/20 | 1/180 | 0.0023 percentage points |
| Clearance | 0/20 | 156/180 | 0.9238 percentage points |

A response contains nine injured-minus-peer differences. A change shared by both runs can disappear in the subtraction or rounding. With no unchanged class among the six choices, a model can label a nearly neutral response as impaired autophagy by elimination. These probes apply to this setting and observation window. They do not establish that autophagy has little effect on either trajectory in isolation. A future test of direct detection needs an unchanged control among the choices and measurements that can distinguish it. The current packet and scores remain fixed.

Run `python -m scripts.check_aging_response --workers 4` from the repository root to repeat the comparison.

## Reproduce rounds 1 and 2

Run these commands from the repository root. Specify `--archive` because the default is now round 3. The first command checks the commitments and response hashes, reruns 168 trajectories, grades the saved responses and compares the results and Markdown with the archive. Omit `--regenerate` for a faster replay using the saved cases. Both rounds are now retired from blind testing.

```sh
biotwinbench aging-leaderboard --archive evals/aging_recovery_v2 --check --regenerate --workers 4 --html exports/aging_recovery_v2.html
biotwinbench aging-leaderboard --archive evals/aging_recovery --check --regenerate --workers 4
```
