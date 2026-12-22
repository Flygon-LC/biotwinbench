# Can models tell a change in tissue recovery from no change?

[Round 3 leaderboard](../evals/aging_recovery_v3/LEADERBOARD.md) · [Interactive rankings](https://labs.flygonlc.com/aging/bench#recovery) · [Full results](../evals/aging_recovery_v3/results.json)

The [previous pilot](aging_recovery_v2.md) forced a choice among six hidden changes. A model could label a weak response as impaired autophagy simply by ruling out the other five. Round 3 adds an **unchanged** setting. Models see the tissue before the injury and its response at one and two years. Their task is to identify the setting and estimate recovery and excess persistent arrest at year five. All of these cases are synthetic. [Repeated human measurements](aging_longitudinal.md) test the simulator separately.

## What each model sees

The [protocol](aging_recovery_v3_plan.md) and [commitment](../evals/aging_recovery_v3/commitment.json) record the packet and key digests, model list, instructions and scoring controls before collection. The [packet](../evals/aging_recovery_v3/packet.json) includes 70 labeled examples, one for each combination of ten systems and seven settings. The 28 shuffled test cases have four of each setting. Entrants knew the counts and could use all the unlabeled inputs together. This helps resolve borderline cases by elimination. Comparing different rounds cannot isolate any one design change.

Each pair shares a unique developmental draw and one setting from the injury birthday onward. The six changes reduce repair, regeneration, clearance, secretion or autophagy, or increase clearance. The unchanged setting leaves every multiplier at one. One member of each pair receives a single injury displacing 10–35% of functional sites into stressed and vacant pools in a 70 to 30 split. The [generator](../biotwinbench/challenge/aging_recovery.py) uses [combined feedback](aging_feedback.md) at six steps per year.

The two follow-ups show injured minus uninjured differences in five site fractions, stem reserve, matrix damage, secretory signal and organ reserve. The packet also shows the injured tissue's autophagy index at baseline and at each follow-up. This is a simulated state. The multiplier itself stays hidden. Observations are rounded to five decimal places after differencing.

## Scoring

Recovery is 100 times one minus the remaining functional gap at year five divided by the original loss. The gap compares the injured tissue with its matched uninjured peer. Persistent excess is injured minus uninjured persistent sites at year five in percentage points. Both targets use the simulation before observation rounding and are recorded to seven decimal places.

For absolute recovery error R and absolute persistent error P, each case earns 40 points for a matching class, plus 30 / (1 + R / 5) and 30 / (1 + P / 0.10). The board ranks the unrounded arithmetic mean over all 28 cases. Counts by true setting, the age split and the ten checks that omit one organ system at a time are descriptive. Every entrant faces the same omissions.

The training median gives a constant impaired-repair label and both training medians. The nearest pattern copies the training answer with minimum squared distance after dividing each input difference by the training range (one for a constant feature). It uses age, initial organ reserve and matrix damage, both response vectors divided by initial functional loss, the initial autophagy index and its successive changes.

## What happened on the held-out cases?

All seven models submitted complete answers. GPT-6.3 Astra led with 98.58 points, ahead of Gemini 4 Neon (98.28) and Claude Opus 5.6 (98.16). Astra had the lowest recovery error and Opus had the lowest persistent-site error. Astra led all ten checks omitting a system. These checks reuse the same small sample, so a different draw could change the ordering.

Five models classified all 28 cases correctly. Grok and Abliterated each mistook the same unchanged case at 81 for faster clearance and made the reverse error on different cases. Every model identified all four impaired-autophagy cases. The two controls scored 29.27 and 48.62 points. [Case-level results](../evals/aging_recovery_v3/results.json) include the four IDs for each mechanism so the breakdown can be verified.

**The age distribution differed across settings.** Carbon flagged this issue and we checked it against the key. Eleven test injuries occurred above the oldest training age of 73. Every unchanged case was in that older group, while every impaired-autophagy and impaired-repair case was within the training age range. A miss can reflect extrapolation as well as confusion between mechanisms. We preserved the draw and grading rules.

| True setting | Test ages | Above 73 |
|---|---|---:|
| Unchanged | 75, 78, 81, 85 | 4 |
| Faster clearance | 61, 77, 78, 84 | 3 |
| Impaired clearance | 55, 59, 62, 84 | 1 |
| Impaired autophagy | 50, 56, 59, 65 | 0 |
| Impaired repair | 50, 50, 57, 59 | 0 |
| Impaired regeneration | 48, 73, 81, 83 | 2 |
| Reduced secretion | 47, 58, 61, 85 | 1 |

## Collection and checks

Entrants worked offline in separate folders on one host. We kept the key and generation seed off the shared filesystem until all submissions closed. Folder and compute limits relied on instructions. The five-minute target was soft and several runs took longer. Scores rank answer accuracy only. GPT-6.3 Astra also administered the pilot in a separate conversation. Neon used unlabeled test inputs to calibrate baseline clearance, which was allowed. Grok and Abliterated are labeled by their requested models because the providers supplied no separate executed model identifier. See [run metadata and submission digests](../evals/aging_recovery_v3/plan.json).

We regenerated all cases, independently checked all 196 submitted answers and repeated the target calculation at 12 and 24 steps per year. Against the six-step version, each refinement changed 10 of 840 rounded observation values by one unit in the last decimal. Rescoring the same submissions against the refined targets shifted scores by less than 0.0003 points and preserved the ordering. Entrants did not resubmit on the refined inputs.

## Did the extra measurements help?

We repeated the [paired diagnostic](../scripts/check_aging_response.py) separately from all contest cases. At ages 50 and 80 we compared the same 15% injury across all ten systems at seed 42 on the original developmental arm. Both members of each pair shared a multiplier of 0.4 or the default. All other settings were held fixed.

| Reduced multiplier | Identical year-one differences | Identical differences at both years | Identical with autophagy series included |
|---|---:|---:|---:|
| Autophagy | 19/20 | 16/20 | 0/20 |
| Clearance | 0/20 | 0/20 | 0/20 |

[Exact matches after rounding](../evals/aging_serial_probe.json) measure how often a change is invisible under these fixed conditions. Detectable differences within matched simulations do not guarantee reliable classification across people, ages or different multiplier strengths.

## Replay

Run from the root of the repository. Regeneration recomputes 196 trajectories, checks the frozen inputs and answers, verifies submission hashes and compares the scores and Markdown with the archive. Without regeneration the command uses the archived packet and key. Round 3 is now the default. Explicit paths keep both earlier rounds available.

```sh
biotwinbench aging-leaderboard --check --regenerate --workers 4 --html exports/aging_recovery_v3.html
biotwinbench aging-leaderboard --archive evals/aging_recovery_v2 --check
biotwinbench aging-leaderboard --archive evals/aging_recovery --check
python3 -m scripts.check_aging_response --serial --workers 4
```
