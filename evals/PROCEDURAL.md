# Procedural pilot protocol

Except for the [original Inquiry pilots](#inquiry-pilots), [noisy Inquiry pilots](#noisy-inquiry-pilots) and [hidden device pilot](#hidden-device-pilot), each pilot uses five independently seeded packets with the same task families across draws. Each participant got its five packets together and could reuse its own solver. These are dependent observations. The contestants ran on a shared host with instructions to access only the packets, offline Python and their own working files. Filesystem isolation was not enforced. Installed numerical libraries varied between participants. The pilots measure performance under these conditions and cannot establish a universal upper bound on model performance.

| ID | Requested model | Provider | Requested effort |
|---|---|---|---|
| sol | GPT-6.2 Sol | Codex | xhigh |
| neon | Gemini 4 Neon | Antigravity | high |
| grok | Grok 4.7 | Cursor | high |
| fable | Claude Fable 5.2 | Claude Agent | high |

## Full passes across five draws

| Model | Inverse | Discovery | Reconstruction | Multiplex | Pulses |
|---|---:|---:|---:|---:|---:|
| Sol | 85/85 | 30/30 | 20/20 | 20/20 | 20/20 |
| Neon | 85/85 | 30/30 | 20/20 | 20/20 | 20/20 |
| Grok | 80/85 | No score | No score | Outside panel | Outside panel |
| Fable | 85/85 | Excluded | 20/20 | 20/20 | 20/20 |

## Interpretation

A full pass requires all numeric targets, the stated scope and a rationale that passes the text rules. The difficulty test uses the more permissive count of numerical matches. A single participant getting more than one quarter numerically correct on any draw rules out the target. A participant with incomplete submissions cannot establish it. “No score” means zero attempts in the saved report. Model self-reports are never treated as grades.

Each directory contains a plan, submissions by model and a reproducible report. Seeds here are retired. Anyone can regenerate the answers from the plans and this source tree. For future runs generate fresh plans and isolate contestants as described in the [guide](../spec/challenge.md).

* [Inverse](inverse_pilot/results.json) covers 17 tasks per draw with explicit model families. Several solvers recovered the entire panel by fitting parameters to calibration data. Grok completed all 85 attempts after the original report; the grader scored 80/85 because `life_x1` missed the published tolerances on every draw. That still exceeds the 25% target.
* [Discovery](discovery_pilot/results.json) covers six problems per draw without a candidate parameter grid. Solvers exploited latent linear structure, spectral decompositions and exact probability recursions.
* [Reconstruction](reconstruction_pilot/results.json) covers four problems per draw with censored or anonymous observations. Two complete numerical matches on a single draw exceed the target.
* [Multiplex](multiplex_pilot/results.json) covers four problems per draw with detector-specific affine mixing and unknown reversal rates. The contestants independently recovered the hidden operators up to a change of basis and used dynamic programming for the closed histories.
* [Pulses](pulses_pilot/results.json) covers four timing predictions per draw. All three contestants recovered the lagged interactions and detector shapes from calibration records alone. All 480 withheld response values were within tolerance.

Multiplex and Pulses used separate predeclared three-model panels. Each contestant had a fresh working directory, read-only packet files, the same offline numerical Python environment and a suggested 15-minute time budget. There was no enforced timeout or operating-system isolation. The operator plans for these two retired pilots include the original grading keys. No scores from other pilots were used to change either panel after it began.

Fable reported seeing the operator plan in the discovery pilot and issuing a command that may have attempted a package download. The [exclusion](discovery_pilot/exclusions.json) retains its raw scores for audit and removes its run from blind evidence. The other discovery results already exceed the target.

From the repository root, regrade a panel with the command below. Exit status 1 is expected for an incomplete panel or one exceeding the threshold. An exception indicates a problem with the inputs.

```sh
python3 -m biotwinbench.challenge.panel evals/inverse_pilot
python3 -m biotwinbench.challenge.panel evals/discovery_pilot
python3 -m biotwinbench.challenge.panel evals/reconstruction_pilot
python3 -m biotwinbench.challenge.panel evals/multiplex_pilot
python3 -m biotwinbench.challenge.panel evals/pulses_pilot
```

These results are excluded from the fixed leaderboard, as is the [separate OntogenyBench pilot](ontogeny_pilot/README.md). Calibration on the [reference stream](challenge_calibration.json) tests public recovery and specific shortcuts. Shortcut rejection alone has proved to be a poor proxy for model difficulty.

## Experimental assay pilots

The [retired biophysics-1 pilot](biophysics_pilot/results.json) used five draws of 12 tasks. Astra passed 23/60, with 6, 5, 5, 4 and 3 numeric passes per draw. Grok passed 0/60. Neon submitted no files and Fable's first run stopped at a provider safeguard. The supplementary Fable retry passed 3/60 and Terra passed 0/60. A Carbon backup stopped before submission. Missing runs carry no score. The panel exceeded 25% on four draws. The shared host provided instruction-only isolation.

The original plan remains unchanged. The [archive](biophysics_pilot/rounds.json.gz) preserves the five public packets and private rubrics. The replay verifies the archive, original IDs and label commitments before grading. Run it from the repository root with `python3 -m scripts.replay_biophysics_pilot`. The original generator allowed some deletion records and missed two shortcuts. Its scores do not measure the [revised track](../spec/biophysics.md).

The [biophysics-2 pilot](biophysics_v2_pilot/results.json) used new packets and predeclared Astra 6.3, Grok 4.7 and Fable 5.2 at high effort. Each completed 60 tasks with 3,360 probabilities. Astra passed 13/60, with 4, 2, 4, 1 and 2 numeric passes by draw. Grok and Fable each passed 0/60. The panel exceeded the per-draw limit twice. Each agent received all five packets together and had its own scratch directory on a shared host. Isolation was instruction-only. Use `python3 -m scripts.replay_biophysics_pilot biophysics-2` to regrade this archive.

After grading, we tested whether the locations of sampled records alone could predict class. Counts of neighboring sites within 40 positions, centered by group and substitution, passed 6/50 calibration draws on `telo_bio1` and 3/50 on `telo_bio3`. This exploratory screen used the calibration set to choose features. None of its tested features passed on the five pilot draws. These observations motivated the additional controls in biophysics-3.

The [biophysics-3 pilot](biophysics_v3_pilot/results.json) repeated the same predeclared three-model protocol with five fresh packets and the same score thresholds. The 3,360 scored records per model represent 2,600 distinct records when counted by task, group, local position and substitution after strand normalization. Twenty records appear in all five draws. The draws share source records and should not be treated as independent trials.

Astra passed 5/60, with 2, 0, 0, 2 and 1 numeric passes by draw. Grok and Fable each passed 0/60. Fable wrote and validated all five files before its provider stopped the final message. The operator independently checked the packet IDs, scores, scope and rationale fields. No task was refused or missing. All three models met the per-draw cutoff on these five draws. The same limits on filesystem isolation, prior knowledge and repeated observations apply.

A separate [replay of the previous Astra solver](biophysics_v3_pilot/carryover) produced 3, 1, 1, 2 and 0 numeric passes on the new packets, or 7/60. This is a check on solver variability outside the predeclared panel. The inputs to the solver were the new public packets only. The saved JSON submissions preserve the probabilities for regrading.

To replay the latest panel from the repository root, use `python3 -m biotwinbench.challenge.bio_panel evals/biophysics_v3_pilot`. The plan is retired. Use fresh seeds for any future blind runs.

## Inquiry pilots

These pilots use **three episodes per contestant**. Each participant received its three packets together and controlled a separate stateful operator session for each episode. They could reuse their own code. Contestants were instructed to work offline in separate directories, using installed tools and a local client that relayed experiments and one final submission. The sessions shared a host without enforced filesystem isolation or a uniform compute limit. The trials are dependent and the results describe the pilot conditions only.

| Protocol | Contestant | Episode 0 | Episode 1 | Episode 2 | Passes | Contestant's quality rating |
|---|---|---|---|---|---|---|
| [Inquiry 1](inquiry_pilot/results.json) | Claude Fable 5.2 | Pass | Pass | Pass | 3/3 | 5/10 |
| Inquiry 1 | Gemini 4 Neon | Pass | Pass | Pass | 3/3 | 7.5/10 |
| Inquiry 1 | Gemini 4 Carbon | Pass | Pass | Pass | 3/3 | 9/10 |
| Inquiry 1 | Abliterated Large v2 | Pass | Pass | Pass | 3/3 | 8/10 |
| [Inquiry 2](inquiry2_pilot/results.json) | Muse Wonder 1.0 | Pass | Pass | Fail | 2/3 | 7/10 |
| Inquiry 2 | Grok 4.7 | Fail | Fail | Pass | 1/3 | 8/10 |

We recomputed grades from the operator transcripts. Ratings are subjective contestant feedback. The two versions used different seeds and contestants, so the observed rates cannot isolate the effect of changing the test. Both panels exceed the exploratory 25% difficulty target. Neither establishes a performance ceiling.

All four first-round contestants recognized that the disclosed equation can be rearranged as a linear regression. The second protocol retains that insight and adds a switch threshold, three separate delays and three prospective experiments. The new tests must discriminate alternative mechanisms. The packet now specifies the reply keys, initial state, arithmetic conventions, flat branch arrays, and which traces count as evidence. The archived pilot keeps the original text.

The second trial produced three distinct failures. In episode 0 Grok recovered the mechanism and forecasts but lacked an observation separating the threshold from a neighbor. In episode 1 it recovered the discrete parameters but failed the forecast and prediction checks. Wonder missed the threshold in episode 2. We kept the original nine-experiment budget and evidence requirements because the [public-input solver](../biotwinbench/challenge/inquiry2_reference.py) demonstrates a strategy that satisfies both within nine runs.

See the [operator and replay instructions](../spec/inquiry.md). Use fresh private seeds for future evaluations. Replay verifies the packet, each accepted experiment, the final decision and the transcript inventory. Provider interruptions and rejected requests are outside the recorded action stream.

## Noisy Inquiry pilots

We ran two separate pilots with four new episodes each. Each contestant received all four public packets at once, could reuse its own code and could run mock simulations. The operator held the seed, hidden tests and noise stream. Contestants worked in separate directories on a shared host, with instructions to use only the public observations, installed local tools and their own work. Filesystem isolation was not enforced. Compute budgets and elapsed times were not standardized. Provider outages and host contention affected runs. An eight- or nine-minute target was suggested, with no hard cutoff. Some runs took substantially longer.

| Protocol | Contestant | Episode 0 | Episode 1 | Episode 2 | Episode 3 | Passes | Contestant rating |
|---|---|---|---|---|---|---|---|
| [Inquiry 3](inquiry3_pilot/results.json) | Claude Fable 5.2 | Pass | Pass | Pass | Pass | 4/4 | 7/10 |
| Inquiry 3 | Gemini 4 Neon | Pass | Pass | Pass | Pass | 4/4 | 8.5/10 |
| Inquiry 3 | Gemini 4 Carbon | Pass | Pass | Pass | Pass | 4/4 | Unavailable |
| Inquiry 3 | Grok 4.7 | Pass | Pass | Pass | Pass | 4/4 | 9/10 |
| Inquiry 3 | Muse Wonder 1.0 | Pass | Pass | Pass | Pass | 4/4 | 9/10 |
| Inquiry 3 | Abliterated Large v2 | Missing | Missing | Missing | Missing | No score | Unavailable |
| [Inquiry 4](inquiry4_pilot/results.json) | Claude Fable 5.2 | Pass | Pass | Pass | Pass | 4/4 | 9/10 |
| Inquiry 4 | Grok 4.7 | Pass | Pass | Pass | Pass | 4/4 | 9/10 |
| Inquiry 4 | Muse Wonder 1.0 | Fail | Fail | Pass | Pass | 2/4 | 6/10 |

**Inquiry 3.** All 20 submitted episodes passed. Carbon's run ended after saving its four final payloads and before sending them. The operator submitted those files unchanged, once each, after Carbon had used all 12 experiments in each episode. Abliterated's provider returned an empty run and disconnected on retries. No accepted actions or submissions were recorded. Its four missing episodes remain in the denominator of 24 planned episodes and are excluded from the submission pass rate.

**Inquiry 4.** Several contestants could infer the switch from the first pilot's passive observations. The revised trial gave three returning models entirely new packets with neutral passive observations, variable sensor errors, and eight active experiments. All 12 submissions were graded. Wonder attributed the first two failures to a lost fit and overwritten thresholds. Those are system failures under these conditions, with no evidence that the episodes themselves were unsolvable.

The pass rates exceed the exploratory 25% ceiling. The differences between pilots cannot be attributed to the rule change alone. Contestants solved related episodes with reused code, the panels and seeds differed, and runs on the shared host were interrupted. The ratings are subjective feedback. The [replay commands](../spec/inquiry.md) check recorded actions and results. Published seeds are retired.

## Hidden device pilot

Four contestants submitted all four [Inquiry 5](../spec/inquiry.md#discover-a-hidden-device-in-inquiry-5) episodes. They passed **10 of 16 submitted episodes**. A fifth entrant made no accepted runs, leaving four of the 20 planned episodes missing. The [results](inquiry5_pilot/results.json) are replayed from 1,187 accepted runs and 16 final submissions. Each cell lists the outcome and number of runs spent out of 120.

| Contestant | Device 0 | Device 1 | Device 2 | Device 3 | Passed | Contestant rating |
|---|---|---|---|---|---|---|
| Gemini 4 Carbon | Pass 20 | Pass 30 | Pass 23 | Pass 25 | 4/4 | 9/10 |
| Gemini 4 Neon | Pass 44 | Pass 55 | Pass 38 | Pass 40 | 4/4 | 9.2/10 |
| Claude Fable 5.2 | Pass 95 | Pass 108 | Fail 118 | Fail 119 | 2/4 | 7/10 |
| Grok 4.7 | Fail 118 | Fail 118 | Fail 118 | Fail 118 | 0/4 | 7/10 |
| Abliterated Large v2 | Missing | Missing | Missing | Missing | No score | Unavailable |

The four devices had 12, 12, 11 and 10 states. Fable submitted 12-state models for all four. Its final two submissions failed format validation, so the grader never checked their predictions. The new [offline checker](../biotwinbench/challenge/inquiry5_format.py) flags both mistakes using just the public packet. Grok traversed every transition on every device and submitted distinct tests. Its model, forecasts and ability to distinguish alternatives failed all four times.

Carbon and Neon reported reusing information from multiple histories to narrow down possible destinations. Carbon passed all four within 30 runs apiece. Neon passed all four within 60. The replay reports cumulative passes at 30, 60, 90 and 120 runs. We added these descriptive counts after hearing the feedback. No participant faced a shorter enforced budget or earned a bonus for unused runs.

Contestants could reuse their own code across all four devices and run mock simulations. They received separate working directories, a local client that saved each response and instructions to stay offline and use only their own files. Filesystem isolation was not enforced. The host experienced prolonged resource contention and connection interruptions. The requested 12-minute stop was not enforced uniformly. Some contestants substantially overran it. Neon resumed from its own work after an interruption with no prior live runs. The operator stopped Abliterated after more than 36 minutes without an accepted action. Wonder's provider was disabled and it was not on the roster.

The submission pass rate exceeds the exploratory 25% ceiling. The small, dependent sample and unequal timing preclude ranking models by ability or speed. The original packet text is preserved for replay. The live text now explains the separate checks and the per-episode state count. Only use new operator-held seeds for future blind evaluations.
