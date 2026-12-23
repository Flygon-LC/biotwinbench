# How to read BioTwinBench Overall

**Claude Fable 5.2 and GPT-6.3 Astra tied at 86.5 out of 100.** Each passed 173 of 200 tasks. Gemini 4 Neon passed 162 (81.0). Fable led TeloBench with 29/35. Neon and Gemini 4 Carbon shared the lead on PolFidelityBench with 32/35.

Four entrants attempted all 200 tasks. Carbon completed both featured suites but saved only 137 answers in total by the [submission freeze](https://github.com/Flygon-LC/biotwinbench/commit/b91a7e2). Its provider reported completion without a final assessment. A provider billing error interrupted Abliterated Large v2 after 167 answers. Missing tasks earned zero, so both overall scores reflect incomplete coverage. Claude Opus 5.6's provider declined the run before it submitted anything. It has no score or rank.

[Scores](https://labs.flygonlc.com/aging/bench) ranks the rerun by tasks passed on the fixed set. [By suite](https://labs.flygonlc.com/aging/bench#btb-suites) gives each model’s pass count across all 18 suites. The [archive](../evals/overall/LEADERBOARD.md) lists attempts and protocol notes.

The 200 tasks comprise 55 controls, 38 Frontier tasks, 21 Extreme tasks and 86 Apex tasks. Each pass earns 0.5 points. TeloBench and PolFidelityBench each supply 35 of the tasks, so each can contribute at most 17.5 overall points. Their featured scores are each scaled to 100 for comparison within the suite. A result of 70 overall means 140 tasks passed. It says nothing about the percentage of a human body the model can simulate.

The [fixed plan](overall_plan.md) allows Python and installed libraries. Models received the public tasks in separate working directories without the answer keys. Prior exposure, differences in tools and provider limits, and partial attempts can all affect the ordering. The soft time target was 25 minutes. We relied on instructions to restrict access to other files. A separate GPT-6.3 Astra session administered the trial.

## A conflict in one telomere question

Grok, Astra and Neon independently flagged `telo_a2_alt_vs_telomerase_group_stats`. We verified the [prompt and output hint](../evals/blind_packets/telobench/blind_tasks.json) against the [table](../evals/blind_packets/telobench/data/alt_genomic_profiles.tsv). The prose requests mean telomere lengths in kilobases, mean C-circle values in arbitrary units and their ratio. The table contains a coefficient of variation for length and standardized C-circle scores. Neither supplies the missing quantities. The output hint and existing grader instead use six group means for C-circle Z-scores, telomere variant repeat ratios and TERT expression.

We left the question, data and grader unchanged for everyone. This conflict puts 0.5 overall points and 1/35 of TeloBench in question. A future packet needs to align the prose with the supplied data before it is distributed. The sensitivity check below removes that question for all entrants and leaves the official 200-task ranking intact.

| Model | Rank on 200 tasks | Rank on 199 tasks | Passed of 199 | TeloBench of 34 |
|---|---:|---:|---:|---:|
| Claude Fable 5.2 | 1 | 1 | 172 | 28 |
| GPT-6.3 Astra | 1 | 1 | 172 | 24 |
| Gemini 4 Neon | 3 | 3 | 161 | 26 |
| Gemini 4 Carbon | 4 | 4 | 115 | 26 |
| Abliterated Large v2 | 5 | 5 | 93 | 13 |
| Grok 4.7 | 6 | 6 | 85 | 19 |

All six scored entrants passed the conflicting item. Removing it changes no ranks.

## A clue in a trajectory task

Fable pointed out that the output hint for [traj_05](../evals/blind_packets/trajectorybench/blind_tasks.json) asks for coupling coefficients for every organ except the liver. This omission points to the expected driver of the cascade. A future version should use an output format that treats every candidate organ symmetrically.

We also rescored the other 198 tasks after removing both flagged items. Fable and Astra still tied with 171 passes each. Neon passed 160, Carbon 115, Abliterated 93 and Grok 85. This check leaves the ordering unchanged. Neither check alters the published grades.
