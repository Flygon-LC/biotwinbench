# BioTwinBench 0.12.2 — Evaluating computational biology agents across scales

Flygon Labs · December 2026 · Technical report

## Abstract

BioTwinBench contains 200 tasks in 18 suites across seven biological scales. We compare three agents on 30 shared new tasks, five protein language models on 11 human variant panels and three agents in six interactive simulations. Two agents passed 28 of the 30 shared tasks. The best protein models passed five panels each, with different results on clinical and experimental data. In the live lab, agents passed three to five episodes. These measurements describe individual runs on public research fixtures.

## Design and evaluation

The release adds six tasks each for DNA repair, proteostasis, lysosome and ER function, stem-cell niches, extracellular matrix and organ trajectories. Two further tasks use adapted Human Protein Atlas immunofluorescence images. The trajectory suite combines NHANES-derived cross-cycle comparisons with synthetic dynamics. Cross-sectional comparisons cannot establish individual aging trajectories. The [trajectory provenance](benchmarks/trajectorybench/data/PROVENANCE.json) and [image attribution](benchmarks/vision_bio/data/PROVENANCE_HPA.json) document the inputs.

Agents received prompts, schema hints and attachments with reference answers removed. Deterministic graders apply task-specific tolerances, conservation checks and claim limits. We replaced submissions for lyso_01, lyso_02 and ecm_02 after clarifying ambiguous prompts for all three agents. This comparison therefore includes reruns. The [saved submissions](evals/runs) permit regrading. The reference answers are public, so future evaluations need fresh holdouts to measure generalization.

## Shared tasks

| Agent | DNA repair | Proteostasis | Lysosome/ER | Stem niche | ECM | Total |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol | 5 | 6 | 6 | 5 | 6 | 28/30 |
| Gemini 4 Carbon | 5 | 6 | 6 | 5 | 6 | 28/30 |
| Grok 4.6 | 5 | 4 | 6 | 6 | 4 | 25/30 |

Each column has six tasks. All three missed the experimental variant panel ddr_01. The [combined leaderboard](evals/LEADERBOARD.md) carries forward 0.12.1 submissions. Gemini's denominator excludes two previously authored suites. Historical refusals remain recorded.

## Additional blind evaluation

Grok 4.6 completed the remaining eight Apex tasks with the same prompts and attachments as the release. It passed both Human Protein Atlas microscopy tasks and two of six trajectory tasks (traj_02 and traj_05). The other agents have no submissions in this comparison.

For traj_01 the agent put 180 predictions under `values`. The grader requires `scores`, so it could not assess discrimination. For traj_03, traj_04 and traj_06 the numerical checks passed, but the agent classified each result as a mathematical model property. The tasks required the synthetic benchmark data label. We scored the original submissions without correction.

The eight tasks bring Grok's total to 156/200 overall and 58/86 Apex. None of these eight triggered an overclaim or conservation failure.

## Protein models

Zero-shot runs cover 524 variants across four ClinVar and seven MaveDB panels. A panel pass requires the benchmark's task-specific criteria. Mean AUROC is the recorded average panel discrimination, which can remain high when a panel fails a threshold.

| Model | ClinVar | MaveDB | Mean AUROC |
|---|---:|---:|---:|
| ESM-2 650M | 4/4 | 1/7 | 0.844 |
| ESM-2 150M | 3/4 | 2/7 | 0.814 |
| ESM-1v 650M | 2/4 | 1/7 | 0.792 |
| ESM-2 35M | 2/4 | 1/7 | 0.739 |
| SaProt 650M AF2 | 0/4 | 0/7 | 0.663 |

ESM-2 650M passed ddr_01. The small and heterogeneous panel set limits conclusions about model size or structural information. Different assays, selection rules and label distributions can each affect transfer.

## Interactive evaluation

Each agent chose assays over at most five rounds with a simulated $10,000 budget and one final submission. The server withheld the likelihood model and used the same episode seeds across agents. GPT-6.2 Sol passed 5/6, GPT-6.1 Terra and Grok 4.6 each passed 3/6, the adaptive reference passed 6/6 and the naive policy passed 0/6. Gemini was blocked before interaction. See [episode results](evals/LIVE_LAB_LEADERBOARD.md).

On the earlier frozen transcripts Grok passed 6/6 and Sol passed 5/6. The live protocol changes available information, decision sequences and seeds together. These observations cannot isolate the effect of removing the model card. One run per episode also leaves run-to-run variation unmeasured.

## Reproduction and limitations

Run the following from the repository root after installation.

```sh
biotwinbench validate
biotwinbench check-all
biotwinbench audit
biotwinbench leaderboard --runs-dir evals/runs --json-out /tmp/board.json --md-out /tmp/board.md
biotwinbench lab live-baselines
```

The last command reproduces the local policies. Agent runs and GPU inference are archived observations. For the original 48 Apex tasks, Sol passed 39 and Grok passed 29, a 20.8 percentage point difference. On the six original synthetic images the closed-book Gemini run passed five and agentic Grok passed three. Model and tool access both varied, so this comparison cannot attribute a benefit to withholding tools. See the [original evaluation](evals/v0.12.1_archive/LEADERBOARD.md).

The [prospective protocol](spec/WET_LAB_SEALED_PROTOCOL.md) describes a future independent test. No prospective partner data or clinical validation is claimed.
