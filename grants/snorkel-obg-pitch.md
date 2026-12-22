# Snorkel Open Benchmarks proposal — Scientific decisions under a fixed budget

Flygon Labs · BioTwinBench 0.12.2 · December 2026

## Why interaction matters

In six simulations an agent has five rounds and a simulated $10,000 to choose observations and submit one final hypothesis. The evaluator withholds its likelihood model. Grok 4.6 passed six frozen transcripts and three live episodes. GPT-6.2 Sol passed five in both settings. The [episode record](../evals/LIVE_LAB_LEADERBOARD.md) also separates a blocked run from completed attempts. Six episodes cannot distinguish protocol effects from seed variation.

## Proposed contribution

We seek engineering and independent red-team support to expand the current 200-task release toward 250 or more tasks. We will first package the six live episodes for isolated execution, restrict agent access to the client and log actions, costs and final decisions. We will then create matched variants that change one factor at a time, including access to a model card, observation noise or budget.

Reviewers will test shortcut baselines, repeat submissions, malformed actions, answer leakage and replay consistency. We will reserve unseen seeds for a final evaluation and document any task changes after review. New partner data will require a data-use agreement before inclusion.

## Public outputs

We will release versioned environments, task manifests, reproducible baselines and an evaluation report with uncertainty over seeds. Success requires deterministic replay of valid transcripts, rejection of invalid actions without budget changes and agreement between independent graders. [Existing methods and limitations](../TECHNICAL_REPORT.md) establish the comparison point.
