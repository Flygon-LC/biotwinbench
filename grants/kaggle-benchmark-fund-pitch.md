# Kaggle Benchmark Fund proposal — Reproducible scientific agent evaluation

Flygon Labs · Science and medicine · December 2026

## The benchmark

[BioTwinBench 0.12.2](../README.md) spans 200 tasks in 18 suites. A participant may need to interpret microscopy, account for missing observations in organ trajectories or allocate a simulated assay budget. Deterministic graders check both the answer and applicable physical constraints.

The [shared evaluation](../TECHNICAL_REPORT.md) found that two agents passed 28 of 30 new tasks. All three agents missed the same functional variant panel. A protein model passed it. We want a hosted benchmark where participants can test whether combining these capabilities improves performance on unseen samples.

## Work plan

1. Validate all 18 generated private-split scripts against the hosted runtime. Check file access, image delivery and scoring parity with the local reference grader.
2. Commission independent data review and obtain permission for new holdouts. Freeze task definitions, publish input manifests and retain labels with the evaluator. Keep public practice tasks separate.
3. Run matched evaluations with fixed budgets. Publish coverage, blocked runs, per-suite pass counts, calibration and physical constraint failures. Report the 11-panel protein track separately.

## Support and acceptance criteria

We request hosted compute, private test storage, integration support and funding for independent annotators. Release criteria include agreement between hosted and local scores on all reference submissions, a documented contamination review and a reproducible baseline run. The [current leaderboard](../evals/LEADERBOARD.md) and [live simulation results](../evals/LIVE_LAB_LEADERBOARD.md) are available for review.
