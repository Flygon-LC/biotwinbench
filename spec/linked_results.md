# BioTwinBench 2.1 results

[Leaderboard](../evals/linked_v21/LEADERBOARD.md) · [Locked plan](linked_plan.md) · [2.0 pilot](twin_v2.md)

## Findings

**Astra led Overall with 53.362/100, followed by Opus at 52.801.** The new Follow-up results ranged from 49.996 to 50.215. Astra and Neon were separated by 0.007 points on that test. The pilot explains most of the variation in Overall. All six models retained their pilot rank. The billing failure for Abliterated Large v2 left it unscored.

**None of the six policies improved on its own clinical-only fit in the official split.** Five beat the fixed clinical reference of 50 with all inputs, but each did slightly better after refitting without the extra predictors. A gain over a fixed reference can come from a better estimation rule. It does not isolate the contribution of extra measurements.

| Model | Follow-up | Clinical only | Difference | Paired 95% range | Gains in 20 other splits |
|---|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 50.215 | 50.234 | -0.019 | -0.354 to +0.309 | 13 |
| Gemini 4 Neon | 50.208 | 50.230 | -0.021 | -0.216 to +0.154 | 5 |
| Claude Opus 5.6 | 50.194 | 50.240 | -0.046 | -0.316 to +0.189 | 8 |
| Gemini 4 Carbon | 50.106 | 50.181 | -0.075 | -0.316 to +0.140 | 0 |
| Claude Fable 5.2 | 50.081 | 50.192 | -0.111 | -0.338 to +0.090 | 1 |
| Grok 4.7 | 49.996 | 50.102 | -0.106 | -0.364 to +0.115 | 3 |
| Uniform ridge control | 49.636 | 50.000 | -0.364 | -0.759 to -0.003 | — |

The middle 95% of 2,000 paired participant resamples included zero for every entrant. The uniform ridge control fell by 0.364 points and its upper endpoint was just below zero. These are descriptive ranges conditional on the fitted predictions. They omit the uncertainty of refitting, the choice of split and comparisons across multiple models.

In [20 additional splits](../evals/linked_v21/stability.json), Astra led Follow-up 19 times and Opus once. The effect of extra inputs changed sign for five entrants. Astra gained in 13 repeats, averaging +0.010 points across all 20. The other models gained in zero to eight repeats each and averaged lower scores when using the extra measurements. These partitions reuse all the same people. They cannot establish the order on a new cohort. The [diagnostic](linked_stability.md) was committed after invitations and before scoring. No repeat contributes to the leaderboard.

## How large were the errors?

Root mean squared errors pool each person’s held-out prediction in the original outcome units. Smaller is better. The first comparison assumes no change. For cognition it uses training prevalence. The second comparison uses only the initial clinical measurements and a fixed regression penalty. Both Astra columns use the submitted penalty and prior rules.

| Outcome | No change | Clinical reference | Astra clinical | Astra all inputs |
|---|---:|---:|---:|---:|
| Grip (kg) | 5.304 | 4.915 | 4.892 | 4.906 |
| Chair stands (count) | 3.152 | 2.952 | 2.910 | 2.908 |
| Timed up-and-go (s) | 2.374 | 1.896 | 1.881 | 1.882 |
| Walk (m) | 91.368 | 77.496 | 75.841 | 76.027 |
| Filtration (mL/min/1.73 m²) | 12.041 | 10.685 | 10.646 | 10.614 |
| Log albumin-to-creatinine ratio | 1.120 | 1.055 | 1.055 | 1.053 |
| Graft filtration (eGFR) | 15.754 | 14.549 | 14.558 | 14.549 |
| Progression flag (0 or 1) | 0.399 | 0.360 | 0.360 | 0.362 |
| Rehabilitation walk (ft) | 243.854 | 211.634 | 211.581 | 210.518 |
| Recovery heart rate (bpm) | 10.918 | 10.131 | 9.971 | 9.978 |

## What changed

Each forecast now pairs the initial measurements of one person with later observations of that person. A model submits a rule for fitting the training data. It cannot inspect the real outcomes during development. For every person we fit the rule using four fifths of the cohort and score it on the remaining fifth. We do this twice, with and without the extra predictors. This tests whether the added measurements improve prediction beyond the clinical history available in that study.

| Follow-up study | People | Extra information | Later outcome |
|---|---:|---|---|
| [Mobility](linked_sources.md#mobility) | 124 | Five fixed genetic markers | Changes in grip, chair stands, timed up-and-go and walking distance over about 2.7 years |
| [Kidney function](linked_sources.md#kidney) | 456 | Serum glypican-4 | Changes in filtration and log albumin-to-creatinine ratio over about 3.5 years |
| [Transplant](linked_sources.md#graft) | 360 | Mismatch count, panel-reactive antibody and two serology results | Change in filtration between months three and twelve |
| [Cognition](linked_sources.md#cognition) | 112 | Two cellular clock features and two plasma markers | Progression flag at last assessment, with follow-up duration varying by person |
| [Cardiac rehabilitation](linked_walk.md) | 336 | Creatinine and glucose | Changes in walking distance and heart rate five minutes after exercise at three months |

The five cohorts are independent. Nobody has all ten outcomes measured here. Timing matters. The genetic markers are fixed but the collection date is unclear. The cognitive study uses a baseline window spanning several weeks. The walking study pools trial arms. Source credits, eligibility, licenses, timings and data limitations are in the linked study notes.

## Interpretation

Each study receives 20% of Follow-up. Overall gives Follow-up and the [frozen pilot](../evals/linked_v21/pilot.json) equal weight. This weighting was locked with the prior scores known. A tie with a reference earns 50 on its test. Different tests use different losses. Overall is a benchmark index with no interpretation as percent accuracy or fraction of aging explained. The synthetic component is 5% of Overall. The pilot supplies the telomere and polymerase scores. Reusing those scores adds no new evidence on those mechanisms.

## Scope

The participants and outcomes came from previously released data. Test assignments were generated from submission digests after the freeze. The splits are new, but pretraining exposure cannot be ruled out. Instructions separated contestants on a shared machine. Providers differ in compute and context. The same model family as the administrator entered in a separate session.

The estimator is linear, with rules for adjusting ridge penalties and coefficients using training correlations. A weak or absent gain can reflect model restrictions, small samples, missing follow-up, timing differences or weak predictors. This test cannot establish that a marker is unimportant, that changing it would improve outcomes or that the mechanisms of aging have been recovered. The cognition score is a linear forecast of a binary flag. It can fall outside the unit interval and should not be interpreted as an individual probability.

## Reproduce

From the repository root, use Python 3.11 or newer. The archived aggregate replay uses the standard library. It recomputes the ranking and errors, and verifies digests for the two supplemental reports. To recalculate those two reports use the raw-data commands below.

```sh
python3 -m biotwinbench.cli linked --check
python3 -m biotwinbench.cli linked --submission evals/linked_v21/starter.json
python3 -m biotwinbench.cli twin-v2 --check
```

To verify against source data, follow the [four-cohort instructions](linked_sources.md#rebuild-from-public-archives) and [RESILIENT instructions](linked_walk.md#source-and-replay). Keep all eight inputs together in a local directory outside the checkout. Install openpyxl and NumPy in an isolated environment. Set RAW to that directory.

```sh
python3 -m scripts.build_linked_panel "$RAW" --check
python3 -m scripts.paired_linked "$RAW" --check
python3 -m scripts.linked_stability "$RAW" --check
```

The first command rebuilds the second moments. The second computes squared errors directly for each held-out participant and checks the scores before resampling. [Original-unit RMSE](../evals/linked_v21/rmse.json) and [paired differences](../evals/linked_v21/paired.json) contain aggregate values only. The third repeats the complete fit under [20 alternate partitions](linked_stability.md).
