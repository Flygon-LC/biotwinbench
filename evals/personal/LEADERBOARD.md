# BioTwinBench · Overall scores

Each model keeps its [six Transfer scores](../transfer_v3/LEADERBOARD.md). Transfer supplies two thirds of Overall and Individual change supplies one third. All scores are out of 100. A score of 50 matches the reference.

| Rank | Model | Overall | Transfer | Individual change | Physical | Lung | Trial |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Gemini 4 Neon | 55.301 | 55.805 | 54.292 | 54.207 | 50.077 | 58.622 |
| 2 | GPT-6.3 Astra | 55.250 | 55.859 | 54.032 | 54.069 | 49.423 | 58.592 |
| 3 | Gemini 4 Carbon | 55.142 | 55.677 | 54.072 | 53.973 | 49.482 | 58.795 |
| 4 | Claude Opus 5.6 | 55.125 | 55.591 | 54.194 | 54.090 | 49.447 | 59.081 |
| 5 | Claude Fable 5.2 | 54.791 | 55.159 | 54.055 | 54.174 | 49.220 | 58.732 |
| 6 | Grok 4.7 | 53.979 | 54.810 | 52.318 | 53.569 | 46.263 | 56.706 |
| — | Abliterated Large v2 | — | — | — | — | — | — |
| Control | Persistence | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 | 50.000 |
| Control | Local ridge | 53.039 | 52.681 | 53.755 | 53.875 | 48.048 | 59.304 |
| Control | Joint ridge | 54.201 | 56.175 | 50.252 | 54.000 | 42.426 | 53.082 |

## What did the extra inputs add?

Personal points above each refit and above fixed joint ridge. Brackets show the middle 95% of 2,000 paired resamples.

| Model | Own history and demographics | Without markers or simulator | Joint ridge |
|---|---:|---:|---:|
| Gemini 4 Neon | +0.104 [-0.023, +0.260] | +0.089 [-0.011, +0.222] | +4.040 [+1.885, +5.931] |
| GPT-6.3 Astra | -0.161 [-0.445, +0.223] | +0.065 [-0.080, +0.246] | +3.780 [+1.566, +5.805] |
| Gemini 4 Carbon | -0.089 [-0.339, +0.205] | +0.058 [-0.138, +0.305] | +3.820 [+1.704, +5.903] |
| Claude Opus 5.6 | +0.022 [-0.323, +0.468] | +0.060 [-0.241, +0.482] | +3.942 [+1.976, +5.906] |
| Claude Fable 5.2 | +0.609 [+0.211, +1.049] | +0.610 [+0.212, +1.050] | +3.803 [+1.349, +6.401] |
| Grok 4.7 | -0.523 [-1.223, +0.368] | +0.154 [-0.219, +0.717] | +2.066 [-0.307, +4.577] |

[Interpretation](../../spec/personal_results.md) · [Protocol](../../spec/personal_plan.md) · [Errors](diagnostics.json) · [Resampling and external checks](paired.json)

## Run notes

- **Gemini 4 Neon** — Applied strong penalties to blood markers and selected simulator features. Flagged near-duplicate simulator outputs and the uncertain mapping from visceral adiposity to subtotal fat mass. Recognized study types but reported no encoded outcomes.
- **GPT-6.3 Astra** — An independent session of the administrator’s model. Used adaptive shrinkage and assumed no extra average vitamin effect. Flagged noise in repeated measurements and small samples. Reported no remembered answers.
- **Gemini 4 Carbon** — Selected penalties for groups of features across the full fit and both refits. Flagged redundancy between simulator projections and clinical history. Reported no remembered outcomes and an 18-minute simulation beyond the six-minute soft target.
- **Claude Opus 5.6** — Favored each outcome’s own history and heavily discounted blood features. Flagged regression to the mean in knee strength and strong correlations between simulator projections and past change. Reported no remembered outcomes.
- **Claude Fable 5.2** — Used generalized cross-validation and conservative penalties. Forecast close to the mean change for six targets. Noted the small samples and the distinction between time from baseline and time from the second lung visit. Reported going a little over the soft budget.
- **Grok 4.7** — Used group penalties with weak mean-reversion priors and zero trial shifts. Recognized the trial design but reported using no published arm contrasts. Flagged redundancy between the two simulator blocks.
- **Abliterated Large v2** — The provider declined the run for billing. No submission or rank.
