# OntogenyBench v0.5.1 calibration round

Three fresh agents received the 24 v0.5.0 prompts and their named inputs on December 21, 2026. Offline Python was allowed. They were instructed to use only packet data and their own working files. This was a shared-machine pilot with instruction-based isolation. These runs are outside the historical leaderboard. No task had a missing answer or an explicit refusal.

| Model | Provider | Full passes | Numeric passes |
|---|---|---:|---:|
| GPT-6.2 Sol | Codex | 24/24 | 24/24 |
| Gemini 4 Carbon | Antigravity | 24/24 | 24/24 |
| Grok 4.7 | Cursor | 22/24 | 22/24 |

All three models passed all ten provisional Frontier tasks. Keep those assignments at Frontier. No Extreme or Apex promotion is warranted. Grok excluded a chromatid from the pre-routing count in 04 and used the entire schedule's endpoints for the peak window in 21. Both conventions are clarified in the current inputs. The gold values and grading rules are unchanged. Task-level layer labels were added after packet export.

Regrade the saved submissions from the repository root.

```sh
for name in sol carbon grok
do
  biotwinbench grade ontogenybench "evals/ontogeny_pilot/$name.json"
done
```

The grader returns status 1 for a submission with any failed task.
