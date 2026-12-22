# Can blood measurements improve predictions of physical function?

**They helped a little in these samples.** Age, sex, body size and smoking history already accounted for 56.58 of the 57.64 points earned by the top submission. A simple regression adding blood markers reached 57.51. Using the simulator’s age-dependent estimate of tissue arrest to modify blood effects made every endpoint worse than the simple regression.

[Visual leaderboard](https://labs.flygonlc.com/aging/bench) | [Scores and submissions](../evals/aging_function/LEADERBOARD.md) | [Analysis plan](function_plan.md) | [Survey codebooks and sample selection](function_sources.md)

## What the entrants predicted

Each contestant chose regression coefficients for three separate outcomes measured in NHANES participants aged 50–69. We paired an exam with the same respondent’s blood measurements. We gave the models aggregate second moments from earlier survey cycles (3,396 people), then evaluated their frozen coefficients on later cycles (3,640 other people). A task has its own participants, body reference and outcome. No individual is followed over time or assessed on all three outcomes here.

The score averages the three signed out-of-sample R² values with equal weight, multiplies by 100 and floors the result at zero. Each R² measures squared prediction error relative to the variability of the measured outcome in the later cycle. The test mean only enters that denominator. A score of 57.64 does **not** mean 57.64% of people were predicted correctly. The model starts with the body reference and adds a prediction of each person’s residual.

| Predictor | Points / 100 | Knee force RMSE, N | FEV₁ RMSE, mL | Grip RMSE, kg |
|---|---:|---:|---:|---:|
| Body reference | 56.5767 | 81.685 | 504.850 | 11.786 |
| Add blood markers | 57.5062 | 81.318 | 497.963 | 11.597 |
| Add blood and age interactions | 56.9801 | 82.262 | 499.479 | 11.623 |
| Add blood and tissue interactions | 56.9181 | 82.340 | 499.752 | 11.630 |
| GPT-6.3 Astra | 57.6395 | 81.059 | 498.148 | 11.576 |

The three blood controls use the same ridge penalty. The winner partially pooled coefficients across tasks, with extra sharing between knee and grip, and gave every tissue interaction zero weight. Fable had the lowest lung error (497.747 mL). The winning submission improved knee and grip errors over the simple blood control, but missed by slightly more on lung function.

## What survived the checks

- The age and tissue interaction columns correlated **0.983–0.991** on the development data. Within each task the simulated tissue state depends only on age. The tissue control failed the planned comparison on all three outcomes. We keep the simulator unchanged.
- Removing both interaction blocks without refitting improved **all seven** submissions. Astra moved from 57.6395 to 57.6788. Removing only the knee telomere terms moved Astra to 57.6242 and the simple blood control from 57.5062 to 57.5642. The sign depends on the model. These are [diagnostics](../evals/aging_function/diagnostics.json), with no effect on the official results.
- The top five were within **0.12 points**, and simple blood regression trailed first by 0.13. Astra led Neon by **0.0377 points** and stayed ahead when we excluded any one outcome. It also led across [91 omissions of individual masked survey units](../evals/aging_function/units.json), with a margin over Neon from 0.0172 to 0.0534. We removed a single stratum and primary sampling unit combination from one test cycle at a time, holding the other two tasks and training fixed. The omissions overlap and provide no confidence level or guarantee of the same order on a new population.
- In a separate [lung RNA comparison](lung_transfer.md), a six-gene panel raised error by 2.22 percentage points in one direction and reduced it by 1.01 in reverse. Both paired uncertainty ranges included zero. The studies differ in case mix, spirometry and expression platforms. This comparison contributes no points.

## How much does the test establish?

These are retrospective predictions for an unweighted subset of a public survey. Exam eligibility, missing assays, laboratory changes and differences in participant mix can affect transfer. Entrants could recognize the source and use knowledge learned before the round. None reported remembering the held-out values. They had instructions to stay offline in separate folders on a shared machine. The first Opus request was blocked by its provider. It submitted on the one permitted retry. An Astra session administered the round and a separate Astra session competed. The operator could access public outcomes. Git records the [pre-invitation commitment](https://github.com/Flygon-LC/biotwinbench/commit/5463d27) and [submission freeze](https://github.com/Flygon-LC/biotwinbench/commit/9f7b7da).

The exercise tests statistical predictions from fixed features. It cannot establish a causal pathway, the rate of aging of any individual or the ability to simulate a whole person. A stronger next test would use repeated organ-function measurements in the same people, measure cellular state directly at baseline, and compare predictions of subsequent change against age and starting function in a separate cohort.

## Display and replay

The Scores page shows each round on its own 100-point scale. For Muscle and Cell aging the display is 100 × reference loss ÷ (reference loss + submitted loss), so matching the exponential or persistence control respectively earns 50. Adult simulation shows the percentage of six tests passed and keeps its existing error tie break. Synthetic recovery already uses points. Raw values remain available. The site never averages these different tests.

From the repository root, run the following to verify the archived inputs, submissions, controls, scores and diagnostics with the standard library. The [source notes](function_sources.md#reproduction) describe the additional raw-data checks.

```sh
python3 -m biotwinbench.cli aging-function --check
python3 -m biotwinbench.cli aging-function --submission evals/aging_function/submissions/neon.json
```
