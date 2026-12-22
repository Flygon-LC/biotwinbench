# How well did the models recover size and strength?

[Leaderboard](../evals/aging_muscle/LEADERBOARD.md) · [Study measurements](muscle_measurements.md) · [Frozen plan](muscle_plan.md) · [Control equations](aging_muscle.md) · [Molecular checks](aging_molecular.md)

## Decision

**Keep the new muscle response experimental.** Separating size from strength substantially reduced error relative to the slow tissue model. A simple exponential curve fitted to the same development measurements still had lower error on both endpoints. The new module failed the [predeclared point comparison](muscle_plan.md). We left the default whole-body simulator unchanged.

| Method | Size error | Strength error | Interval score |
|---|---:|---:|---:|
| Frozen tissue model | 6.505 | 16.915 | 8.2267 |
| Fast size, frozen strength | 5.488 | 16.915 | 7.8335 |
| Fast size and quality | 5.488 | 4.553 | 3.5982 |
| Exponential | 5.456 | 4.409 | 3.5673 |

Strength error fell by 12.36 points when we replaced the frozen strength readout. Removing the tissue-dependent adjustment to the speed of recovery reduced size error by 0.032 points and strength error by 0.152. The calendar-only version had the same size error as the simple exponential. These five studies offer no clear reason to adopt the proposed connection between the whole-body state and acute recovery.

There were reversals. In Lim, the frozen size readout had 1.37 points of error against 5.96 with fast recovery. In Lagacé, frozen strength had 4.50 points of error against 6.41 with fast recovery. Across the seven visits through day 28, fast strength error was 3.78 against 19.85 with the frozen readout. Across the six later visits, the order flipped to 8.47 against 6.78. The mix of studies also changed.

## Where the entrants succeeded and failed

**Only GPT-6.3 Astra beat the exponential control on the full interval score.** Astra scored 3.3674, the control 3.5673 and Grok 4.7 3.5968. Lower is better. Carbon had the lowest size error and Astra the lowest strength error. Coverage ranged from 10 to 22 out of 26 among entrants. Uncertainty choices matter because the six controls use judgmental half-widths of 6 and 12 points, while the submitted programs set their own.

To see how much the submitted intervals matter, we rescored every center using the controls’ fixed widths. Astra still led (3.4207), but Neon (3.4796), Fable (3.5203) and Carbon (3.5345) also beat the exponential control under this alternative. Fable’s coverage changed from 10 to 23 out of 26. The official score includes each entrant’s own uncertainty estimates. The common-width check was added after scoring.

The ranking is sensitive to study choice. Astra led the entrants in four of five study omissions. Dropping Lim put Abliterated first. Omitting Vigelsø alone put both the exponential control (3.7016) and the fast size and quality control (3.7524) ahead of Astra (3.7601). Several entrants recalled aspects of Suetta and Vigelsø. In a secondary check excluding both, the exponential control scored **4.2086**, ahead of the best entrant, Grok at **4.4671**, and Astra at **4.5529**. This comparison changes the mix of studies. It cannot isolate a memory effect or certify that the three remaining cohorts were unfamiliar.

The [frozen disclosures](../evals/aging_muscle/manifest.json) summarize prior knowledge. The overlap is more specific than those notes suggest. Opus described two weeks of immobilization followed by six weeks of cycling and remembered initial strength losses of roughly 28% and 23%. The Vigelsø plot gives 28.8% and 23.4%. Opus also described the Suetta design. Carbon gave approximate starting and follow-up values for Suetta, Vigelsø and Sarto. On checking the [Franchi methods](https://physoc.onlinelibrary.wiley.com/doi/full/10.1113/JP287003), we confirmed that Sarto had already published the same strength data. Excluding Franchi as well leaves Lim and Lagacé. The exponential control scored **2.9595**, ahead of the best entrant on those two studies, Astra at **3.2574**. Both joint omissions are exploratory and leave the original ranks intact.

Every entry missed the large increase in quadriceps volume in [Franchi et al.](https://doi.org/10.1113/JP287003). Group mean volume rose to **114.3** on the baseline index, while force returned to **99.4**. The seven volume predictions ranged from 99.2 to 100.3. Ratios of group means can differ from mean individual percentage changes. The volume measure alone does not identify what contributed to that increase.

The [measurement notes](muscle_measurements.md) give the visit definitions, sample counts, missing data, proxy timing, and conflicts between figures and text. A further test should measure size and function in the same participants over time, with follow-ups kept private until programs are frozen. These scores cannot establish an effect of retraining, supplementation or an aging intervention.

## What the scores measure

The models received two development groups from Rejc and three invented checks. A program gets the post-disuse measurements relative to the pre-disuse baseline, age, disuse duration, activity and measurement categories. The driver chooses how long to run it. Equations update relative size and strength per unit of measured size simultaneously. Their product predicts relative strength. The free state can count elapsed days, even though the driver supplies no explicit day variable.

We normalized the two endpoints separately within each group. An index of 105 means 5% above the corresponding pre-disuse summary. A wide interval can cover more observations but costs points on every prediction. For absolute error *e* and half-width *r*, the loss is (0.5 × *e* + 0.2 × *r* + max(0, *e* − *r*)) / 1.5. It is the sum of quantile losses at the 10th, 50th and 90th percentiles divided by 1.5. We average endpoints, then visits, groups and studies at each level. This gives a study with one visit as much influence as one with four. The coverage count weights all 26 measurements equally.

[Predictions](../evals/aging_muscle/predictions.json) include every center, interval radius, reference value and error, with native-unit predictions and errors. [Secondary checks](../evals/aging_muscle/diagnostics.json) group visits through day 28 and later and report interval widths, coverage and absolute errors. Those summaries weight visits equally. Only Vigelsø and Lagacé contribute later visits, so differences between periods mix measurement type, people, activity and follow-up time.

## Reproduction and limits

The [protocol commit](https://github.com/Flygon-LC/biotwinbench/commit/c880869) froze a digest of the test observations, the packet, grader formula, driver and roster before invitations. We fixed the [control implementation](https://github.com/Flygon-LC/biotwinbench/commit/680118f) during collection. Only the Rejc numbers set fitted rates. The designers had access to the published results. The [submission commit](https://github.com/Flygon-LC/biotwinbench/commit/a699fa2) records the programs and file digests before running them on the test inputs. Local commit order is an audit trail. It cannot establish what any model previously saw.

Each model had a separate working folder on a shared host with instructions to use only its packet, the arithmetic evaluator, the daily driver and its own files. We did not enforce isolation at the operating-system level. Some sessions started with project context. A separate Astra session administered the round. The four-minute target was advisory. The [manifest](../evals/aging_muscle/manifest.json) records reported prior knowledge. No prospective or clinical accuracy claim follows from this comparison.

To reproduce the round or try a new program after publication, run the following commands at the repository root. All inputs are now public. Later attempts are open evaluations and cannot join the frozen standings.

```sh
python3 -m biotwinbench.cli aging-muscle --check
python3 -m biotwinbench.cli aging-muscle --submission evals/aging_muscle/submissions/fable.json
```

For a daily trace of the opt-in simulator, save the following as `case.json` and run `python3 -m biotwinbench.cli aging-muscle --case case.json`. The numbers are illustrative. The two day-zero fields use percentages of baseline.

```json
{"age":45,"size0":90,"force0":79,"days":[7,14,120],"measure":"volume","mode":"usual"}
```
