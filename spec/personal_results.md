# BioTwinBench · Individual change

[Live leaderboard](https://labs.flygonlc.com/aging/bench) · [Scores and refits](../evals/personal/LEADERBOARD.md) · [Protocol](personal_plan.md) · [Local tutorial](../community/personal/README.md)

**We can forecast some differences between people. We have little evidence that the simulator's biological detail is responsible.** Six models chose forecasting rules for later strength, body composition, lung function and mobility. Five beat predicting no change on Individual change with positive lower bounds in the paired resamples. One passed both comparisons with simpler versions of its own model. After scoring, we recovered almost all of that entry's Physical gain by giving its own grip readings more weight, with no simulator inputs.

## Reading the leaderboard

Gemini 4 Neon scored 55.301 overall and GPT-6.3 Astra scored 55.250. The difference is 0.051 points. Their order reversed relative to Transfer alone. The 95% paired range for Neon's advantage over Astra on **Individual change** runs from −0.69 to +1.26 points. Neither that range nor the [previous Transfer analysis](transfer_results.md) establishes a dependable winner. We did not compute a combined uncertainty interval across overlapping samples.

The original six Transfer tests keep their scores. Adding the three new tests gives 55.30 for Neon, 54.20 for joint ridge and 53.04 for local ridge on the new Overall scale. The fixed joint ridge control still leads Transfer at 56.17. On Individual change, it falls to 50.25, including 42.43 on Lung. Local ridge scores 53.76 on Individual change and beats every entrant on Trial. These fixed regressions use the same penalty for all predictors. The entrants choose their own penalties and priors. The comparison gives no general advantage over a well-tuned statistical model.

**How much does a single reading tell us?** In an exploratory comparison after scoring, we fitted ridge with penalty 0.1 using only the last recorded value of the outcome being predicted and an intercept. It scored 53.41 on Individual change against Neon's 54.29. On Trial it reached 59.23, higher than every entrant. If a starting measurement happens to be unusually high because of noise, that same reading gets subtracted when we calculate change. Regression to the mean can therefore earn points without tracking an aging mechanism.

## What did the simulator add?

Only **Claude Fable 5.2** passed both refit comparisons on Individual change. It gained 0.610 points over its own fit without blood or simulator inputs, with a paired 95% range of +0.212 to +1.050. It gained 0.609 over its own local fit, with a range of +0.211 to +1.049. The [per-panel scores](../evals/personal/diagnostics.json) show where this happened.

| Fable | Clinical histories only | All inputs | Change |
|---|---:|---:|---:|
| Physical | 52.676 | 54.174 | +1.499 |
| Lung | 49.218 | 49.220 | +0.002 |
| Trial | 58.700 | 58.732 | +0.031 |

Physical supplied about 0.60 of the 0.61 additional points. In that panel the only extra inputs were simulator projections. For example, Fable's four-year grip error fell from 3.05 to 2.66 kg. A separate local ridge fit reached 2.64 kg using just demographics and grip history. An improvement over a model's own reduced fit can reflect how the model distributes weight across correlated columns.

**Exploratory refit after scoring.** Fable used a penalty of 31.6228 for measured grip and recent change but only 0.1732 for its favored simulator projections of grip. Large penalties pull coefficients toward zero. The official refits removed the projections while keeping those large penalties, leaving the model little access to grip history.

We repeated the fit without simulator inputs, lowering only the two grip-history penalties to 0.1732 for each grip forecast. Physical rose to **54.125**, recovering 97% of Fable's 1.499-point gain without any simulation inputs. This comparison uses the original fit to choose a penalty. It shows how much the result depends on the chosen penalties. It does not show that the two models are equivalent.

**Exploratory linear approximation after scoring.** We estimated each simulator projection as a linear combination of age, sex, levels and past changes on the 160 development participants. We used the same coefficients on the 161 held-out people. We then refit each entrant's Physical model using these linear copies in both groups. This preserves the number of features and the entrant's penalties while removing nonlinear information from the simulator at prediction time. The approximation still learns from the simulator's development outputs.

Fable scored 54.143 with linear copies, retaining 98% of its 1.499-point gain. Across all six entries, substituting linear copies changed Physical by less than 0.032 points in either direction. Matching projections from the original and combined simulations correlated between 0.993 and 1.000 on development data. The current test gives little reason to attribute the gain to the simulator's internal mechanisms. [All comparisons](../evals/personal/linear.json) are unranked and have no uncertainty intervals. Run `python3 -m scripts.linear_personal --check` from the checkout to reproduce them.

### Direct simulator errors

The model used a single age-dependent trajectory scaled to each person's first two measurements. On its own the original simulator scored 49.40 on Physical. With immune workload and replicative stress enabled, it scored 49.09. Repeating the latest reading scored 50. The following root mean squared errors are in kilograms. Lower is better.

| Forecast | Grip 4y | Grip 8y | Lean 4y | Lean 8y | Fat 4y | Fat 8y |
|---|---:|---:|---:|---:|---:|---:|
| Repeat last reading | 3.20 | 5.12 | 1.46 | 3.60 | 2.22 | 4.35 |
| Original simulator | 2.95 | 4.08 | 2.39 | 2.45 | 3.03 | 4.61 |
| Combined simulator | 2.97 | 4.01 | 2.58 | 2.65 | 3.04 | 4.62 |
| Local ridge | 2.64 | 3.91 | 1.43 | 2.25 | 2.29 | 4.20 |
| Neon | 2.64 | 3.93 | 1.42 | 2.21 | 2.26 | 4.17 |

Both simulations improved grip forecasts over repeating the last reading. Both did worse on fat at both horizons. [Mapping visceral adiposity to subtotal body fat](personal_simulator.md) is a strong assumption, so the error cannot identify a biological rate to change.

## Where forecasts failed

- **Lung function.** Neon scored 50.08. The other five scored below 50. Applying the development group's mean change to everyone scored 50.32. There were 18 predictors and only 24 development participants. These blood markers provide no direct measurement of tissue senescence.
- **Trial.** Every entrant set its explicit supplement offset to zero. Differences in baseline measurements still produced small predicted differences in change. The supplement group gained 2.56 kg more grip strength on average than the placebo group in the eligible workbook pairs. Every model predicted a difference within 0.03 kg of zero. The score rewards predicting which participants differ from their group even if the group mean is wrong.
- **Uncertainty.** Across the six entries, the average coverage of nominal 80% intervals across the four trial outcomes ranged from 53% to 67%. Neon's grip interval covered 10 of 30 test observations. Coverage and widths are reported separately from ranking.
- **Transfer to a second exercise study.** On the [72 Printes pairs](personal_external.md), all six age-and-grip refits reduced grip error from 5.08 kgf for no change to 4.52–4.53 kgf. The fixed ridge comparison did slightly better at 4.49 kgf. Mean predicted gains were 0.92–1.11 kgf versus 2.95 kgf observed. The study duration, participants, equipment and activities all differed.
- **Molecular tests.** A separate unranked check on the retained PolFidelityBench predicts the log indel contrast by copying the log substitution contrast and ignoring telomeres. It scored 79.08, above all six entries. This is a same-sample association in six test donors. It cannot validate DNA replication dynamics. The molecular tests and later function tests use different people.

[Full paired results, intervals and trial contrasts](../evals/personal/paired.json) · [Errors for every outcome](../evals/personal/diagnostics.json)

## Collection and review

We [locked the protocol and test digest](https://github.com/Flygon-LC/biotwinbench/commit/f3b764f) before invitations and [froze all six submissions](https://github.com/Flygon-LC/biotwinbench/commit/7ac8d0c) before grading. Abliterated Large v2's provider declined the run for billing. It is unranked. Each entrant worked in a separate directory with offline instructions. The six-minute target was soft. Fable and Carbon reported overruns. The administrator and Astra entrant were different sessions of the same model. The public studies or automatic project context could have been familiar to entrants. This retrospective exercise cannot guarantee training-data isolation.

Entrants flagged small samples, noisy starting measurements, redundant simulator projections and the absence of supplement outcomes in development. The [submitted policies and hypotheses](../evals/personal/submissions) and [run notes](../evals/personal/manifest.json) preserve the assumptions behind each fit.

## How this extends the existing benchmark

The research question is whether a measurement in one system helps forecast what happens in another part of the same person. We kept all [six Transfer results](../evals/transfer_v3/LEADERBOARD.md), including TeloBench and PolFidelityBench. The new [Individual change protocol](personal_plan.md) tests 14 later outcomes across three panels. Overall equals (2 × Transfer + Individual change) / 3. Those weights are design choices. Some people and outcomes appear in both tracks, so counting them twice would exaggerate the amount of independent evidence.

| Panel | Development → test | Early information | What was predicted |
|---|---:|---|---|
| [Physical](v3_physical.md) · 40% | 160 → 161 | Age, sex, two visits and [two simulator runs](personal_simulator.md) | Change in grip, subtotal lean mass and subtotal fat mass about four and eight years after the second visit |
| [Lung](lung_change.md) · 30% | 24 → 24 | Age, sex, lung tests and six blood RNA markers at baseline and month 4 | Change in FVC and DLCO from month 4 to months 8 and 12, in percentage points of predicted function |
| [Trial](personal_external.md) · 30% | 30 → 30 | Baseline age, function, lean mass and blood markers in a resistance training trial | Change over 12 weeks in grip, lean mass, knee extension and Timed Up and Go time under a different supplement assignment |

Only records with the required follow-up measurements entered these comparisons. We did not model dropout or death. The California participants are the same as in Trajectory. The time between their visits is approximate. COMET-IPF reuses an earlier participant split. Its public expression arrays may share preprocessing across visits. Neither source was new to the team.

Xu Liu and Bo Chen's [trial deposit](https://doi.org/10.17632/zwmhyt6vd2.1) describes 70 randomized participants, its workbook contains 61 matched records and the [related paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12384908/) reports 60 randomized. The stated age range of 60–75 excluded one placebo record. We used the 60 eligible pairs as recorded. We do not know why the counts differ. Both arms trained. The fit used the placebo arm only and could not estimate an effect of antioxidant vitamins from that arm alone. The test measures prediction under changed conditions. It cannot establish a person's response under an alternative assignment.

The workbook and paper also differ slightly on outcomes. Table 2 in the [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12384908/) gives mean gains of 1.16 kg for grip and 1.02 kg for knee extension in the placebo arm. The age-eligible workbook pairs give 1.11 kg and 0.93 kg. The supplement arm agrees to two decimals on both. All scores use the workbook as specified before the run. We therefore treat the deposit and the paper as distinct sources.

### What earns points

Each entry specifies how much to shrink each regression coefficient, what value to shrink toward, a possible average offset and an interval width. The [same engine](../biotwinbench/challenge/personal_engine.py) fits all entries using development summaries alone. These entries are choices within a constrained statistical model. The simulator supplies optional predictions for the physical panel.

For each outcome, let B be the squared error of predicting zero change and M the model's squared error, averaged over test participants. The score is 100 × B / (B + M). One quarter uses errors as observed. Three quarters use the variance of errors after removing each method's average error. This centering is for evaluation only. A forecast that assigns everybody the same change gets exactly 50 on the centered part, even if the group mean is perfect. The overall scale measures relative error, not percent correct.

We refit each method with only the outcome's own history and demographics, and separately with clinical histories but without blood and simulator inputs. The [paired analysis](../evals/personal/paired.json) resamples whole people within each study 2,000 times. It keeps every person's outcomes together across models. The prespecified rule requires the lower endpoints of both 95% ranges for the gain to exceed zero. These ranges condition on trained fits and ignore multiple comparisons. They describe Individual change only. They cannot establish a reliable Overall ranking or the causal role of a measurement.

## Reproduction and attribution

Run `python3 -m biotwinbench.cli personal --check` from the checkout with Python 3.11 or later. It verifies the frozen inputs, recomputes scores from aggregate moments and checks the digest of the paired analysis. [Try your own forecast](../community/personal/README.md). New runs on these released summaries are unranked.

For a full reconstruction, use a private folder outside the repository and a Python analysis environment with NumPy and openpyxl. The run used Python 3.13, NumPy 2.5.5 and openpyxl 3.1.5. Follow the [physical workbook instructions](v3_physical.md) and [GEO download instructions](lung_change.md) to put DIB4.xlsx, jcfjfh8ybk0.xlsx, GSE132607_series_matrix.txt.gz and GPL15207.txt in the same directory. Set the shell variable `inputs` to that directory, then run

```sh
curl -fsSL https://data.mendeley.com/public-api/zip/zwmhyt6vd2/download/1 -o "$inputs/trial.zip"
unzip -p "$inputs/trial.zip" '*/original data.xlsx' > "$inputs/trial.xlsx"
curl -fsSL https://data.mendeley.com/public-api/zip/y4hh6s84g2/download/1 -o "$inputs/printes.zip"
unzip -p "$inputs/printes.zip" '*/Research Data.xlsx' > "$inputs/external.xlsx"
python3 -m scripts.build_personal "$inputs"
python3 -m scripts.paired_personal "$inputs" --check
```

The second check recomputes prediction errors on individual records, comparisons, interval coverage and the separate grip forecasts. Keep workbooks, IDs and individual predictions local. See the [physical](v3_physical.md), [lung](lung_change.md), [trial and external dataset credits](personal_external.md) for sources and terms. We selected visits and participants, converted units, calculated changes and published aggregate summaries. The Mendeley workbooks used here are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## What would count as progress?

Keep this evaluation fixed. The next addition should use measurements from the **same people** at several dated visits in a second cohort. A study that records both molecular changes and later functional outcomes would let us test the missing link between the two tracks. Forecast a masked future visit before seeing the outcomes, log losses to follow-up and deaths, and use only predictors available at the prediction date. Refit both a statistical comparison and a version of the simulator without the proposed link on the same early data.

For a stronger claim, look for a reproducible improvement in errors in physical units, calibrated uncertainty and a gain that survives refitting and transfer to another cohort. A separate held-out intervention could then test predicted group responses. A higher Overall score alone cannot validate a model of human aging.
