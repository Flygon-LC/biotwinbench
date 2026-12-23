# BioTwinBench 3.0 · Can forecasts transfer to other people?

[Leaderboard](../evals/transfer_v3/LEADERBOARD.md) · [Protocol](transfer_plan.md) · [Source files](../evals/transfer_v3) · [Try it locally](#try-it-locally)

**Joint ridge scored 56.175/100, above all six entrants.** GPT-6.3 Astra led the submitted programs at 55.859. Gemini 4 Neon was 0.054 points behind. The middle 95% of paired resampled differences between the two ran from −0.175 to +0.271. That gap does not give us a reliable ordering. Astra’s difference from joint ridge was −0.315 [−1.068, +0.575]. These are descriptive ranges for the observed populations.

| Model | Overall | Follow-up | TeloBench | PolFidelityBench |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 55.86 | 53.79 | 49.99 | 78.26 |
| Gemini 4 Neon | 55.81 | 53.94 | 50.11 | 76.42 |
| Gemini 4 Carbon | 55.68 | 53.97 | 48.32 | 76.71 |
| Claude Opus 5.6 | 55.59 | 54.10 | 49.96 | 73.11 |
| Claude Fable 5.2 | 55.16 | 53.44 | 49.76 | 74.30 |
| Grok 4.7 | 54.81 | 52.88 | 47.59 | 77.46 |
| Joint ridge · control | 56.17 | 54.66 | 48.25 | 76.18 |
| Local ridge · control | 52.68 | 53.35 | 50.00 | 50.00 |
| Persistence · control | 50.00 | 50.00 | 50.00 | 50.00 |
| Linear trend · control | 38.44 | 35.55 | 50.00 | 50.00 |

Opus led entrants on Follow-up. Only Neon beat the reference on TeloBench, by 0.114 points. All entrants scored above 73 on PolFidelityBench. Substitution and insertion/deletion contrasts were already strongly correlated in the development data. That result concerns a missing assay in the same tissue sample, a much narrower question than simulating DNA replication.

## What did the links add?

**All six programs improved over their own disconnected versions. None passed the prespecified test against a separately fitted alternative.** Removing off-diagonal coefficients can break a balance between inputs. A model trained from the start on just one measurement can learn a better rule for that measurement.

The table below excludes both molecular tests and all masked runs. Each number is a gain in follow-up points with full histories. Positive numbers favor the entrant. The first comparison switches links off without a refit. Local ridge fits each outcome using only its own history. Joint ridge uses all available channels. Both regressions can learn a separate map per horizon and mode. Entrants have to reuse a single recurrence per panel.

| Entrant | Minus its own disconnected forecast | Minus local ridge | Minus joint ridge |
|---|---:|---:|---:|
| Astra | +1.476 [0.988, 2.008] | −0.140 [−1.210, 0.934] | −0.010 [−1.092, 1.089] |
| Neon | +1.708 [1.189, 2.255] | +0.027 [−0.924, 1.018] | +0.158 [−0.837, 1.138] |
| Carbon | +1.386 [0.874, 1.931] | +0.101 [−0.631, 0.896] | +0.231 [−0.496, 0.961] |
| Opus | +1.643 [1.118, 2.207] | +0.222 [−0.610, 1.107] | +0.352 [−0.475, 1.186] |
| Fable | +1.326 [0.788, 1.931] | −0.587 [−1.277, 0.118] | −0.456 [−1.057, 0.143] |
| Grok | +1.337 [0.751, 2.010] | −1.314 [−1.996, −0.634] | −1.183 [−1.702, −0.659] |

Using the [paired replay](../scripts/paired_transfer.py), we resampled complete records within each panel 2,000 times. Both molecular tasks used the same donor draws for Overall. The brackets show the 2.5th and 97.5th percentiles of differences after recomputing the baseline on each draw. A pass requires both the disconnected and local ridge comparisons to stay above zero at the lower endpoint. The [paired file](../evals/transfer_v3/paired.json) also includes supplementary Overall comparisons between every pair of entrants. None of these ranges adjusts for multiple comparisons, trying several methods, changes in calibration or training, or selection of a new population.

**Where the control gained ground.** With each target’s prior readings hidden, joint ridge scored 56.21 against 52.91 for Opus, the best entrant in that condition. With full histories Opus scored 54.50 against 54.15 for joint ridge. Reconstructing a measurement from others and forecasting a change from a known starting point reward different choices of coefficients.

For a concrete example, the [errors](../evals/transfer_v3/diagnostics.json) for the final California visit show grip strength RMSE of 4.12 kg for Astra, 4.03 kg for joint ridge and 5.12 kg for persistence. At the first follow-up, Astra’s lean mass RMSE of 1.66 kg exceeded the persistence error of 1.46 kg. The diagnostics list full-history errors by horizon, then channel in [packet order](../evals/transfer_v3/packet.json). Logged outcomes remain on log scales.

## Collection and entrant feedback

We committed the [protocol and test digest](https://github.com/Flygon-LC/biotwinbench/commit/e9b6dd0) before inviting seven sessions. We then committed [six submissions and one absence](https://github.com/Flygon-LC/biotwinbench/commit/3a28bb5) before scoring. Abliterated Large v2’s provider reported a billing failure. It received no score or rank. Separate GPT-6.3 Astra sessions administered the round and entered it. Sessions ran in different directories on a shared machine with instructions to work offline. Tools and automatic context can differ. There was no technical isolation guarantee.

Several entrants recognized public study designs. No entrant reported using held-out values. The operator had access to the sources before the round. Some sessions ran beyond the soft six-minute target. Read the [entry notes](../evals/transfer_v3/manifest.json) and archived hypotheses for details.

Entrants identified three important limitations. First, the development summaries cannot show individual outliers or support ordinary participant-level cross-validation. Second, blood test patterns during liver disease may transfer poorly to a population with different visit timing and health status. Third, the single starting visit in Mobility makes the velocity term identically zero. The engine requires that field for consistency with the other panels.

## What changed

The benchmark now asks each model to write one set of forecasting equations per panel. We apply the equations to new people without adjusting the coefficients. Where two follow-up visits are available, the first forecast becomes the input for the second. We also ask what happens when the history of the target measurement is missing. The [original tasks](../evals/overall/LEADERBOARD.md), [2.0 pilot](../evals/twin_v2/LEADERBOARD.md), [2.1 follow-up](../evals/linked_v21/LEADERBOARD.md) and synthetic simulators contribute no points.

| Component | Weight | Development → test | What we predict |
|---|---:|---|---|
| [Trajectory](v3_physical.md#trajectory) | 25% | 160 → 161 disjoint California participants | Grip, subtotal lean mass and subtotal fat mass at the third and fourth visits, roughly four and eight years after the second |
| [Mobility](v3_physical.md#mobility) | 20% | 124 in Kosovo → 328 in California | Grip and log Timed Up and Go duration after one visit interval |
| [Systems](v3_assays.md#systems) | 20% | 145 at Mayo → 55 at Stanford | Log bilirubin, albumin and log platelets at the next two visits |
| [Vitals](v3_vitals.md) | 15% | 754 → 606 older adult hospital records | Heart rate, oxygen saturation, mean arterial pressure and breathing rate in two successive six-hour windows in another hospital system |
| [TeloBench](v3_assays.md#molecular-contrasts) | 10% | 7 POLE → 6 POLD1 donors | Relative telomere content from substitution and insertion/deletion counts |
| [PolFidelityBench](v3_assays.md#molecular-contrasts) | 10% | Same 7 → 6 donors | Small insertion/deletion counts from substitutions and relative telomere content |

The source notes linked above give credits, licenses, exclusions, units and download instructions. [RoyChoudhury’s Rancho Bernardo data](https://doi.org/10.17632/pfxd9j49xg.4) supply both California tests. We removed every trajectory participant from the mobility test. Mobility therefore changes studies but the destination population is familiar from trajectory development. The ICU panel tests short-term prediction. No records connect the studies to form a single person.

## How to read a score

The score for one outcome at one horizon is `100 × B / (B + M)`, where B and M are the reference and model mean squared errors. Matching the reference earns 50. Halving its error earns 66.67. The scores average over outcomes and horizons, so this conversion does not work backwards on Overall.

- With prior readings available, the reference repeats the latest value. This condition contributes 75% of each longitudinal panel.
- In the other 25%, we remove all previous readings of the outcome being predicted. The reference predicts the historical population mean. The entrant uses the same equations in both conditions.
- The two molecular tests use 65 development and 44 test crypts. Each test hides one measurement and supplies the other two. Each value is a log difference from the donor’s other samples. Each donor counts equally. A zero contrast earns 50. These scores cannot establish telomerase activity, DNA proofreading rates or aging trajectories.
- Follow-up combines the first four rows, rescaled to 100. Overall combines all six. There are no points for submitting more complex equations or for beating a control. The forecast with links removed is a diagnostic.

## Limits of transfer

A test cohort supplies its own calibration from early readings, including the readings we later mask. This requires a group of people at deployment. It does not simulate receiving just one new patient. No later measurement enters calibration. Requiring complete follow-up selects returnees and longer hospital stays. Age, disease, visit spacing, instruments and care differ across sites. The blood panel transfers from annual liver disease visits to typically shorter intervals between visits labeled healthy. The ICU sample uses the first 2,000 filenames at each site before exclusions.

The two molecular tests share six test donors. They measure covariation within a donor at one time, conditional on two other assays. Sampling or assay effects could explain correlations. Neither test connects molecular differences in an individual to that person’s later function. A credible next test would collect those measurements together, freeze equations before follow-up, and compare against a separately fitted local forecast at a genuinely new site.

## Try it locally

Use Python 3.11 or later. This takes only the standard library and the checkout. No accounts, API keys or participant files are required.

```sh
git clone --depth 1 https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
python3 -m biotwinbench.cli transfer --init my-run
(cd my-run && python3 -B transfer_engine.py)
python3 -m biotwinbench.cli transfer --submission my-run/answer.json
python3 -m biotwinbench.cli transfer --check
```

The starter scores 50. Edit the coefficients and hypothesis in `my-run/answer.json`, keeping the packet ID and dimensions. For example, a negative diagonal level coefficient moves a forecast toward the population mean. Follow the [entry format](../evals/transfer_v3/INSTRUCTIONS.md). The standalone engine uses development data. The submission command returns unranked test scores and errors using the public archive. It does not upload anything. The final command verifies the frozen submissions and replays the official leaderboard.

To share a method, open a pull request with your JSON program under `community/transfer_v3/<name>/answer.json` and a brief README describing how you chose the coefficients, which results you saw and what failed. Include aggregate results only. Never submit source records or identifiers. These comparisons remain separate because the test summaries are now public.

## Rebuild from sources

For the optional source-level check, follow the [physical](v3_physical.md#rebuild-locally), [blood and molecular](v3_assays.md) and [hospital](v3_vitals.md#rebuild-locally) instructions. Place all required files in a single directory outside the repository and use a Python environment with NumPy 2.5.5 and openpyxl 3.1.5. Run the following from the checkout with `inputs` set to that directory.

```sh
python3 -m scripts.build_transfer "$inputs"
OPENBLAS_NUM_THREADS=1 python3 -m scripts.paired_transfer "$inputs" --check
```

The first command verifies the two sets of aggregate moments. The second checks the aggregate errors against predictions on the individual records, then reproduces paired comparisons. The standard-library replay verifies the digest of those comparisons. It cannot resample participants without the source records.
