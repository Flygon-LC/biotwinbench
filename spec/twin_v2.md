# BioTwinBench 2.0 pilot

[Live scores](https://labs.flygonlc.com/aging/bench) · [All ten components](https://labs.flygonlc.com/aging/bench#btb-suites) · [Scoring protocol](twin_v2_plan.md) · [Model equations and scores](../evals/twin_v2/LEADERBOARD.md)

## What changed when we asked for forecasts

**GPT-6.3 Astra led this run with 56.51 points out of 100. Claude Opus 5.6 scored 55.41.** Four of the six entrants beat the fixed reference of 50 and the strongest control, local ridge at 50.14. Abliterated Large v2 could not submit because of a provider billing issue. A separate Astra session administered the trial. The model families, public data and single run per entrant limit what we can infer about their relative abilities.

The most important result is how much came from the synthetic task. Astra earned 89.26 there, contributing 3.93 of its 6.51 points above reference. [Astra’s body equations](../evals/twin_v2/submissions/astra.json) used no signals from other organs. Its score on that component was identical with links disabled. Dropping it and rescaling the nine measured components to 100 gives Astra 52.87 and Opus 52.53. Astra led under each single-component omission. These are sensitivity checks, not independent trials.

| Model | Overall | Without synthetic task | With links disabled | With reference uncertainty |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 56.51 | 52.87 | 56.41 | 54.12 |
| Claude Opus 5.6 | 55.41 | 52.53 | 55.01 | 53.63 |
| Claude Fable 5.2 | 51.49 | 51.35 | 53.04 | 52.22 |
| Gemini 4 Carbon | 51.44 | 50.49 | 53.74 | 52.97 |
| Gemini 4 Neon | 46.47 | 51.02 | 46.07 | 51.80 |
| Grok 4.7 | 42.00 | 40.67 | 42.95 | 48.75 |

Only Overall sets rank. The [diagnostics](../evals/twin_v2/diagnostics.json) include a supplementary comparison that replaces every submitted forecast standard deviation with the starter’s value while preserving the predicted means. For example, Neon’s score moves from 46.47 to 51.80. An inaccurate uncertainty estimate can be costly. The link comparison changes the clinical and synthetic equations while keeping each model’s uncertainty fixed. Overall also counts excess loss twice whenever a model performs worse with links than without them on the coupling or body component. The disabled run has no extra penalty. With links enabled but before the extra penalty, Fable scored 52.26, Carbon 52.74 and Grok 42.23. The other three scores were unchanged. See `unpenalized` in the diagnostics. Under either comparison, three entries improved overall with links and three did better without them.

### Where the molecular predictions fell short

No entry beat the fixed reference on TeloBench or PolFidelityBench. **All six used exactly the same mutation equations as the starter.** Each extrapolated younger counts in proportion to age. The only differences in PolFidelityBench scores came from forecast uncertainty. Fable and Grok matched 50. With the same uncertainty all six score 50.

| Older group | Predicted substitutions | Observed | Predicted small insertions and deletions | Observed |
|---|---:|---:|---:|---:|
| POLE L424V | 26,904 | 20,160 | 1,080 | 828 |
| POLD1 S478N | 8,212 | 11,438 | 2,162 | 3,436 |

These are rounded counts per crypt, averaged first within donors and then across donors. The shared forecast overshot both measurements in one group and undershot both in the other. The [source analysis](v2_crypt.md) describes the small samples and exploratory age split. For telomeres, Astra improved on the cell culture component but did worse on blood and crypts. Its composite was 49.62. The per-source losses are under `telomere_loss` in the diagnostics. Lower losses are better within a source.

### Do other measurements help predict later visits?

For a separate check we ran the clinical equations on each held-out participant and compared errors with the aggregate calculation. The greatest absolute discrepancy across the two components and four methods was 0.000000001 in training standard deviation units after rounding. The [paired check](../evals/twin_v2/paired.json) resamples participants within studies 2,000 times, keeping each person’s visits and all models together. It reports root mean squared error and gives the 2.5th and 97.5th percentiles of the paired difference. Negative differences favor the submitted model.

| Astra test | Full error | Links disabled | Full minus disabled, percentile range | Local ridge | Persistence |
|---|---:|---:|---:|---:|---:|
| Later visits, three studies | 0.7213 | 0.7350 | −0.0265 to −0.0027 | 0.7694 | 0.8187 |
| Masked history, iPOP only | 0.9798 | 1.0064 | −0.0428 to −0.0105 | 1.0154 | 1.0042 |

For Astra, information from other channels reduced error in both comparisons. For Opus the range excluded zero only on the masked task. For the other four models both ranges included zero. The resampling holds equations fixed and omits model selection, refitting and study-to-study uncertainty. We inspected several comparisons and selected the leading entry for display. These supplementary checks carry no points and cannot establish causal connections between organs.

The next useful test would freeze the programs before a new cohort releases follow-up measurements. It should include linked molecular and functional measurements in the same people, compare against a local predictor with identical information and report missing visits. A stronger molecular test also needs enough independent donors to distinguish models that predict different rates.

## What the pilot tests

Can a model forecast two later visits for the same person? Does it still work if a measurement’s own history is missing? Does using other measurements improve its predictions? These questions motivate the new edition. The [original 200 tasks](overall_results.md) still measure accuracy on a fixed set of computations and interpretation tasks. The editions use different units.

Each model submits one program. Its equations can differ between panels. The clinical component has one recurrent system per study, reused across people and prediction horizons. Forecasts for the fourth visit use the predicted third visit. In a separate test we hide both prior readings of each iPOP measurement and try to recover its future values from the other five measurements. The driver also runs the program with links between channels removed, without refitting.

| Data source | What the entrant sees | What we score |
|---|---|---|
| [COMET-IPF](v2_clinical.md) | Aggregate moments from 24 people | Lung function and two blood RNA signals at months 8 and 12 in 24 other people |
| [Mayo PBC](v2_clinical.md) | Aggregate moments from 72 people | Four laboratory measurements near years 2 and 3 in 73 other people |
| [Stanford iPOP](v2_ipop.md) | Aggregate moments from 27 people | Six measurements at two later visits for 27 other people, including the masked test |
| [Blood telomeres](https://doi.org/10.1371/journal.pgen.1002696) | Two bulk populations | Length slopes, distribution widths and carrier differences for four cell subsets |
| [Normal intestinal crypts](v2_crypt.md) | Younger donor means in two inherited proofreading groups | Older group means for substitution counts, small insertions and deletions, and telomere content |
| [Fibroblasts](https://doi.org/10.6084/m9.figshare.18441998.v2) | Three early passage windows for six lines | Seven assays in the next two windows, including respiration, a methylation clock and a senescence proxy |
| [Muscle recovery](muscle_measurements.md) | Two groups from one study | Size and strength relative to baseline in five other studies |
| [Ten-system simulation](aging_feedback.md) | 20 younger cases with one rate change each | 20 older cases with two simultaneous changes, forecast at years 2, 4 and 6 |

The 247 clinical participants each contribute one trajectory. The 124 test participants never contribute to training transforms or model fits. The public [observations](../evals/twin_v2/observations.json) contain aggregate cross-products for the clinical panels. This lets us score affine forecasts against within-person measurements without publishing individual rows. Requiring four complete visits selects people who remained under observation. COMET and Mayo are disease cohorts, and results may differ in healthy populations or among people lost to follow-up.

TeloBench combines blood, cell culture and crypt measurements with equal weight. PolFidelityBench evaluates log mutation counts, based on just five older donors across the two groups. These are cross-sectional groups of different people. Neither test measures enzyme activity directly. The cell assays and some muscle cohorts overlap earlier trials. Related outcomes from the same study can contribute to several components, so ten components do not represent ten independent replications.

## How to read a score

For each outcome we compare a forecast and its stated uncertainty with the observation. The Gaussian log score penalizes both excessively wide uncertainty and confident misses. The [fixed starter](../evals/twin_v2/starter.json) earns 50 points in every component. It repeats the last clinical measurement, uses simple rates in the other panels and handles the synthetic organs independently. Three additional controls replace the clinical forecasts with linear extrapolation, direct ridge regression or ridge using only the target’s own history. All keep the starter’s uncertainty.

The [protocol](twin_v2_plan.md) defines the weights, denominators and conversion to points. A score above 50 indicates an improvement on the fixed forecast. The score cannot be interpreted as percent accuracy or the fraction of human aging explained. Only 10 points concern an integrated ten-system model, and all ten come from a simulator. The other 90 come from published measurements and proxies across separate samples. No person in this evaluation connects a mutation count in a crypt to later organ function.

## Reproduce the comparison

From a source checkout with Python 3.11 or later, run the following commands. The first verifies and replays the archived contest. The second regenerates the development and held-out synthetic cases. The third scores the starter as a local submission against the released test data.

```sh
python3 -m biotwinbench.cli twin-v2 --check
python3 -m scripts.draw_v2 --check
python3 -m biotwinbench.cli twin-v2 --submission evals/twin_v2/starter.json
```

To rebuild from source tables, follow the download instructions in the [COMET and Mayo](v2_clinical.md), [iPOP](v2_ipop.md), [crypt](v2_crypt.md) and [cell](aging_passages.md) notes. Put the two GEO files and pbcseq.csv under `$raw/clinical`, the Stanford downloads under `$raw/ipop`, and the crypt workbook and [culture table](https://ndownloader.figshare.com/files/33207965) directly under `$raw`. Use a scratch directory outside the checkout. The blood constants come from Tables 1 and 2 in [Aubert et al.](https://doi.org/10.1371/journal.pgen.1002696), and the muscle inputs come from the archived study summaries.

```sh
out=$(mktemp -d)
python3 scripts/build_v2_clinical.py "$raw/clinical" "$raw/clinical/pbcseq.csv" "$out"
python3 scripts/build_v2_ipop.py "$raw/ipop" "$out"
python3 scripts/build_v2_crypt.py "$raw/crypt.xlsx" --out "$out/crypt.json"
python3 -m scripts.build_v2_panel "$out" "$raw/data.csv"
python3 -m scripts.prepare_v2 "$out" "$out/public"
cmp "$out/public/commitment.json" evals/twin_v2/commitment.json
cmp "$out/observations.json" evals/twin_v2/observations.json
python3 scripts/check_v2_people.py --archive evals/twin_v2 --comet "$raw/clinical" \
  --pbc "$raw/clinical/pbcseq.csv" --ipop "$raw/ipop" > "$out/paired.json"
cmp "$out/paired.json" evals/twin_v2/paired.json
```
