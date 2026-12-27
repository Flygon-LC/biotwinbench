# BioTwinBench

**Can models forecast how human function changes over time?**

[![Repo](https://img.shields.io/badge/GitHub-Flygon--LC%2Fbiotwinbench-blue)](https://github.com/Flygon-LC/biotwinbench)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Flygon%20Labs-emerald)](https://labs.flygonlc.com/aging/bench)
[![Version](https://img.shields.io/badge/Version-0.12.22%20(Bradshaw)-purple)](devlog.json)
[![License](https://img.shields.io/badge/License-Apache--2.0-lightgrey)](LICENSE)

BioTwinBench is an open-source Python project for studying aging across scales, from molecular damage and cell turnover to organ function. It includes reproducible simulators, model evaluation suites and offline reports. The core package runs on Python 3.11 or later without third-party dependencies.

## TeloBench · What can a telomere measurement predict?

- **[Does a twin’s blood test help?](studies/telomere/readout/README.md)** In 100 Swedish families, the original twin model usually beat one using a stranger’s readings. A model that learned how much weight to give each of the person’s own two visits did better still.
- **[Which blood tests improve a ten-year forecast?](studies/telomere/cardiorenal/README.md)** Three heart and kidney markers improved forecasts in two later U.S. surveys. Adding telomere length gave no clear further gain.

[Browse the studies and replay instructions](studies/telomere/README.md) or download the [twin demo](studies/telomere/readout/demo.html) or [blood test demo](studies/telomere/cardiorenal/demo.html) and open it in a browser. Both work offline. These exploratory studies leave the [benchmark scores](evals/visit/LEADERBOARD.md) unchanged.

## Exercise recovery · Five runs per model

[Live comparison](https://labs.flygonlc.com/aging/bench#exercise) · [Reproduce the study](studies/exercise/README.md) · [Scoring plan](studies/exercise/PLAN.md)

We locked 180 attempts from 36 models before retrieving exercise outcomes for 2,227 adults. Fifteen models returned five valid answers within the token limit. When one signal was missing during exercise, adding the other signals reduced mean squared error by 4.25% and 3.60% in two later US surveys. This separate short-term test leaves the ten-test Overall unchanged.

## BioTwinBench · Research preview

[Live scores](https://labs.flygonlc.com/aging/bench) · [All ten tests](https://labs.flygonlc.com/aging/bench#btb-suites) · [Score archive](evals/visit/LEADERBOARD.md) · [Results and limitations](spec/visit_results.md) · [Locked protocol](spec/visit_plan.md)

**Does a simulation of aging improve a forecast beyond a person's earlier measurements?** We used two early visits to predict grip strength, lean mass and fat mass in 224 adults. The calibrated simulator scored **50.45**, up from 48.12 for the original. Refitting without the simulated age trend scored 50.58. Both fits can learn a linear age trend. Calibration improved lean and fat forecasts relative to the original simulator. Repeating the last reading still gave smaller errors for both. A separate grip forecast in 55 people did worse than repeating the last reading.

**One Overall score out of 100.** The six Transfer tests contribute 60%, including TeloBench and PolFidelityBench. Individual change contributes 30% and Next visit 10%. We keep all [previous nine scores](evals/personal/LEADERBOARD.md). A score of 50 matches the reference. Points measure relative forecast error. They do not measure the percentage of aging explained.

**Gemini 4 Neon led six entries at 54.86/100**, just 0.04 points ahead of GPT-6.3 Astra. Fable led Next visit at 51.05. Each entrant chose a mixture of eight forecasts. Neon assigned zero weight to the new calibrated simulator on every outcome. The leaderboard cannot tell us whether those mechanisms are valid. The test is retrospective and reuses 213 earlier grip outcomes. [See the direct comparisons](spec/visit_results.md).

**Versioning.** BioTwinBench is in development. We reserve 1.0 for the first formal benchmark release. Labels such as 2.0 and 3.0 identify past experiments. The package has a separate [build history](devlog.json). Earlier results remain reproducible.

### Run the simulator and replay the scores

Use Python 3.11 or newer. The demonstration and score replay run locally with the standard library.

```sh
git clone --depth 1 https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
python3 -m biotwinbench.cli visit --example
python3 -m biotwinbench.cli visit --check
```

[Change the example or submit a local blend](community/visit/README.md) · [Try an Individual change forecast](community/personal/README.md) · [Earlier simulator checks](spec/personal_results.md)

## Transfer · Six retained tests

[Scores by test](https://labs.flygonlc.com/aging/bench#transfer) · [Results and limits](spec/transfer_results.md) · [Locked plan](spec/transfer_plan.md) · [Original archive](evals/transfer_v3/LEADERBOARD.md)

The four follow-up panels cover 1,150 held-out records and account for 80% of Transfer. TeloBench and PolFidelityBench each account for 10% and use samples from the same six test donors. The [founding suites](evals/overall/LEADERBOARD.md) and synthetic experiments retain separate archives.

**Joint ridge scored 56.17/100 on Transfer**, above all six entrants. Astra led the entries with 55.86, just 0.054 points ahead of Neon. Their order varied across resamples. On follow-up forecasts with full histories, all six models beat their own forecasts with links removed. None showed a clear gain over a regression fitted separately to each outcome’s own history. [See the paired checks](spec/transfer_results.md#what-did-the-links-add).

To run this part separately, use `python3 -m biotwinbench.cli transfer --init my-transfer`. [See the format](evals/transfer_v3/INSTRUCTIONS.md) and [local scoring guide](spec/transfer_results.md#try-it-locally).

## Archived experiments

## BioTwinBench 2.1 · linked follow-up · software release 0.12.19

[2.1 scores](https://labs.flygonlc.com/aging/bench#linked-21) · [By study](https://labs.flygonlc.com/aging/bench#linked-studies) · [Results and limits](spec/linked_results.md) · [Scoring rules](spec/linked_plan.md) · [Reproducible archive](evals/linked_v21/LEADERBOARD.md)

**Do extra lab, genetic and cellular measurements help forecast later function?** We linked measurements across visits for 1,388 participants in five independent public studies. Each entrant submitted a regression rule before we assigned participants to five folds. We scored ten outcomes on held-out people, then repeated every fit with clinical predictors alone.

**Astra led Overall at 53.36/100.** On Follow-up it scored 50.215, just 0.007 ahead of Neon. All six models scored slightly lower with extra measurements than with their own clinical-only fits. Every entrant’s paired range included zero. The extra predictors helped Astra in 13 of 20 alternate splits, with an average gain of 0.010 points. They helped each other model in zero to eight splits. All six models kept their pilot rank.

Overall averages Follow-up and the previous pilot. A reference forecast earns 50 out of 100 on its test. TeloBench and PolFidelityBench come from the pilot and count once. The split is new, but the studies were already public. These results measure predictive performance in particular cohorts. They cannot validate a simulation of human aging.

```sh
python3 -m biotwinbench.cli linked --check
```

## BioTwinBench 2.0 pilot · software release 0.12.18

[Pilot leaderboard](https://labs.flygonlc.com/aging/bench#pilot-20) · [Ten components](https://labs.flygonlc.com/aging/bench#pilot-components) · [Scoring rules](spec/twin_v2_plan.md) · [Results](spec/twin_v2.md) · [Reproducible archive](evals/twin_v2/LEADERBOARD.md)

**How well can a model forecast later measurements from earlier ones?** Each entrant submits one executable program with equations for several scales. The driver forecasts two later visits for the same people, withholds one biomarker’s history at a time and repeats forecasts with links disabled. The three cohorts include 247 people, 124 held out. Separate panels test telomere distributions, mutation counts, cell aging and muscle recovery. The last ten points come from a synthetic ten-system stress test.

**Astra scored 56.51/100 and Opus 55.41.** Omitting the synthetic component and rescaling gives 52.87 and 52.53. Astra used no cross-organ signals in that simulation. No entrant beat the reference on TeloBench or PolFidelityBench. All six used the same mutation-count forecasts, with different uncertainty estimates. A separate Astra session administered the pilot. Public sources may be familiar to entrants.

The Overall score combines forecast error and uncertainty on a 100-point scale. Matching the fixed reference earns 50. Scores cannot be compared with the original pass rate. This pilot cannot tell us what fraction of human aging can be simulated.

```sh
python3 -m biotwinbench.cli twin-v2 --check
python3 -m scripts.draw_v2 --check
```

## Original 200-task Overall · 0.12.17

[Interactive leaderboard](https://labs.flygonlc.com/aging/bench#overall-200) · [All 18 suites](https://labs.flygonlc.com/aging/bench#suites-200) · [Results and submissions](evals/overall/LEADERBOARD.md) · [Scoring plan](spec/overall_plan.md)

**Overall is the share of the original 200 tasks passed, out of 100.** Each pass adds half a point. TeloBench (35 telomere tasks) and PolFidelityBench (35 polymerase fidelity tasks) already count toward Overall. Skipped tasks earn no points. A model that submitted nothing has no rank. The fixed set keeps the original scope even though the project now includes a separate 24-task developmental suite.

**Claude Fable 5.2 and GPT-6.3 Astra tied at 86.5/100** with 173 passes each. Fable led TeloBench (29/35). Gemini 4 Neon and Gemini 4 Carbon led PolFidelityBench (32/35). Carbon and Abliterated Large v2 submitted partial runs. Claude Opus 5.6 submitted no answers. The [results report](spec/overall_results.md) explains the coverage gaps and checks how two ambiguous tasks affect the ranking.

The [five aging experiments](https://labs.flygonlc.com/aging/bench#aging-experiments) have separate scores. A model’s ability to reconstruct simulated injuries, for example, cannot establish that its predictions hold in people.

**Longitudinal check.** We compared changes in lung function with baseline blood gene expression in 59 people with idiopathic pulmonary fibrosis. Adding six genes raised 12-month prediction error for both outcomes. The difference for gas transfer was uncertain. This [unranked comparison](spec/lung_change.md) uses public measurements and tests predictions in this cohort only.

```bash
python3 -m biotwinbench.cli overall --check
```

## Version 0.12.16 · Can blood markers predict strength and lung function?

**[Scores out of 100](https://labs.flygonlc.com/aging/bench)** | [Organ function](evals/aging_function/LEADERBOARD.md) | [Survey sources](spec/function_sources.md) | [Results and caveats](spec/function_results.md)

Seven models chose coefficients using aggregate measurements from 3,396 people. We tested peak knee force, lung function and grip strength on 3,640 other respondents in later survey cycles. **Astra scored 57.64/100, versus 56.58 for the body reference and 57.51 for a simple blood regression.** The top five models were within 0.12 points, and simple blood regression trailed first by 0.13. Another sample could change this order. Separate Astra sessions ran and entered the round. Scores measure average explained variation across three outcomes. They cannot measure progress toward solving aging.

The simulated tissue state tracked age closely. Removing age and tissue interactions improved every entrant’s score. A separate [six-gene lung tissue check](spec/lung_transfer.md) also failed to improve consistently across two studies. The underlying simulator is unchanged.

```sh
python3 -m biotwinbench.cli aging-function --check
```

---

## Version 0.12.15 · Predicting muscle size and strength together

**[Model scores](https://labs.flygonlc.com/aging/bench)** · [Muscle leaderboard](evals/aging_muscle/LEADERBOARD.md) · [Study measurements](spec/muscle_measurements.md) · [What failed](spec/muscle_results.md)

Seven models each wrote daily equations after seeing two groups from one development study. We ran those equations on nine groups in five other studies. The model starts with the measured size and strength after disuse. It must predict both at follow-up. Several entrants recalled some of the five test studies. This is a retrospective comparison of published group summaries.

**Only GPT-6.3 Astra beat the simple exponential control** on the five-study interval score (3.3674 versus 3.5673, lower is better). Omitting Vigelsø alone put the control ahead of every model. A separate Astra session administered this round.

Our [fast muscle response](spec/aging_muscle.md) cut mean absolute strength error from 16.92 to 4.55 baseline points relative to the frozen tissue model. The exponential control had less error on both size and strength. The fast module stays experimental and the default aging simulator is unchanged.

The [molecular checks](spec/aging_molecular.md) show why a match on the earlier 75 adult targets leaves key mechanisms unresolved. Different amounts of telomere loss and extension can give identical net change. Two different proofreading and repair rates also produce the same count of copying errors. Separate measurements for blood cell types and mutation classes expose differences the earlier model cannot represent.

Run these checks offline from the repository root.

```sh
python3 -m biotwinbench.cli aging-muscle --check
python3 -m biotwinbench.cli aging-molecular
```

---

## Version 0.12.14 · Predicting later passages of human fibroblasts

**[Cell aging leaderboard](https://labs.flygonlc.com/aging/bench)** · [Model scores](evals/aging_passages/LEADERBOARD.md) · [Sources and methods](spec/aging_passages.md) · [Submitted equations](evals/aging_passages/submissions)

Seven models wrote equations for cycling, stressed and arrested cells, telomere maintenance and damage from copying errors. Each received early measurements from six human fibroblast lines. We [locked the programs](https://github.com/Flygon-LC/biotwinbench/commit/c7cd313) before a [public draw](https://api.drand.sh/public/6751440) selected regions from later microscope images. The test also includes previously published measurements of cell diameter, doubling rate and relative telomere length. Both sources are public and may be familiar to models.

**GPT-6.3 Astra scored 0.4836 overall, against 0.5681 for persistence. Lower is better.** Claude Fable 5.2 led on the newly measured images. Claude Opus 5.6 led on the complementary tiles from those same images. Only Grok 4.7 beat persistence on relative telomere length. A linear trend beat every model on cell diameter. These results test prediction in culture and cannot establish that a model reproduces the underlying mechanisms of aging.

Run `python3 -m biotwinbench.cli aging-passages --check` from this checkout to reproduce the rankings with the Python standard library.

---

## Version 0.12.13 · Can AI build a simulator of adult aging?

**[Executable simulation leaderboard](evals/aging_simulation_v1/LEADERBOARD.md)** · [Interactive rankings](https://labs.flygonlc.com/aging/bench#simulation) · [Sources and limitations](spec/aging_simulation.md)

Seven models received a common mathematical framework with rules for conserving tissue sites. Each had to write its own starting conditions, dynamics, organ measurements and uncertainty estimates. The [tests](evals/aging_simulation_v1/packet.json) cover 11 tissue compartments, ages 20–90 and daily recovery after tissue loss. We compared their output against 75 human group measurements and derived contrasts.

**Opus passed three of six tests. The other five submitted simulators passed two each.** All six passed telomere length and mutation accumulation. Opus also passed grip strength. No entry passed tissue RNA, arterial stiffness or volume recovery. Abliterated returned no program in two attempts. First-place Opus reported tuning its equations to values it remembered from published studies, possibly including the target studies. Fable also used remembered values. These retrospective results can reward recall.

For arterial stiffness, the simple control had less error than every entrant. Its mean absolute error was 6.02 index points, compared with 10.39 for the closest entrant, Astra. Holding cell fractions at age-20 levels reduced arterial error for five of the six entrants. This post hoc comparison did not affect the rankings.

**What the test can establish.** Programs can match a measured rate for different reasons. In one check we changed telomere loss, maintenance, proofreading and repair while preserving net changes. All 75 predictions still matched the original program to nine decimal places. Neither aggregate accuracy nor the [earlier synthetic recovery scores](evals/aging_recovery_v3/LEADERBOARD.md) measure how much of human aging has been solved.

Run these commands in the repository root to verify every entry and export a simulator's annual and daily states.

```sh
biotwinbench aging-simulation --check
biotwinbench aging-simulation --trajectory evals/aging_simulation_v1/submissions/opus.json > states.json
```

## Version 0.12.12 · Measuring recovery over time

**Early muscle MRI and liver CT recovery exceeded the model estimates.** In [repeated human measurements](spec/aging_longitudinal.md), older controls regained 64% of lost quadriceps volume in two weeks of retraining. The combined simulator closed 2.6% of the corresponding functional-site gap. Fibre-area results were mixed. The mismatch may reflect how tissue size maps to function, so it cannot identify the repair rate. The new [offline report](evals/aging_longitudinal.json) compares muscle and liver recovery across 24 visits. Older muscle also showed a larger rise in a senescence marker. Even uninjured simulations reproduce that direction, so this agreement provides weak evidence about clearance.

**[Recovery leaderboard · Round 3](evals/aging_recovery_v3/LEADERBOARD.md)** · [Interactive rankings](https://labs.flygonlc.com/aging/bench#recovery) · [Protocol and limitations](spec/aging_recovery_v3.md)

The new pilot adds a no-change control, a second year of observations and an autophagy measurement. Models estimate five-year outcomes on 28 synthetic cases. Check the per-mechanism scores to see how often each model mistakes normal recovery for a hidden change. Five of seven entrants identified all 28 settings correctly. All unchanged cases were above the oldest training age, which limits comparisons across settings. The leaderboard command now defaults to round 3.

```sh
biotwinbench aging-longitudinal --html exports/aging_longitudinal.html > visits.json
biotwinbench aging-leaderboard --check --html exports/aging_recovery_v3.html
```

## Version 0.12.11 · Immune workload, tissue renewal and recovery

**What happens when a tissue struggles to clear and replace cells?** [Two optional feedback mechanisms](spec/aging_feedback.md) track the cost of repeated renewal and sustained demand for immune clearance across ten organ systems. In separate injuries at age 80, the simulated fraction of lost function recovered after five years fell from 88.1% to 83.2% on average.

The new mechanisms showed **no consistent improvement over age alone** against [human blood telomere measurements](spec/aging_telomeres.md). The [comparison](evals/aging_feedback.json) includes both survey directions, held-out RNA and seven organ profiles. The original equations remain the default.

**[Recovery leaderboard · Round 2](evals/aging_recovery_v2/LEADERBOARD.md)** · [Interactive rankings](https://labs.flygonlc.com/aging/bench#recovery-v2) · [Rules and limitations](spec/aging_recovery_v2.md)

Models now receive the difference between the injured tissue and its matched peer at one year, with the separate year-one trajectories hidden. The [first pilot](evals/aging_recovery/LEADERBOARD.md) remains reproducible using its explicit archive path. Both rounds score predictions about synthetic cases.

```sh
biotwinbench aging --feedback combined --scenario impaired_clearance --injury-organ renal --injury-age 80 --html exports/whole_body_feedback.html
biotwinbench aging-feedback --html exports/aging_feedback.html > comparison.json
biotwinbench aging-leaderboard --archive evals/aging_recovery_v2 --check --html exports/aging_recovery_v2.html
```

## Version 0.12.10 · Tissue RNA and senescence

**Can the simulation distinguish how tissues age?** The [new comparison](spec/aging_rna.md) fits RNA readouts on 451 GTEx donors and tests them on 438 other donors across eight tissue systems. Tissue-specific calibration lowered error relative to a single shared slope by 42.6% for CDKN2A and 8.8% for CDKN1A. Only the CDKN2A gain held up across the central 95% of [donor resamples](evals/aging_rna_sampling.json). A tissue-specific linear age trend did about as well as the simulator for both genes. The calibrated CDKN2A ordering reversed all three comparisons against independent p16 staining. These results support a limited RNA readout and leave the cell transition rates unchanged.

```sh
biotwinbench aging-rna --html exports/aging_rna.html > tissue_report.json
biotwinbench aging --rna --end-age 69 > body_with_rna.json
```

Explore each tissue, switch genes and compare all six methods offline. [Scores and curves](evals/aging_rna.json) · [Donor resampling](evals/aging_rna_sampling.json) · [Evaluation plan](spec/aging_rna_plan.md) · [Aging recovery leaderboard](evals/aging_recovery/LEADERBOARD.md)

## Version 0.12.9 · Human measurements and the aging recovery leaderboard

**How well does the simulator match people?** The coupled model follows six of seven [human age profiles](spec/aging_organs.md) more closely than the earlier body model. Female kidney filtration is the exception. Both models predict too much hemoglobin loss. For [senescence markers](spec/aging_markers.md), a simple line based on age alone matches the simulator's ordering of tissues. The [full comparison](evals/aging_validation.json) includes the errors and controls.

**Can AI models predict the simulation?** The [new leaderboard](evals/aging_recovery/LEADERBOARD.md) compares agents on the same 24 hidden cases covering ten organ systems. They saw the first year after an injury and estimated recovery and persistent senescence at year five. [The cases, grading rules and raw answers](spec/aging_recovery.md) are open for replay. This internal pilot used synthetic data. Instructions restricted access to the answer key, which was readable on the shared host.

From the repository root, generate both offline reports with an installed copy of BioTwinBench.

```sh
biotwinbench aging-validation --html exports/aging_validation.html > aging_validation.json
biotwinbench aging-leaderboard --archive evals/aging_recovery --check --html exports/aging_leaderboard.html
```

## Version 0.12.8 · Whole-body aging and cellular senescence

**Can a tissue clear damaged cells and still lose function?** The [aging simulator](spec/aging.md) lets you change clearance, renewal, cellular repair and inflammatory signaling independently. Each of ten organ systems has its own changing mix of functional, stressed, transiently senescent and persistently senescent sites, plus vacancies. These states affect organ function. Oxygen supply, immunity and metabolism feed back into the tissues.

From an installed checkout, open the HTML file produced by the first command. Select a tissue, move the age slider and compare any two of the 12 scenarios. Everything runs locally.

```sh
biotwinbench aging --html exports/whole_body_aging.html
biotwinbench aging --injury-organ renal --injury-age 80 --full > kidney.json
biotwinbench audit --aging
```

Try **Faster clearance** against **Faster clearance limited renewal** at age 80. The two synthetic runs have almost the same persistent senescent fraction but different numbers of functional and vacant sites. Switch the reference to **Impaired regeneration** to isolate the effect of faster clearance under limited renewal.

These are model experiments. The parameters are assumptions. The [audit](evals/aging.json) includes negative controls, recovery after injury, human marker observations and examples where the organ trajectories disagree with human measurements. Read the [evidence limits](spec/aging_evidence.md) before interpreting any result. The model cannot identify treatments or predict an individual's aging.


## Version 0.12.7 · Population trends and hidden state discovery

The [population forecast](spec/population.md) estimates trends in five-year age bands. It falls back to historical medians when one change dominates the available data. In a retrospective 2020–2024 comparison, mean absolute error fell from 1.399 to **1.166 percentage points**. The linked simulation with the same trends scored 1.219. We chose the method with those outcomes in view. The [2027 predictions](evals/population_2027.json) are frozen for future evaluation.

[Inquiry 5](spec/inquiry.md#discover-a-hidden-device-in-inquiry-5) asks contestants to learn an entire device from a one-bit display with missing readings. They must predict six longer experiments and show that those experiments would expose every possible single wrong transition. Four contestants passed [10 of 16 submitted episodes](evals/PROCEDURAL.md#hidden-device-pilot). Select this track explicitly. Inquiry 4 remains the default.

```sh
biotwinbench population --year 2027
biotwinbench audit --population
biotwinbench inquiry --track inquiry-5 --seed demo --reference
```

## Version 0.12.6 · Population survival and noisy experiments

[Population forecasts](spec/population.md) use five life tables published before the target year. In a [2020–2024 backtest](evals/population.json), mean absolute survival error over ages 21–100 was **1.45 percentage points** with the linked simulator and **2.32** when repeating the latest table. Spreading risk evenly within five-year intervals gave **1.40**. These comparisons measure population curves. Individual prognosis and the biological mechanisms remain unvalidated.

[Inquiry 4](spec/inquiry.md) gives a contestant eight experiments to identify a noisy system with two switching thresholds, delays, filters and unknown interactions. Contestants design and forecast four new experiments before the operator reveals any grades. Fable, Grok and Wonder passed [10 of 12 trials](evals/PROCEDURAL.md#noisy-inquiry-pilots). These trials exceed the exploratory 25% difficulty target.

```sh
biotwinbench population --year 2024
biotwinbench audit --population
biotwinbench inquiry --seed demo --reference
biotwinbench audit --inquiry
```

The new default is `inquiry-4`. For the previous default, select `--track inquiry-2`. The paired life-course scenarios, Discovery suites and historical leaderboard remain available. The optional `population --year 2024 --use-period-rates` command reconstructs a curve using same-year death rates. Keep those results separate from forecasts.

## Version 0.12.5 · Frontier Transfer

**Start here for the harder test.** [Frontier Transfer](spec/frontier.md) asks agents to infer hidden mechanisms from noisy examples and beat four baselines under two different changes. Each 20-system round requires 1,920 predictions. The [first evaluation](evals/frontier_v1/README.md) tested two fixed programs on 100 fresh systems. The Sol program passed 25 and the Opus program passed 13. The original Discovery composite remains available on its own scale.

```sh
biotwinbench discovery frontier new exports/transfer-round --models candidate
```

For a test on observations that do not exist yet, see the [cohort partner kit](spec/prospective_pilot/README.md). No unpublished data are bundled.

## Version 0.12.4 · Discovery

[Discovery](spec/discovery.md) adds **10 procedural suites and 300 paired slots** alongside the 224 fixed tasks. Each run has 600 responses. The original [200-task leaderboard](evals/LEADERBOARD.md) keeps its historical denominator. The separate [pilot report](evals/discovery_v1/README.md) includes every draw, protocol deviation and replay command.

In the complete stress pilot, GPT-6.2 Sol passed 539/600 responses and missed all 60 later-cohort forecasts. It failed the suite floor. A [sampling check](evals/discovery_v1/README.md#how-much-failure-can-sampling-alone-produce) showed that the floor is sensitive to sample noise.

A model can solve a simulator by reconstructing the rules in its prompt. The [hidden systems](spec/hidden.md) and [measurement transfer](spec/transfer.md) experiments test predictions when those rules are withheld. [Prospective forecasts](spec/prospective.md) require independently witnessed predictions and future outcomes. No score measures proximity to curing aging.

```sh
biotwinbench discovery list
biotwinbench discovery new exports/discovery-demo --practice-seed 314 --suites theory --slots 1
biotwinbench discovery check --stress
```

The optional [Colab notebook](colab/discovery_compute.ipynb) runs paired population simulations and supports checkpoint recovery. See the [compute guide](colab/discovery_compute.md), [JAX and Diffrax](colab/jax_rollout.md) and [learning baselines](colab/learning_baselines.md) for dependencies and interpretation.

## Version 0.12.3

**19 suites and 224 fixed tasks** cover 62 Control, 55 Frontier, 21 Extreme and 86 Apex tasks. [OntogenyBench](benchmarks/ontogenybench/README.md) adds 24 independently solvable tasks across inheritance, early development, growth and delivery. Its own fixtures keep their 0.5.0 version. Historical leaderboard scores still cover the original 200 tasks.

### Simulate a life course

A [paired simulation](spec/life_course.md) swaps inherited markers under matched starting conditions and follows the consequences from early development through age 115. It passes six childhood reserves into the existing ten-organ model at age 20. Use `--full` to inspect the daily prenatal records and annual trajectories.

```sh
biotwinbench life-course --seed 42
biotwinbench life-course --cohort 8
biotwinbench audit --life-course
```

The [population comparisons](evals/life_course_comparison.json) cover normalized prenatal growth, childhood reference heights and adult survival. Reusing the 2019 life table matched the 2023 population curve more closely than either adjusted simulation across all 32 paired draws. These synthetic trajectories cannot predict an individual's health.

### Test experiment design

[Inquiry 2](spec/inquiry.md) asks a contestant to discover a hidden rule using nine experiments, then design three new tests and predict their outcomes before seeing them. The operator checks those predictions, alternative hypotheses and longer hidden sequences. Use `--reference` to run the included solver.

```sh
biotwinbench inquiry --track inquiry-2 --seed demo --reference
biotwinbench audit --inquiry
```

In [pilot testing](evals/PROCEDURAL.md#inquiry-pilots), four contestants passed all 12 trials of the first version. Two other contestants passed 3 of 6 trials of the revised version. The pilots used different models and seeds.

[Procedural challenges](spec/challenge.md) also include inverse problems, [multiplex forecasts](spec/multiplex.md), [pulse timing](spec/pulses.md), [observed data](spec/observed.md) and a separate [biophysics panel](spec/biophysics.md). [Pilot scores](evals/PROCEDURAL.md) stay separate from the fixed leaderboard. Always use new seeds for blind evaluation.

## Version 0.12.2 results

That release included **18 suites, 200 tasks and 86 Apex tasks**. The six new suites cover DNA repair, proteostasis, lysosome and ER function, stem-cell niches, extracellular matrix and multi-organ trajectories. Two new vision tasks use Human Protein Atlas microscopy.

On the 30 new tasks with shared submissions, GPT-6.2 Sol and Gemini 4 Carbon each passed 28 and Grok 4.6 passed 25. In a separate blind run, Grok 4.6 passed 2/6 trajectory tasks and 2/2 new microscopy tasks, bringing its full result to 156/200. Five protein models were evaluated separately on 11 human variant panels.

- [Technical report and limitations](TECHNICAL_REPORT.md)
- [Graded submissions and coverage](evals/LEADERBOARD.md)
- [Live interactive lab results](evals/LIVE_LAB_LEADERBOARD.md)
- [Prior release results](evals/v0.12.1_archive/LEADERBOARD.md)

Run `biotwinbench lab live-baselines` to replay the two local policies. For a new blind run, use [the live runner](biotwinbench/live_lab_eval.py) in a separate process and give the agent only the generated client workspace. Use new seeds for future holdouts.

## Real-Data Track: Open Aging Bench

Most BioTwinBench answers are checked against stored solutions, many of them computed by the simulators below. A model that matches a simulator has matched our model of the biology, not the biology itself. [Open Aging Bench](https://github.com/Flygon-LC/open-aging-bench) is the check on that: its tasks ask a method to predict real measurements it never saw, scored by a sandboxed checker on held-out data.

| Layer | Registry entry | Open Aging Bench tasks |
|---|---|---|
| L1 Regulatory genome and epigenome | `oab_epigenome` | `reprogramming-response`, `methylation-age` |
| L2 Organelles and bioenergetics | `oab_organelles` | `mito-stress-response`, `mtdna-heteroplasmy`, `lysosomal-storage-response` |
| L3 Cellular fate, senescence, and ECM | `oab_cell_fate` | `senescence-transfer`, `senescence-cross-study`, `senescence-onset`, `culture-aging-trajectory`, `senescent-cells-screen`, `cell-loss-fibers` |

Open Aging Bench keeps its own repository because it takes contributions differently: a method is one Python file in a pull request, run in a read-only sandbox, rather than a model answering a fixed task set. Its population death-rate tasks are side measurements of aging as a whole and are not registered as BioTwinBench layers. Both leaderboards are on [Flygon Labs](https://labs.flygonlc.com/aging/bench).

---

## Full-Lifecycle Open Simulation Engines (`biotwinbench/simulators/`)

Pure Python 3 stdlib simulators enabling open, reproducible in-silico perturbation and sequential discovery experiments:

- **`telomere_engine.py`** — Complete human telomere lifecycle from conception to crisis: germline paternal elongation / meiotic `TERB1-SUN1` bouquet / 2C `ZSCAN4` reset, `TERT` promoter & `-α`/`-β` splicing / `PARN`-`PAPD5`-`TERC` biogenesis, `TERRA`/R-loop/`SIRT6`/`DNMT3B` subtelomeric chromatin, `TPE-OLD` looping, single-molecule `NAP`/`RAP` + `POT1-TPP1` + `8-oxo-dGTP`/`MTH1`, leading (`Apollo`/`EXO1`) vs lagging (`53BP1`/`CST-Pol α`) end-processing & `c-NHEJ`/`alt-NHEJ` fusions, `TZAP`/`ZBTB48` trimming & `cGAS-STING` cliff, `LMNA`/progerin percolation, 92-chromosome-end heavy-tailed M1/M2/ALT dynamics, Synchronized Tissue Collapse (STC), and `TERT(Y707)` Nucleo-Mitochondrial Shuttle Bifurcation.
- **`polymerase_engine.py`** — Full human polymerase ecosystem + 4 biophysical error engines: **Watson–Crick G·T / A·C imino-enol tautomerism (`pol_x15`)**, **rNTP steric-gate incorporation & `RNase H2`/`TOP1` 2–5 bp deletion scars (`pol_x16`)**, **Streisinger homopolymer strand-slippage & `MSH2/MSH6/MSH3` MSI (`pol_x17`)**, **Pol α–primase Okazaki nucleosome-dyad retention & epigenetic drift (`pol_x18`)**, 7-state Markov proofreading (`POLE D275A` vs `P286R`), Anti-Mutator Proofreading Idling Cliff, `RNR` `dNTP` asymmetry × saturable `MMR`, `[4Fe-4S]` oxidation & `Pol θ` MMEJ synthetic lethality, `Pol β`–`PARP1`–`NAD+` crash, `Pol γ`/`POLRMT` `4977-bp` mtDNA Deletion × `TK2/DGUOK` salvage sign-flip, and aging `RNAP II` velocity × Neuron/HSC `R-loop` trade-off.
- **`coupled_aging_engine.py`** — Cross-axis Telomere × Polymerase whole-organism Pareto optimizer under cancer hazard, HSC survival, STC shock survival, and regimen burden constraints.
- **`human_body_engine.py`** — 22-state closed-loop 10-organ human physiology RK4 simulator (`Age 20 -> 115+`) coupling L0–L3 aging drivers across all 10 major organ systems with 6 competing causes of death summing strictly to `1.0` and 8 built-in clinical/geroprotection protocols.
- **`closed_loop_lab.py`** *(New in `0.12.1`)* — Interactive 5-round / `$10,000`-budget closed-loop wet-lab simulator (`biotwinbench lab`) with HMAC-signed, vault-encrypted session state, atomic dose/budget validation, noisy batch-shifted assays, and 6 sequential discovery episodes (`ep01..ep06`).

```bash
# Explore all 5 open simulation engines directly via CLI:
biotwinbench simulate --engine telomere --list-protocols
biotwinbench simulate --engine polymerase --protocol tautomer_wc
biotwinbench simulate --engine coupled --protocol pareto_optimum
biotwinbench simulate --engine human_body --protocol balanced_multiorgan_geroprotection
biotwinbench lab list
biotwinbench lab benchmark --agent reference --seed 42
```

---

## Research design and suite inventory

Full blueprint: [`spec/architecture.md`](spec/architecture.md) and [`spec/registry.json`](spec/registry.json).

| Layer | Scale | Fixed Suites (224 Tasks) | Real Primary Datasets & Atomic Structures Bundled | Wrapped External Suites |
|---|---|---|---|---|
| **L0: Molecular Machinery** | Atoms → Complexes | DDRBench (6), ProteostasisBench (6), **`TeloBench` (35: 8 Apex, 10 Extreme)**, **`PolFidelityBench` (35: 8 Apex, 10 Extreme)** | Real **MaveDB DMS** (`MSH2`, `TP53`, `PTEN`, `MTHFR`), **GTEx v8 54-tissue atlas**, `ClinVar`+`UniProt`, `COSMIC v3.4`, `AnAge` (122 mammals), **RCSB PDB `7BG9`, `7TRD`, `5H65`, `1W0T`, `1XJV`, `6TNY`, `9B8T`, `4ZTZ`, `2O8B`** | ProteinGym |
| **L1: Regulatory & Epigenome** | Chromatin → Transcripts | **`EpiDriftBench` (8)** | Real `GEO GSE20236` (93 blood 27K methylomes), real `ClinVar` `NSD1/DNMT3A/TET2` | AlphaGenome 2 |
| **L2: Organelles & Bioenergetics** | Subcellular | LysosomeERBench (6), **`MitoBench` (10)** | Real `NCBI RefSeq NC_012920.1` rCRS human mtDNA, noisy 24-well Seahorse OCR | *(Open frontier)* |
| **L3: Cells, Senescence & ECM** | Cells → Microenvironment | StemNicheBench (6), ECMBench (6), **`SenescenceBench` (11)** | Real `GEO GSE130727` cross-lineage RNA-seq, `HAGR CellAge v3` (40 unique genes) | Virtual Cell Challenge, `benchmarks.bio` |
| **L4: All 10 Major Organ Systems** | Tissues → Organs | **`CardioVascBench` (8)** + **`OrganTwinBench` (`wholebody_organs`, 12 Apex — all 10/10 organs live!)** | Real donor-disjoint **GTEx v8** `liver`, `kidney_cortex`, `brain_cortex`, `ovary`; real **MaveDB DMS** (`GCK`, `CYP2C9`, `RHO`); `ClinVar` cardiac VEP; 22-state 10-organ RK4 cascades | NeuralBench, OncologyBench, ImmuneBench |
| **L5: Cross-Organ Coupling** | Organism × Time | OntogenyBench (24), TrajectoryBench (6), **`ClinicalTwinBench` (`clinical_longitudinal`, 8 Apex)**, **`LabDiscoveryBench` (`lab_discovery`, 6 Apex)**, **`CouplingBench` (9: 1 Extreme)**, **`BioTwinBench-Hard` (14)** | Real **CDC NHANES 2011–2016 → 2019 linked mortality** (DP-hardened test split), messy GTEx swap QC, 4-scale 3D PDB→organ cascades, `$10k` closed-loop wet-lab transcripts | LongevityBench |
| **L6: Physics, Vision & Epistemic Guardrails** | Cross-Cutting | **`VisionBioBench` (`vision_bio`, 8 Apex PNGs)** + **`ConservationAudit` + `EpistemicScopeAudit`** (active across all 224 tasks) | 2 HPA images and 6 synthetic PNG microscopy/gel/waveform assays (zero leaked metadata), operand-computed linear/ratio identities, clause-scoped negation & global anti-overclaim gates | Flygon Labs `benchmarks/aging` |

---

## Universal Multiformat Ecosystem & Cryptographic Sealed Holdouts

BioTwinBench `0.12.11` is language-, platform-, and modality-agnostic:

- **Hugging Face Datasets & `lm-evaluation-harness`:** `biotwinbench export-hf --out exports/hf` emits blind and reference JSONL files with attachments, a Hugging Face Dataset Card (`README.md`), and `lm_eval_biotwinbench.yaml`.
- **Native Bioinformatics Formats:** `biotwinbench export-bio --out exports/bio` exports **11 VCF v4.2** variant panels (`524` real human variants), **14 atomic PDB** files, **48-read FASTQ** telomeric nanopore reads, and **4 executable SBML Level 3 v2** ODE models with valid W3C MathML `<rateRule>` equations (verified zero `libSBML` errors).
- **Kaggle Benchmarks & UK AISI Inspect:** `biotwinbench export-kaggle <suite> --private-split` and `biotwinbench export-inspect <suite>` (with automatic multimodal PNG attachment guards).
- **Cryptographic Sealed Holdouts (Prospective Wet-Lab Protocol):** `biotwinbench seal` / `verify-sealed` / `grade-sealed` implements stdlib `HMAC-SHA256-CTR` Encrypt-then-MAC + salted Merkle commitment proofs (`spec/WET_LAB_SEALED_PROTOCOL.md`).
- **Cross-Language SDKs & Container:** JSON Schema Draft 2020-12 ([`spec/submission.schema.json`](spec/submission.schema.json)), R/Bioconductor client ([`sdks/r/biotwinbench.R`](sdks/r/biotwinbench.R)), Node.js validator ([`sdks/js/validate_submission.mjs`](sdks/js/validate_submission.mjs)), and reproducible [`Dockerfile`](Dockerfile).

---

## Quickstart

```bash
git clone https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
pip install -e ".[dev]"

# Validate 7-layer registry (38 sub-benchmarks) + all 19 suites (224 tasks)
biotwinbench validate

# Verify 224/224 gold (1.000), 0/224 adversarial, and 0/224 naive lower-bound baselines
biotwinbench check-all

# Run automated shortcut, leakage, permutation, and key-completeness audit (high=0, medium=0)
biotwinbench audit

# Run full unit test suite (grader, sealed holdouts, multiformat exports, all 19 suites and simulation engines)
python3 -m unittest discover -s tests -v

# Validate any submission JSON from Node.js (zero Python required)
node sdks/js/validate_submission.mjs benchmarks/lab_discovery/examples/gold.json

# Export Hugging Face Datasets, native VCF/PDB/FASTQ/SBML, Kaggle, or Inspect
biotwinbench export-hf --out exports/hf
biotwinbench export-bio --out exports/bio
biotwinbench export-kaggle clinical_longitudinal -o exports/clinical_kaggle.py --private-split
biotwinbench export-inspect vision_bio -o exports/vision_bio_inspect.py

# Export gold-stripped blind evaluation packets & rebuild leaderboard
biotwinbench export-blind --out exports/blind-0.12.11
biotwinbench leaderboard --runs-dir evals/runs
```

### GPU Bio-Foundation Baselines & Grant Proposals
- Local CUDA / Colab `ESM-2 650M` (`facebook/esm2_t33_650M_UR50D`) baseline across all 11 real human ClinVar & MaveDB DMS panels: [`colab/run_esm2_baselines.py`](colab/run_esm2_baselines.py), [`evals/runs/esm2-650m/`](evals/runs/esm2-650m/), [`colab/biotwinbench_colab_quickstart.ipynb`](colab/biotwinbench_colab_quickstart.ipynb)
- Grant proposals: [`grants/kaggle-benchmark-fund-pitch.md`](grants/kaggle-benchmark-fund-pitch.md) ($5M Kaggle/GDM), [`grants/snorkel-obg-pitch.md`](grants/snorkel-obg-pitch.md) ($30M Snorkel OBG), [`grants/impetus-grants-pitch.md`](grants/impetus-grants-pitch.md) ($15M Impetus Grants)

## License
Code is Apache-2.0. Dataset terms vary. The [OntogenyBench source manifest](benchmarks/ontogenybench/data/PROVENANCE.json), [stature data documentation](spec/growth.md) and [assay attribution notice](biotwinbench/challenge/data/ATTRIBUTION.txt) describe data origins and usage. The [adapted Human Protein Atlas images](benchmarks/vision_bio/data/PROVENANCE_HPA.json) are CC BY-SA 3.0. See [`LICENSE`](LICENSE). Research benchmark only; not medical advice.
