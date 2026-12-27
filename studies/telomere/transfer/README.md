# Do growth readings from another laboratory improve telomere forecasts?

**One positive lead in five adipose-derived cultures. No replication of the proposed mechanism.** The same rule trained on seven human fibroblast lines worked better with measured growth in one outside study. Growth readings were dispensable in a second study. In the only new time series with paired mutation counts, adding those counts raised forecast error.

This exploratory comparison extends [the original fibroblast forecasts](../README.md). It does not change any competition score. We inspected the published studies, including figures showing later outcomes, before writing [the local plan](PLAN.md). No outside study entered the main fit. [Additional checks](ROBUSTNESS.md) followed the first results. There was no registration or blind test.

## What the data can establish

| Source | Measurements available together | What limits the test |
|---|---|---|
| [Sturm et al.](https://doi.org/10.1038/s41597-022-01852-y) | Repeated relative telomere signal, growth and other measurements in the same cultures | Training only for the main test. The seven lines in study parts 2–4 with RNA supply 183 qualifying triples. RNA itself is unused here. |
| [Legzdina et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4961112/) | Five adipose-derived cultures with repeated Flow-FISH telomere measurements and population doubling time | Growth refers to the culture. The primary telomere outcome is the large-cell subset in Table 2. A sensitivity check combines large and small cells using their reported proportions. |
| [Kim et al. 2017](https://doi.org/10.1038/s41598-017-15155-5) | Two peripheral blood-derived stromal cultures with T/S, growth and whole-genome variant counts at P1, 3, 5, 7 and 9 | Only two donors. Counts describe detected variants in sampled populations. They can reflect changing clone frequencies, sampling and variant detection. They cannot isolate polymerase errors. |
| [Kim et al. 2018](https://doi.org/10.1038/s41419-017-0032-5) | Figures 1 and 2 include growth, senescence staining, T/S, telomerase activity and ATM signal | Only study averages can be aligned for T/S and growth. ATM is a damage-response marker. The paper does not report repair rates for the same individual trajectories. |
| [Ardana et al. 2026](https://doi.org/10.1038/s41598-026-37517-8) | Six marrow-derived lines with repeated relative telomere length and senescence and damage-response gene expression | No matched serial growth for this test. Expression rows are proxies. The final heatmap row says 53BP1 while the caption says TP53. We use the row position without interpreting its identity. |
| [Mennan et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095143/) | Two Wharton's jelly donors with telomere lengths in kilobases at P3, P6 and P9 | Figure 1A pools growth across cultures. Use only individual lengths from 1C, one forecast each. |

Other close matches did not fill the gap. [Single-cell sequencing of senescent fibroblasts](https://pmc.ncbi.nlm.nih.gov/articles/PMC11484980/) compares two stages of one strain. [Jann et al.](https://doi.org/10.1038/s41467-021-26424-3) report both mutations and damage markers, but the source workbook for Figure 3B–H lacks the identifiers needed to join telomere and senescence measurements to the same serial observations. [Single-cell senescence and damage measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC12973724/) include endpoint imaging and do not supply an open panel of repeated measurements of all four processes. We did not join samples across papers. The search covered public papers and their associated files, not restricted data repositories.

## Main test

The [simulator](../../../biotwinbench/simulators/telomere_transfer.py) predicts a ratio so that each lab can retain its own signal units. From two readings, model the next natural-log change given the previous log change, the elapsed passage count and requested passage gap. The linked fit adds the log change in growth rate, using the reciprocal of doubling time. Changing the time unit by a constant has no effect. The separate ridge fits select regularization using only training lines. Training gaps are 1–4 passages. No future growth is supplied. Each point forecast multiplies the last signal by the exponential of the predicted change.

Use two-passage intervals in the new paired studies, rolling by all eligible origins. Score squared log errors within line first, then average lines equally. The table reports the square root of that average. Lower is better. The pooled study is separate. No pooled cross-study score is justified.

| Forecast | Adipose, 14 forecasts | Blood-derived, 6 forecasts | Marrow mean, 3 forecasts |
|---|---:|---:|---:|
| Repeat | 0.1968 | 0.4327 | 0.3305 |
| Log midpoint of last two | 0.1972 | 0.4825 | 0.4257 |
| Continue last trend | 0.2699 | 0.3828 | 0.1434 |
| Common decline per passage | 0.1474 | 0.3784 | 0.2507 |
| Midpoint with common decline | 0.1355 | 0.4199 | 0.3056 |
| Telomere history regression | 0.1405 | 0.4349 | 0.3237 |
| Add measured growth | 0.1337 | 0.4316 | 0.3194 |
| Same coefficients with growth change fixed at zero | 0.1389 | 0.4290 | 0.3137 |

The linked model beat the separately fitted history regression on all seven external donor lines. The stronger checks limit what that means.

- **Adipose.** Mean squared log error fell 9.42% against history and 7.34% against the identical fit with growth change set to zero. The latter comparison improved four of five lines. Substituting another donor's growth at the same passages gave 0.1414 RMSE. Switching to the share-weighted telomere outcome gave 0.1289 linked versus 0.1345 local. The gain against history reversed when hFB8 was omitted from training. Scoring only the first window per line gave 0.1218 linked versus 0.1289 local and 0.0771 for common decline.
- **Blood-derived.** MSE fell 1.52% against history, yet actual growth did 1.22% worse than zero growth change. Both donors favored the simple common decline over the linked model. Dropping one donor also reversed the gain over repeat. This fails the planned transfer standard.
- **Marrow mean.** Growth change set to zero also beat observed growth. There are no individual accuracy estimates here.
- **Reverse direction.** Adding telomere history to predict growth raised error in both donor-level studies. No bidirectional improvement was shown.

## Supporting checks

**Mutation and damage markers.** Separately refit a ridge model with fixed penalty 1 on all other donors from the same study. Predict next log change from passage and prior log change. Add differences in log(1 + count) for substitutions and indels in Kim 2017. Only the other donor is available for training. RMSE rose from 0.2277 to 0.5586, and was 0.5391 with growth included. For the six Ardana lines, 28 forecasts gave 0.4232 with history, 0.4007 adding three senescence-associated expression rows, 0.4510 adding two damage-response rows, and 0.4315 adding all five. The external history model reached 0.3776 alone. A gain over a weak comparison is insufficient.

**Stability.** An exploratory median across seven fits each omitting one Sturm donor produced 0.1338 versus 0.1390 local in adipose, 0.4315 versus 0.4306 in blood-derived cultures and 0.3193 versus 0.3184 for the marrow mean. Adding only the median growth coefficient to the fixed smoothed decline helped in adipose (0.1312 versus 0.1353) and hurt in the other two. Neither estimator was promoted. The earlier non-RNA Sturm lines yielded 30 forecasts with RMSE 0.2022 linked, 0.2089 local and 0.1994 for smoothed decline. In Mennan, common decline scored 0.0448 and the local fit 0.2473. These last two results are post hoc.

**Reading uncertainty.** [The loader](data.py) contains chart locations and table readings. Kim 2017 Figure 2A,C and Kim 2018 Figures 1d,2c use heights relative to the axis origin. We average the three visible Kim 2018 doubling times before inversion. A thousand independent uniform coordinate perturbations (±2 pixels, seed 251225) tested sensitivity to reading error. On the adipose chart we used the PDF vector symbols and paths, with shifts equivalent to ±4 raster pixels. The initial JPEG reading confused CS-4's P5 circle with CS-1's diamond. Correcting the series from the vector data reduced the apparent gain from 17.1% to 9.42%. Some markers still overlap. The linked model beat local in all draws in both donor-level studies. It beat the fixed-growth check in all draws in adipose and none in blood-derived cultures. These draws do not quantify donor uncertainty, systematic errors or assignment mistakes.

Kim 2017 mutation counts use only the first column of S2 and S4 (4,900 substitution rows and 283 indel rows). Ardana Figure 4A uses the darkest square center in each column. The first visible measurement for 164 and 198 is at P4, so the odd-passage analyses for those two start at P5. Figure 5 uses nearest color on the printed row scale, with 41 columns and no P3 for 198. Colors provide approximate relative expression. The coordinate perturbations above do not cover this separate heatmap analysis. The papers' figures and workbooks stay in the local cache.

## Reproduce

From the repository root in an isolated Python environment (tested on Python 3.14), use a cache outside the checkout.

```sh
python3 -m pip install numpy==2.5.4 python-calamine==0.11.0 pillow==13.0.0
python3 -m studies.telomere.transfer.report ~/.cache/telobench-public --download --check
python3 -m unittest tests.test_telo_transfer
```

The replay verifies the original public source hashes and nine supplementary files, recomputes the [archive](results.json), and checks the reported scores. Omit `--download` for an existing cache. Printed coordinates and table values are transcriptions that require separate review against the originals. This is a research check, not clearance to republish source material.

A decisive test would need a longitudinal donor-level table containing telomere measurements, mutation measurements with independently assessed copying fidelity, functional repair measurements and senescence outcomes at matched timepoints. A fresh test must keep future outcomes outside model development. This study supports no inference about the safety or benefit of manipulating telomerase.
