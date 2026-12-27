# What happened in year two?

[Try the count](demo.html) · [Simulator](../../../biotwinbench/simulators/telomere_landmark.py) · [Plan](PLAN.md) · [Trial bounds](results.json) · [Swedish forecasts](linked.json)

**An end reading above baseline can hide a fall in year two.** In a Brazilian trial, at least three of the plotted telomere readings must have fallen from year one to year two if at least nine people had both readings. The linked simulator could beat straight-line extrapolation under the trial's response counts. Its advantage over just repeating the latest measurement depended on the missing links. In separate Swedish records with actual links, adding functional measurements did worse in nine of ten splits.

These are unranked retrospective analyses. The two studies differ in people, assay, exposure and time scale. Neither establishes a mechanism, an individual treatment effect, a change in aging rate or safety of telomerase activation. The original reports and some of the Swedish results had been examined before this work. Local hashed plans describe the sequence of the calculations. They carry no independent registration.

## Proof from the chart

[Clé et al., Figure 2A](https://haematologica.org/article/view/10925) shows 16, 13 and 10 blood flow-FISH readings at enrollment and the two annual follow-ups. Of 17 entrants, one transplant recipient was excluded from the telomere analysis. The authors report 15 people reached one year, one specimen missing besides the exclusion, and ten evaluable at two years. Assuming those ten also reached year one and were eligible then, at most one of the ten lacks a one-year reading. Counts alone without that assumption imply at least 13 + 10 − 16 = 7 shared. Of 16 eligible baseline observations, ten reported increases by year two would imply anywhere from 10/16 to 16/16 increases if the other six outcomes were defined and unconstrained. There is no assumption of random return or meaningful readings after death.

1. Draw a horizontal line at 5.95 kilobases. Of 13 one-year readings, only five are below the line.
2. Among any nine returning people, at least four must have been above that line.
3. At year two there is space for only one above it. At least three fell. With ten shared, at least four fell. This statement uses no reported response counts.

It still works with ±2 pixels of vertical variation per marker. At ±3 pixels the third guaranteed fall could become a tie under the nine-person assumption. The counts and size limits below describe plotted readings. Each endpoint is optimized separately. The mean range is the possible **mean change among those with both readings**, in kb. A different person could occupy each rank.

| Shared follow-ups | Number that fell | Mean year-two change | Largest fall at least |
|---:|---:|---:|---:|
| 7 | 1–7 | −1.613 to +0.432 | 0.0268 |
| 8 | 2–8 | −1.428 to +0.223 | 0.2419 |
| 9 | 3–9 | −1.275 to +0.043 | 0.4435 |
| 10 | 4–10 | −1.044 to −0.213 | 0.5107 |

The nine-person upper mean limit crosses zero once plotting uncertainty enters. Neither this limit nor the overall chart means of about 5.19, 6.09 and 5.49 kb should be substituted for the published mixed-model estimates. The authors report increases at two years relative to **enrollment**. Their [supplement, page 15](https://pmc-oa-opendata.s3.amazonaws.com/PMC10153533.1/2022_281808_CLE_SUPPL.pdf) also defines a response criterion allowing up to 0.096 kb loss per year. We evaluate both readings of the text.

**How much is laboratory variation?** We cannot tell. The median absolute difference in 23 flow-FISH duplicate pairs from [Gutiérrez-Rodrigues et al., Table S2](https://pmc-oa-opendata.s3.amazonaws.com/PMC4237503.1/pone.0113747.s002.pdf) was 0.76 kb. Fifteen differences reached or exceeded 0.4435 kb. The two Brazilian papers share investigators, and the trial reports running samples from a person together. Duplicate differences are a scale comparison only. They do not estimate uncertainty for the trial or show that any observed fall is biological.

## How we checked every possible matching

[Image reader](source.py) extracts the original JPEG from [page 8 of the study PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC10153533.1/PMC10153533.1.pdf). Manual inspection established axis positions and the region. Centers come from local maxima of distance to the light background. One duplicate maximum overlaps the upper box line at pixel 311, near the dot at 316. We suppress the former. The plot scale is 74.4 pixels per kb. Two pixels per reading is a sensitivity assumption. It cannot protect against omitted dots, merged symbols, systematic errors, axis distortion or lab noise.

For a lower bound on the largest drop among m matches, sort the smallest m early readings and the largest m later readings. Match in ascending order. Any crossing can be uncrossed without increasing the largest drop. For the jth largest drop, use m − j + 1 matches. Any better result would give a better maximum after discarding j − 1 pairs. Conversely the chosen matching extends with arbitrary unused pairs. Subtract twice the reading radius for an adverse shift. [The order check](ORDER.md) followed the main analysis. [Independent bipartite matching](verify.py) checked every threshold above and just below it and matched the integer-program counts. [All rank bounds](order.json)

For three visits, one binary variable represents a possible triple with either follow-up allowed to be absent. Every baseline and every observed follow-up appears exactly once. Constrain the number of complete triples. Optionally require 10 of 13 baseline-to-first-year and 10 of 10 baseline-to-second-year readings to increase, or to meet the loss criterion. Optimize signed sums over complete triples only. We check integer feasibility and the objective gap. No candidate records or matches are released. The zero-pixel extrema are sharp for the discretized dots. With ±2 pixels we relax response assignments and use interval products for error differences, so these latter ranges may be conservative. These finite-panel bounds are distinct from sampling intervals.

For baseline X and first annual reading Y, a constant state with equal measurement errors gives (X+Y)/2. With common annual drift d, a fitted intercept gives the year-two forecast (X+Y)/2 + 1.5d. We used d = −0.062 kb, the median annual lymphocyte change among ten treated people in [Khincha et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5998921/). Clinical histories, assays and follow-up intervals differ. One-visit controls add the treated or untreated median (−0.076) to Y. Another adds 0.026, the difference between two baseline-relative means from different sets in [Townsley et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4968696/). None is a randomized comparison.

| Nine shared, ±2 px, reported increases | Model MSE minus comparator MSE, kb² |
|---|---:|
| Continue the first change, 2Y − X | −21.080 to −0.811 |
| Repeat Y | −3.563 to +0.596 |
| Equal average, no drift | −0.061 to +0.125 |
| Y − 0.062 | −3.469 to +0.602 |

A negative difference favors the model. We also checked ten shared. The advantage over continuing the change persisted under either response definition, even allowing marker uncertainty, and became ambiguous without the response information. The advantage over repeat and over no drift remained ambiguous even at the extracted centers. **The prespecified drift test failed.**

## Swedish check with linked records

[Li et al., Supplementary file 2](https://elifesciences.org/articles/51507) contains repeated measurements from the Swedish Adoption/Twin Study of Aging. The [follow-up plan](RETURN.md) uses the first three recorded positive blood T/S measurements in 303 people from 216 families, irrespective of gaps. We supplied actual intervals. The assay ratio and the annual drift in kb are incompatible, so we tested the two-visit averaging assumption on log ratios with zero imported drift. No treatment analogy is assumed. This public workbook also appears in earlier TeloBench work.

* Separating visits two and three would allow 20–286 falling readings. Actual count 149.
* MSE for the third log reading was 0.08533 extending the previous slope over the actual gap, 0.03787 averaging the two earlier log readings and 0.02900 using the most recent. The average beat the slope by 55.6% (40.7 to 67.0%) and lost to repeating by 30.6% (13.6 to 54.3%).
* Of these 303, 193 from 150 families had both earlier observations of physiological age, cognition, functional aging index and frailty index. The comparison uses sex, second age and its square, two intervals, wave numbers and the two prior log ratios. Five folds hold out entire families. Four inner family folds choose a ridge penalty on training-standardized inputs, separately for each model. The added measures raised squared error by 9.33% (4.01 to 15.98%) against the linear history and 14.34% (8.17 to 23.17%) against the quadratic history. Nine of ten splits were worse against linear history. Of 500 within-test shuffles of paired functional histories in sex and age-decade groups, 222 did at least as well as the actual match. On average 79.8% moved.
* The [extra checks](SHRINK.md) followed those results. Allowing a separate penalty or dropping all functional inputs retained them in 22 of 50 linear and 24 of 50 quadratic fits. Error still rose in all ten splits for each comparison, by 1.27% and 2.54% on the main split. Learning just one number, the convex weight on the first reading, improved over repeating by 0.32% (−2.24 to 2.73%). The best retrospective weight was 7.54%. Five rows accounted for 46% of the half-weight excess. The excess survived excluding each family in turn. Results varied by entry wave. [All estimates](shrink.json)

Ranges are paired percentile intervals from 10,000 family resamples with predictions fixed. They omit model selection uncertainty. The splits overlap. Participants had to survive and return, functional scores may share inputs, and wave and laboratory effects can travel together. This work cannot establish the absence of a biological connection.

## Replay

Use a fresh Python 3.14 environment from the project or bundle root. Keep the source cache private. Download fetches three public files, verifies their hashes and reports aggregates. No participant data ship in the archive. The PDF reader warns about two object references in the duplicate study, and the Swedish workbook lacks a default style. Row inventories are checked.

```sh
python -m pip install -r studies/telomere/landmark/requirements.txt
python -m unittest tests.test_telo_landmark
OPENBLAS_NUM_THREADS=1 python -m studies.telomere.landmark.replay ~/.cache/telobench-landmark --download
```

For your own local readings, supply a two-column CSV headed `visit,value` with visit codes 1 and 2, no identifiers. The second argument gives the number in common. Radius is uncertainty per reading in the same units. The [standalone checker](order.py) works offline with the standard library.

```sh
python -I -S studies/telomere/landmark/order.py visits.csv 9 --radius 0.027
```
