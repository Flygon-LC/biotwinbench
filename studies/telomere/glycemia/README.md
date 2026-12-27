# Eight weeks after a blood donation

[Open the offline demo](demo.html) · [Fixed model](../../../biotwinbench/simulators/telomere_glycemia.py) · [Reproduce the study](#replay)

**An iron measurement helped predict HbA1c in one small group. A simple lookup by iron status and week had lower average error than the simulator.** The advantage of the iron measurement weakened with more early readings and failed to carry across groups. In two US survey periods, recent donors had lower HbA1c than expected. Correcting for donation reduced individual error by less than 3% in each period.

This is a retrospective test of whether information about one biological process helps predict a different measurement. Red cell age and telomere length measure different things. The Dutch study had no telomere measurements. The direct tests with telomeres were negative. Nothing here estimates telomerase activity, DNA copying errors, cancer risk or life extension. All results are unranked.

## What did we predict?

[Dijkstra et al.](https://doi.org/10.1371/journal.pone.0170802) already reported a link between ferritin and maximum HbA1c reduction in donors without diabetes. We knew that result. We asked if recovery times measured elsewhere could predict the entire weekly trajectory in the [Dutch data](https://doi.org/10.1371/journal.pone.0170802.s001). We retained all 44 donors, including four whose readings increased. The US and Dutch data come from separate studies. These are public, previously analyzed outcomes. The five local plans record the order of the analyses and checksums. They have no independent timestamp.

The [US trial](https://pubmed.ncbi.nlm.nih.gov/25668261/) reported mean times to 80% hemoglobin recovery of 158 days for donors with baseline ferritin at most 26 μg/L and 78 days above that threshold in groups without iron supplementation. We transferred those point estimates directly. The uncertainty below excludes uncertainty in those estimates.

* Assume 10% of circulating mass is removed. The residual pool stays at 90% under balanced renewal. Newly arriving cells carry less accumulated glycation. We assume stable glucose exposure and a [106-day red cell lifetime](https://pmc.ncbi.nlm.nih.gov/articles/PMC8437432/), giving a mean age of 53 days under uniform renewal.
* For day t below 106 and recovery time R, set k = log(5)/R. New mass Q = 0.1(1 − exp(−kt)). Its integrated age J = 0.1t − Q/k. The predicted ratio to starting HbA1c is (0.9 + J/53)/(0.9 + Q). We also compared 0.9 + Q with relative hemoglobin concentration, a rough proxy affected by plasma volume.
* Average available duplicates separately for each of three assays. Compute log ratios to the same assay at baseline in mmol/mol (IFCC) and average the available log ratios. Each donor contributes their mean squared error over recorded weeks 1–8. Average across donors. The plotted changes use 100 times the geometric mean ratio minus 100. These are relative percentages, distinct from percentage points on the NGSP scale.
* All score differences below use 100 × (1 − model MSE / comparator MSE). Positive means lower error. Paired 95% ranges resample whole donors 10,000 times with fitted forecasts and any week centering fixed. In small groups these conditional ranges omit training uncertainty. We also reran fits after individual deletions.

## Forecast before any follow-up reading

| Reduction in HbA1c error | Without diabetes, 23 | Type 2 diabetes, 21 |
|---|---:|---:|
| Against repeating baseline | +63.4% [50.8, 72.0] | +4.7% [−33.6, 50.5] |
| Against the other group's average for each week | +33.2% [23.1, 40.3] | −0.3% [−3.9, 2.2] |
| Against swapping the faster and slower assignments | +41.2% [36.2, 48.4] | −7.7% [−20.0, 13.8] |

The [planned two-group test](PERTURB.md) failed. See [all comparisons](perturb.json), including separate assays, fixed and fitted amplitudes, refitted regressions, centered errors and hemoglobin. Assays reuse the same blood samples. A drop in this marker alone cannot establish that blood glucose fell.

**Was the right person assigned the right curve?** In the [post hoc audit](DONOR_AUDIT.md), only 6 of 1,352,078 ways to assign the same numbers of slower and faster curves to the 23 donors tied or beat ferritin. In the group with diabetes, 3,981 of 5,985 assignments did as well or better. These counts describe separation in this sample. Ferritin was observed, the subgroup was known, and we tried multiple comparisons. The counts cannot establish a causal mechanism or independent significance.

**Did we need a simulator?** Among the 23, holding one donor out at a time, the fixed curve reduced error by 25.9% [13.6, 40.2] against a common weekly average. Against weekly averages computed separately on the two sides of the ferritin threshold it scored −33.0% [−79.2, 13.0]. Every single-donor deletion with refitting favored the simpler stratified estimate. Reversing time increased error, as did giving everyone a single rate. The [full audit](audit.json) includes independent workbook parsing and numerical integration, timing and rate controls, repetitions, sensitivity grids and failures.

## How much does ferritin add once we see recovery?

Hide the remaining weeks together. Refit each regression separately for each held-out donor. Select the penalty in an inner round of donor holdouts. Compare with adding the US ferritin category to the same available history. The columns below give the error reduction against the corresponding refitted regression without ferritin.

| Available readings | Without diabetes | Type 2 diabetes |
|---|---:|---:|
| HbA1c through week 1 | +20.5% [1.1, 36.2] | −2.2% [−14.6, 2.5] |
| Also hemoglobin through week 1 | +30.2% [13.4, 39.8] | +4.8% [−0.2, 15.8] |
| HbA1c through week 2 | −7.4% [−27.5, 9.4] | −51.0% [−144.7, 5.6] |
| Also hemoglobin through week 2 | +14.5% [2.2, 29.2] | −30.2% [−57.1, 2.5] |

One donor with diabetes lacked a week 2 reading. The first-week gain in the 23 persisted under each deletion and refit, but the simpler ferritin group average scored better than both week 1 regressions. We count that average among the simpler controls in the [history test](HISTORY.md). No comparison passed the full standard. [All results](history.json) include continuous ferritin, deliberately wrong labels, a separate exact enumeration for the refitted group averages, fixed penalty checks and each assay. These analyses followed inspection of the original scores.

## A separate US check

We studied 1,765 adult volunteers without reported diabetes in ten [NHANES cycles](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx), 1999–2018. The [questionnaire](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/HSQ_B.htm) groups donations less than a month ago in the first month. It does not supply precise dates, baseline ferritin or confirmation of whole blood donation here. The day 28 prediction averaged the two curves on the log scale, equivalent to −2.62% relative HbA1c. We used the [NGSP conversion](https://ngsp.org/ifccngsp.asp).

Fit log HbA1c from age, sex, log BMI, log serum glucose and cycle in donors reporting 4–12 months. Test on different people in the first month. The sample is unweighted. These are cross-sectional comparisons subject to differences in who donates and when.

| Years | Recent / reference | Adjusted difference | MSE reduction with correction |
|---|---:|---:|---:|
| 1999–2008 | 167 / 502 | −2.11% | +1.93% [−1.73, 7.08] |
| 2009–2018 | 176 / 527 | −2.22% | +2.57% [−1.16, 7.77] |

Both missed the 5% requirement. A correction estimated from the other period scored slightly better in each. Month 2 corrections worsened error in both periods. The early period differed markedly by sex. [Survey results](survey.json) include stratified sampling unit resamples, 1,000 complete refit draws, cycle omissions, quadratic fits, timing variants and other blood measurements under the [survey plan](SURVEY.md). Among 68 recent donors with telomere measurements the adjusted mean log T/S difference was −0.0036 [−0.0440, 0.0328].

## Direct TeloBench and longitudinal glucose checks

Using [CRELES](https://doi.org/10.1371/journal.pone.0223766.s001) and [Khalangot et al.](https://doi.org/10.1002/edm2.70210), we trained on 664 people outside Nicoya. Adding HbA1c to age, sex and the starting telomere reading changed prediction error for relative telomere length by **−0.1% [−1.1, 0.9] in 151 Nicoya participants and −1.0% [−3.4, 2.1] in 29 Ukrainian participants** on the error reduction scale. In reverse, the T/S ratio added almost nothing to HbA1c forecasts. A quadratic refit gave inconsistent results. Samples overlap the [earlier analysis](../metabolism/README.md).

Separately, we fitted changes in glucose and HbA1c in 576 adults in NHANES III phase 1. The table shows the improvement from adding the other starting reading to a regression using the outcome's own baseline. The holdouts differ in timing, health and intervention.

| Evaluation | People | Predict HbA1c | Predict spot glucose |
|---|---:|---:|---:|
| [NHANES III repeat exam](https://wwwn.cdc.gov/nchs/data/nhanes3/3a/LABSE-acc.pdf), phase 2, median 17 days | 626 | +2.4% | +9.0% |
| [Stanford iPOP](https://med.stanford.edu/ipop/data-download.html), median 91 days | 82 | +2.3% | +17.9% |
| Ukraine, three months | 28 | +14.1% | −24.7% |
| [Liu et al.](https://doi.org/10.1371/journal.pone.0138646), four months | 59 | +0.5% | +5.3% |
| Same study, six months | 57 | −2.3% | +11.8% |

The NHANES repeat sample is selected. Stanford units are inferred from magnitudes. We pooled intervention arms and estimate no treatment effect. Neither direction met the [transport standard](PLAN.md). Modeling glucose exposure with a declining weight over red cell ages also failed to beat the two-reading fit across samples. A midpoint integration test caught an error in the triangular weighting during development. We corrected the first moment of the exponential, reran the [forecasts](results.json) and [intervention comparisons](perturb.json), and verified that the separate donation results were identical. No scoring rules changed.

## Replay

In the standalone archive run the following from its root in a private working directory. The first command pair checks the Dutch study from a single public workbook. The full extension uses 80 pinned files including [72 survey inputs](survey_sources.txt). Leave off the download flag to reuse verified copies. Keep the raw inputs private and follow each source’s terms.

```sh
python -m pip install 'numpy>=1.26' 'openpyxl==3.1.5'
python replay.py --donation-only --download
python -m pip install 'pandas>=2.2' 'xlrd==2.0.2'
python replay.py --glycemia-only --download
```

From the source checkout run the modules directly.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_glycemia
for step in evaluate perturb audit history survey
do
  python -m studies.telomere.glycemia."$step" --check --download "$HOME/.cache/biotwinbench/telo-replay"
done
python -m studies.telomere.glycemia.demo --check
```
