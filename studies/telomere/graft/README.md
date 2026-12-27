# TeloBench · Does blood telomere length follow the donor?

[Offline comparison](demo.html) · [Study plan](PLAN.md) · [Simulator](../../../biotwinbench/simulators/telomere_graft.py) · [Bounds and assumptions](BOUNDS.md)

**A measured donor telomere length carried information about a later recipient reading beyond age. A fixed subtraction did well on one assay. A fitted line using the donor reading did better.** In a separate long-term sample, even the fixed rule's advantage over demographic prediction disappeared.

This is an unranked, retrospective test of a blood measurement. Donor-derived blood offers a way to separate the source of a cell population from the age of the person sampled. Telomere measurements vary by cell and assay. This study cannot distinguish replicative loss from selection, cell composition, shared assay conditions or other influences. It does not establish a division count, a treatment effect, cancer risk, rejuvenation or the pace of aging in other organs. No guidance for patients or donor decisions.

## Time-ordered test

Use the mean 0.60 kilobase difference in 46 allogeneic recipients reported in [Bone Marrow Transplantation (2000)](https://www.nature.com/articles/1702144). Treat the displacement as a fixed state update. The prediction is the measured donor length minus 0.60 kb. This is an explicit test of transporting an average across populations and measurement methods.

In [Lai et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9574912/), a donor measurement came before transplantation and a recipient measurement about three months later. We reconstructed empirical root mean squared errors from published summaries of 75 pairs. All values below are kb. Lower is better.

| Predictor | Southern blot | TeSLA |
|---|---:|---:|
| Copy the donor | 0.620 | 0.579 |
| Fit recipient age | 0.686 | 0.394 |
| Fit donor age | 0.602 | 0.361 |
| Subtract 0.60 | **0.347** | **0.362** |
| Fit the average difference | 0.338 | 0.338 |
| Fit a line on donor length | 0.303 | 0.258 |

The fitted rows have access to the answers. They are in-sample benchmarks. The published correlations already showed a strong donor association. The studies and their findings were known when we designed the test. There was no competition, prospective blinding or new patient enrollment.

Two post-score checks ask whether flexibility alone can rescue age. Under the [figure assumptions](BOUNDS.md), even the best linear fit on both ages has Southern blot RMSE at least 0.461. A nonincreasing curve of donor age alone has RMSE at least 0.359, allowing 12 pixels of location error and zero loss on unread marks. The fixed rule's upper value from report rounding is 0.354 when rounded outward. Removing one possible false detection at that tolerance weakens the donor curve bound to 0.324. The two-age bound survives one deletion. These are conditional inequalities within one published sample. They are neither confidence intervals nor evidence against every statistical control. TeSLA shows why assay transfer matters.

[Gadalla et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11930427/) studied the same trial. Among 370 pairs with both measurements, the fixed rule scores 0.390 against copying at 0.570 and a fitted constant difference at 0.358. A post-score recalibration using the earlier report's 0.52 kb gives 0.366. Even if the reports overlap by all 75 cases, the recalibrated subtraction beats copying on the remainder under the [reported-moment assumptions](BOUNDS.md). The worst-case advantage is tiny. The 0.60 rule lacks that guarantee. We count these reports as one trial. See [early results](early.json), [monotone checks](bounds.json) and [two-age checks](ages.json).

**Exploratory update.** Allowing the predicted gap to vary with the starting measurement gave 0.327 kb in the 370 pairs. The best constant subtraction gave 0.358 and an in-sample straight line gave 0.319. The [overlap calculation](CONTRACTION.md) shows how little of that margin is guaranteed if the two reports share identical readings. This is an empirical regression. The decline in the fitted gap at shorter starting lengths may reflect measurement noise.

## Does the rule transfer decades later?

[Khan et al., early view, 2026](https://haematologica.org/article/view/14602) report 30 related pairs at 7–46 years, median 35.5 from Table 1. Both Flow-FISH measurements were taken at follow-up. This is a paired reconstruction among long-term survivors. It cannot measure forecasting performance from the original donation. The transplants in this study took place between 1971 and 2010.

**Source discrepancy.** Supplemental Table 2 gives a mean signed difference of 0.517 kb with SD 0.640 in total lymphocytes. The text reports 0.64 with SD 0.54. Computing the mean absolute difference from the table gives 0.703. We do not know the reason. Table 1 and the supplement disagree on two donor ages. One recipient has different readings when printed a second time against donor-age norms. The total for one donor in Figure 1 appears about 1 kb different from the printed table. We kept original printed readings and reran without all four flagged pairs. The figure flag is a manual reading, pinned to the published PDF version. Check the source with its authors before relying on exact values.

| Predictor | Total lymphocyte RMSE | Four-subtype RMSE |
|---|---:|---:|
| Similar-aged substitute donor, fixed subtraction | 0.918 | 1.095 |
| Actual donor, fixed subtraction | 0.634 | 0.778 |
| Linear demographic ridge | 0.596 | 0.757 |
| Demographic ridge plus matched donor reading | 0.562 | 0.681 |
| Demographic ridge plus all five readings | 0.558 | 0.688 |
| Matched donor regression alone | 0.563 | 0.690 |

The fixed rule improves total squared error by 52.2% [19.4, 75.4] versus substituting one of the five closest donors by age. Against linear demographic ridge it loses 13.3%. Giving the regression the matched donor adds 11.0% [−7.3, 22.6] over demographics, falling to −1.1% in quadratic ridge. Omitting flagged pairs leaves the main conclusions unchanged.

We refit each endpoint and hold out each pair once. The demographic model includes elapsed time, both ages at sampling and transplant, both sexes and both age-specific healthy medians for the target. Standardization, interaction terms and ridge tuning stay inside training folds. Unpenalized matched regression is a separate control. We also hold out each side of the follow-up median in turn. Table S2 healthy medians are age references, never measurements of the held-out recipient. Whole-pair bootstrap ranges (10,000 resamples) condition on fitted predictions. They omit training, source transcription and study-selection uncertainty.

The four subtypes are naïve T, memory T, B and NK cells, weighted equally within each pair. Adding subtype length to total donor length gave +8.5% [−5.4, 16.5] for linear ridge and −10.4% [−35.1, 5.9] for quadratic. None of the three planned gates passed. Relatedness, shared exposures, unrecorded family clusters and survivor selection limit interpretation. See [full results](results.json) for every comparator and failure, including the shorter and longer splits.

## Replay

Use Python 3.11+ with NumPy, pypdf 7.4.2 and Pillow 13.0.0. Run from the checkout root. Keep the three public source files in a private local folder. The archive distributes aggregate outputs and code only. Remove the download flag after the first run. An updated paper may differ from the original pinned files and require a new review.

```sh
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-replay"
python3 -m studies.telomere.graft.early --check
for module in evaluate ages bounds contraction
do
    python3 -m "studies.telomere.graft.$module" "$data" --download --check
done
python3 -m studies.telomere.graft.demo --check
python3 -m unittest tests.test_telo_graft
```

Khan et al. provide their [public tables](https://haematologica.org/article/download/14602/81285) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Respect the source terms. Lai et al. provide the [paper](https://doi.org/10.3389/fimmu.2022.966301) and supplementary materials under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted plot constraints and calculated new error comparisons. Constants transcribed from published text still require checking against the articles. No source author has reviewed these analyses.
