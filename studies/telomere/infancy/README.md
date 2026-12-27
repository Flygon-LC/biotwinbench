# What a one-year forecast misses

[Open the experiment](demo.html) · [Original comparison](PLAN.md) · [Timing check](PATH.md) · [Repeated readings](SMOOTH.md)

**A near-perfect group average hid a timing error.** Among 16 preterm children with three visits, the model forecast a geometric mean telomere length just 0.75% below the observed value at one year corrected age. At the intermediate visit, it had already forecast much more shortening than observed. The difference matters when testing a proposed mechanism.

| Salivary telomere length, geometric mean relative to birth | Birth | Around the due date | One year corrected |
|---|---:|---:|---:|
| Measured | 100 | 91.0 | 72.1 |
| Two periods | 100 | 80.2 | 71.6 |
| Constant rate of log decline | 100 | 93.6 | 71.6 |

Both predictions start from the same birth records. Both preserve the same fraction of a child's initial difference from the group. Assigning **any** fraction of the shared decline to the first period leaves every child's final forecast unchanged. The slider changes only that fraction. The group index uses the 16 children's birth mean as denominator. Forecasts use the baseline mean from all 23 available preterm birth readings, so even a zero early drift can move the plotted mean slightly.

Mean errors in the two log changes were −0.127 and +0.119. About 97% of their absolute magnitudes canceled in the mean. This says nothing about cancellation in an individual. Intermediate root mean squared error was 4.07 kb versus 3.71 kb for the constant rate. Averaging squared log error equally over the two visits gave 0.0526 versus 0.0450. The original model had 17% higher error. The 95% bootstrap range for its relative improvement was −57% to +22%. The two shapes cannot be ranked reliably. An endpoint alone cannot identify which shape worked, even with unlimited sample size under this construction.

## How much did the personal information add?

The primary evaluation includes all 18 children with birth and one-year measurements. Two lacked the intermediate measurement. Gains below are 100 times one minus the ratio of the model's mean squared log error to the comparator's. Positive favors the model.

| Comparison from birth | One year, 18 children | Around the due date, 20 children |
|---|---:|---:|
| Repeat birth reading | +77.5% [57.6, 92.4] | +4.3% [−85.7, 60.4] |
| Use only the slower rate scaled by duration | +51.3% [15.2, 78.6] | −31.9% [−112.6, 39.6] |
| Give everyone the same forecast with both shifts | −0.5% [−77.8, 63.3] | +1.5% [−69.0, 48.1] |
| Refit a line on birth alone | +8.3% [−13.2, 41.2] | −18.8% [−65.8, 34.8] |
| Refit linear ridge including demographics | +12.9% [−48.4, 67.0] | −8.3% [−99.9, 52.6] |
| Refit quadratic ridge including demographics | +11.3% [−55.8, 65.3] | −16.9% [−129.9, 52.0] |

The constant-rate timing check above holds the total decline fixed. The slower-rate control in this table also changes the total. At one year, root mean squared error fell from 6.33 to 2.45 kb against repeating birth, yet the same forecast for everyone was competitive. The published data include earlier group results and follow-up selection. This is a retrospective external transfer exercise.

Starting at the due date instead, the model lost to a refitted line by 38% across 25 preterm children. In 30 term-born children the one-year forecast lost to a refitted line by 9%. Updating the original one-year forecast with a second reading in the 16 complete histories reduced squared error by 25% [−96%, +45%] and helped 7 of 16 children. Adding birth to a forecast made at the second visit reduced error by 38% [−31%, +77%] against the second reading model. The same addition increased error in both refitted ridge models. None of the planned success criteria passed.

## Testing differences between children

A secondary check removed every group trend by scoring differences between children. A simple model of independent measurement noise gives more weight to an average of two past readings than to one. We compared that rule against a similarly scaled last reading and regressions refitted after excluding both children in each pair.

| Reduction in squared error of log differences | Edinburgh saliva, n = 16 | US hospital blood, n = 10 |
|---|---:|---:|
| Against scaled latest reading | +14% [−76, 74] | −2% [−18, 65] |
| Against refitted two-reading ridge | +27% [6, 68] | +13% [−13, 83] |
| Against no difference between children | +30% [−24, 77] | −12% [−123, 19] |
| Fraction of shuffled first visits that scored worse | 91% | 35% |

The apparent improvement against ridge in Scotland did not clearly replicate. The US measurements span hospitalization, with a middle visit at about a month. The Scottish series extends much longer. The US study contributed to the original early rate, which cancels algebraically from the difference test. This check reuses both studies. It cannot identify assay noise or establish independence of successive errors.

## Data and assumptions

* [Schneper et al.](https://doi.org/10.1371/journal.pone.0280184) and [Princeton Data Commons](https://doi.org/10.34770/s1z7-fh55) supply the 35 preterm and 39 term-born records. We use saliva measurements and model nominal periods. The locked plan describes the oral sampling as buccal. We make no assumption of a pure cell type.
* [The US pilot](https://doi.org/10.1371/journal.pone.0243468) gives a log ratio of blood measurement means of log(1.02 / 1.26) from the first week to near discharge. Its Table 2 provides rounded readings for the sensitivity and pairwise analyses.
* [Aubert et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3355073/) supply a cross-sectional lymphocyte ratio, 10.0 / 11.2. The alternative granulocyte ratio is 9.9 / 10.3. These curves describe differences across ages.
* [Lin et al.](https://elifesciences.org/articles/60389) and [WASH Benefits Bangladesh](https://osf.io/9snat/) provide the slope 0.678 of later on earlier log T/S in 535 children. We use this slope for the individual departure from the baseline log mean. Reading it as a reliability coefficient in the secondary check is an assumption.

The shift and slope transfer across tissues, ages, assays and populations. Baseline centering requires a group of children. The frozen forecasts use only historical readings. Local regressions use leave-one-child-out fits with internal five-fold tuning for ridge. Paired 95% ranges use 10,000 whole-child bootstrap draws conditional on the predictions. They omit refitting uncertainty and unknown family clustering. The separate sensitivity analysis resamples US infants, 67 Bangladesh blocks and Scottish infants with missingness. Its range for improvement over constant timing widens to −107% to +22%. It holds the cross-sectional age profile fixed. No adjustment for multiple comparisons. The timing and pairwise checks followed the original scores.

This unranked research exercise evaluates infant development. It provides no evidence that telomerase activation is safe, that polymerase errors explain cancer risk, or that these estimates transfer to adult aging.

## Reproduce

Run from the checkout or replay bundle using NumPy and openpyxl. Source downloads are checksum-verified. Keep the directory private. Only summary metrics are included in the archive.

```sh
DATA="$HOME/.cache/biotwinbench/telo-replay"
python -m studies.telomere.infancy.evaluate "$DATA" --download --check
python -m studies.telomere.infancy.path "$DATA" --check
python -m studies.telomere.infancy.smoothing "$DATA" --check
python -m studies.telomere.infancy.demo --check
python -m unittest tests.test_telo_infancy
```

[Primary results](results.json) · [Trajectory comparison](path.json) · [Pairwise results](smoothing.json)
