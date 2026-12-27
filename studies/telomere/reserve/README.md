# Can early telomere length forecast later growth?

**The benefit depended on what the growth model already knew.** Letting the projected growth limit vary with early telomere length reduced mean squared error by 62.1% and 16.9% in two local studies of human cell cultures. In follow-up tests, including prior doublings in the same curve reversed the gain in the US study. Including donor age reversed it in the Korean study. **The planned transfer test failed.**

[Original plan](PLAN.md) · [Aggregate results](results.json) · [Follow-up decisions](CHECKS.md) · [Forecast code](../../../biotwinbench/simulators/telomere_reserve.py)

[Same-donor activity test](CLONE_RESULTS.md) · [Historical slope challenge](HISTORICAL.md) · [Demo and full replay](../clocklink/README.md)

## What was forecast

Take the first two visits with a positive telomere reading and a cumulative count of population doublings. Starting at the second visit, predict how many additional doublings the population will complete by each requested date. Keep the starting information fixed for all dates. No later passage number, measurement or count of visits enters the forecast. The sampling date may itself reveal something about growth, especially when samples are collected as cultures reach confluence.

* [Sturm et al.](https://doi.org/10.1038/s41597-022-01852-y) published the [Cellular Lifespan Study](https://doi.org/10.6084/m9.figshare.18441998.v2). We used 16 control series from nine primary fibroblast lines, keeping study part, condition and replicate distinct. The early measurements were relative qPCR telomere signals. There were 276 later growth measurements.
* [Lee et al.](https://doi.org/10.1371/journal.pone.0144177) reported population doublings and Southern blot length in kilobases for disc cells from 14 adult donors. We used the first and third passages as the two early observations and all 97 later growth measurements in Table S1. Only 32 of those had corresponding telomere measurements in Table S2. Requiring another telomere reading would have removed most of the available growth data.

Each local fit leaves out a whole donor or cell line, including every replicate. Each donor has equal weight, split equally among series and then among later dates within each series. Transfer fits use all source donors. The earlier Hayflick and Mitotic studies used overlapping records. This retrospective analysis has local plans with checksums and no independent registration, blinding or ranking credit.

## How much did the assay help?

The initial speed times the requested gap gives a straight-line forecast x. The growth curve predicts R × (1 − exp(−g x/R)). The scale g adjusts early speed and R is the remaining growth limit. The simpler curve estimates one R for everyone. The linked curve estimates R = C exp(b z), with b constrained to be nonnegative. Here z is the standardized mean of two early log telomere measurements. These limits are fitted statistical parameters. No biological ceiling was measured.

Both curves refit all available parameters on the same grid. Entries below are mean squared error in squared population doublings. The last column gives the percentage reduction from letting R depend on the early assay, with a paired 95% donor resampling interval. Positive values favor that addition.

| Test | Shared limit | Assay-dependent limit | MSE reduction |
|---|---:|---:|---:|
| Sturm local | 145.40 | 55.08 | +62.1% [26.0, 81.7] |
| Lee local | 8.55 | 7.10 | +16.9% [−2.9, 33.2] |
| Lee fit tested in Sturm | 227.54 | 215.26 | +5.4% [−11.2, 11.7] |
| Sturm fit tested in Lee | 87.09 | 118.82 | −36.4% [−115.1, 22.4] |

We standardized the early signal against training donors for local fits. Transfer required a batch of destination **early** signals to estimate its own center and scale because the assays have different units. The remaining parameters were frozen. The two directions reuse the same donors. The Lee fit increased mean absolute error in Sturm from 9.73 to 9.75 doublings. The Sturm fit in Lee had higher squared error than predicting zero growth (110.65).

Locally, the assay helped eight of nine Sturm lines and eight of 14 Lee donors. Refitting after removing each donor in turn gave improvements of 34.3% to 64.6% in Sturm and −7.2% to 31.8% in Lee. In Sturm the first follow-up got worse (0.50 to 0.76 MSE), while the last improved sharply (516.95 to 118.78). In Lee the corresponding changes were 0.805 to 0.804 and 22.24 to 18.80. First and last refer to the available visits for each series. They span different durations.

For the wrong-sample check we retained the trained curves and substituted each other destination donor's early signal, averaging the errors over series within substitute donor, then donors. The correct readings reduced MSE by 63.4% in Sturm and 20.7% in Lee locally. In transfer the gains were +6.1% and −6.3% respectively. A substitute may also differ in age or prior growth.

## Stronger comparisons

The regressions include donor age and sex, early speed and interval, day, cumulative doublings and passage at the cutoff, forecast gap and projected straight-line growth. Each linear and quadratic ridge fit tunes its penalty by inner donor holdouts. The rescaled speed fit regresses growth on x through the origin. Each table entry is MSE. The last two columns add the same early telomere measurement to the corresponding regressions.

| Test | Rescaled speed | Linear | Quadratic | Linear with assay | Quadratic with assay |
|---|---:|---:|---:|---:|---:|
| Sturm local | 189.85 | 110.18 | 118.64 | 93.62 | 122.03 |
| Lee local | 18.96 | 9.12 | 7.68 | 10.39 | 8.40 |
| Lee fit tested in Sturm | 217.31 | 191.44 | 165.23 | 191.90 | 153.90 |
| Sturm fit tested in Lee | 47.18 | 65.13 | 352.27 | 88.25 | 349.27 |

Even the local gain of the assay-dependent curve against linear ridge was uncertain in both studies. The 95% intervals ran from −37.9% to +77.2% in Sturm and −6.6% to +46.0% in Lee. The original plan required gains over all four main controls on both error metrics, positive lower MSE bounds, stable omission results against the shared limit and improvement against substitution. Neither local nor transferred test satisfied all conditions.

## What changed after seeing the results?

In [exploratory checks](checks.py), we let the growth limit depend on one additional variable in both curves. For example, replacing C with C exp(a × standardized age) lets the model use age before we introduce telomere length. Each coefficient and growth parameter was fitted in the remaining donors alone. We evaluated each additional variable separately.

| Context in both curves | Sturm MSE reduction with assay | Lee MSE reduction with assay |
|---|---:|---:|
| Donor age | +18.6% [−38.6, 56.1] | −15.2% [−42.6, 2.0] |
| Doublings at the cutoff | −19.3% [−47.4, 11.2] | +7.4% [−28.4, 28.0] |

In Sturm the prior-count curve alone scored 54.85, slightly better than 55.08 with the assay alone. In Lee the age curve alone scored 5.50 versus 7.10. Neither comparison establishes that a particular variable explains the others.

* At exactly 30 days the original local gains were +26.8% and −1.2%. Every series spanned this date. The target was linearly interpolated between measurements. Both intervals crossed zero.
* Restricting Sturm to Control_21 retained nine lines and 255 later readings. The initial shared-limit comparison still gave +64.6%.
* Transferring only the signal coefficient b and refitting the growth scale and limit locally gave +38.1% in Sturm and −29.6% in Lee against the shared limit. Both performed worse than locally fitting b. The full-data b estimates were 0.4 in Sturm and 0.1 in Lee.

Intervals resample whole test donors 10,000 times with predictions fixed. They omit training uncertainty, choices made after earlier studies and differences among laboratories. Nine and fourteen donors give little precision. The 373 measurements do not represent 373 independent experiments. These observations measure net population growth in selected cultures. They cannot establish a causal mechanism, individual cell division histories, human aging rates or treatment effects.

## Replay

From the project or replay root, use Python 3.14 with NumPy 2.5.4. The unit tests use synthetic series and archived aggregate results. The final command retrieves three public files into a separate private cache, checks SHA-256 digests, refits all models and verifies the rounded aggregate results. Omit `--download` for an existing cache. Without `--check` the command prints the regenerated aggregates.

```sh
umask 077
python -m pip install -r studies/telomere/reserve/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_reserve
python -m studies.telomere.reserve.replay "$HOME/.cache/telobench-reserve" --download --check
```

The [input reader](sources.py) checks file versions and coverage. No donor-level records or individual forecasts are included.
