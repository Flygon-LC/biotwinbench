# TeloBench · Predict the next visit

**None of the tested telomere links met the criteria for a consistent forecast improvement.** We tested the value of earlier growth and function for predicting a later blood telomere measurement, and the reverse direction. This extends the [hidden-tissue study](../tissues/README.md) to measurements taken at different times. The cohorts and input channels also differ, so subtracting results between studies would be misleading.

[Interactive comparison](demo.html) · [Forecast model](../../../biotwinbench/simulators/telomere_followup.py) · [Development plan](PLAN.md) · [Adult plan](ADULTS.md) · [Exploratory refit](REFIT.md)

## Results

Each cell shows the percentage reduction in mean squared error after adding the named measurements to a separately refitted control. Negative numbers mean the new inputs hurt. The brackets give paired 95% bootstrap intervals for the linear comparison. These are retrospective tests of signed changes over one visit, with the corresponding starting value already in the control.

| Earlier input → later change | Held-out group | Linear ridge | Quadratic ridge |
|---|---|---:|---:|
| Growth → log T/S ratio | Bangladesh, 535 children | +0.01 [−1.10, +1.06] | −1.42 |
| Log T/S ratio → growth | Bangladesh, same children | −0.37 [−0.77, −0.01] | −0.60 |
| Body and blood markers → log T/S ratio | Costa Rica outside Nicoya, 739 adults | −1.61 [−4.37, +0.85] | −21.27 |
| Body and blood markers → log T/S ratio | Nicoya, 226 adults | −11.83 [−18.25, −6.62] | −17.78 |
| Log T/S ratio → function | Costa Rica outside Nicoya | −0.14 [−0.36, +0.08] | −0.62 |
| Log T/S ratio → function | Nicoya | +0.01 [−0.35, +0.35] | −0.29 |

All data are public. The papers and their reported associations were known. We wrote each local plan before its respective scoring step, with no outside registration. The later questions followed earlier results. The studies have different ages, inputs and assays. No participant-level files or trained individual predictions are distributed. No official rankings change.

### Early development

[Lin et al.](https://elifesciences.org/articles/60389) made the WASH Benefits Bangladesh data available via [OSF](https://osf.io/9snat/). Growth here comprises the age-standardized scores for length, weight and head circumference. Each comparison includes first-visit age, sex, season, assigned arm, maternal age and height. We compare the first T/S alone with the addition of all three growth measures, and conversely add the first T/S to all three growth measures for growth outcomes. In the growth-only check, each outcome gains access to the two other growth scores.

Of 818 rows, 539 had the required data, then four rows from duplicate compounds were excluded. The final sample spans 127 clusters and 67 randomization blocks. Prediction starts when the early measurements are collected. Follow-up began at least 295 days later. This is a complete-case research comparison, with no estimate for people missing visits. Neither the treatment arm results nor a correlation of growth with the T/S ratio is a causal estimate. Infancy does not represent older adult aging.

Repeating the last log T/S value gave RMSE 0.14003. A refit with the starting value, maternal and baseline variables reached 0.12845. Adding growth gave 0.12844. The gain from the first refit could reflect regression to the mean. Correctly matching growth to the child rather than substituting another child's first measurements from the same cluster improved MSE by 0.002% in the linear comparison among 529 eligible children. See [all results](results.json) for raw RMSE, MAE, individual outcomes, arm and fold comparisons, within-cluster substitutions and block omissions.

### Later life

We used [Rosero-Bixby et al., supporting data S1](https://doi.org/10.1371/journal.pone.0223766.s001) from the [Costa Rican study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0223766). Previous BioTwinBench work used CRELES for grip and organ studies. Of 968 returning participants, 965 had paired values for the three outcomes. We held out all 226 Nicoya residents from fitting, then applied the forecasts there unchanged. This is geographic transfer within one study. Training results pool out-of-fold errors for the 739 other participants.

Function averages the relative MSE reductions for disability and cognitive impairment. The physical set includes these two scores, BMI and handgrip, reversing the study's 10.8 kg offset for women. The six log blood variables are serum creatinine, glycated hemoglobin, C-reactive protein, triglycerides, total-to-HDL cholesterol ratio and DHEA-S. All models include age, squared age, sex, interview season and year, and proxy interview status. The T/S comparisons include first-sample storage time, freshness and assay lot on both sides. The input uses the log of the public T/S value without the paper's longitudinal normalization. Baseline specimens may have been assayed after the second visit, and some laboratory fields carry source adjustments. These are retrospective forecasts from early samples. An operational model would have to verify the timing of each assay and its calibration.

The physical set improved the linear functional comparison by 2.66% outside Nicoya and 3.20% in Nicoya. The quadratic comparisons went the other way, at −2.63% and −3.10%. After scoring, we [retested only disability and cognition](refit.json) with model form selected on training data. The Nicoya gain of 4.68% became a loss of 7.79% after adjusting for education. Excluding proxy interviews changed the result again. This sensitivity makes the original gain a poor basis for a claim of stable functional coupling. [Full results](adults.json) include each endpoint, both sexes and substitutions using 40 other-person draws with replacement per eligible participant in the same held-out partition, sex and age decade.

### Two measurements of the same specimen

[Nettle et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8245883/) measured the same 20 men by qPCR and Southern blot about 6.6 years apart. We used only their [empirical table](https://zenodo.org/records/3929510). For each left-out participant, ordinary least squares using both first readings increased MSE by 1.56% for log qPCR and 0.11% for log Southern blot relative to using the matching first measure alone. Both intervals were wide and crossed zero. The two-input estimate won for 10 and 8 of 20 men respectively. These estimates compare assays in different log units. They do not identify a biological interaction or establish assay equivalence.

## Scoring and safeguards

Predictions use no individual follow-up covariates. The WASH and CRELES studies use five inner folds to select ridge penalties independently for each outcome and refit. We scale columns on training data, form squares and pairwise products for the quadratic option, then rescale again within training. Optional CRELES physical and laboratory values use training medians and missingness indicators. Each model minimizes training-fold validation MSE over penalties of 0.0001 to 1000 in powers of ten. Outer folds keep whole WASH randomization blocks or whole people together. Penalty selection never sees the held-out region.

We compute 100 times one minus the ratio of pooled MSEs for each endpoint and average those percentages for composite outcomes. Each of 5,000 resamples retains the whole block in WASH, or the whole participant elsewhere. These intervals condition on fitted forecasts. They omit model-selection uncertainty and possible geographic clustering within CRELES. They are descriptive across many comparisons. The exact checks for an encouraging result differ across the plans. No model passed either study's full telomere criteria.

### Independent replay

Use a checkout with Python 3.11+, NumPy and pandas. The two download commands fetch only the three specified public files into a private directory outside the checkout. Each source has a fixed SHA-256 in [wash.py](wash.py) or [adults.py](adults.py). The WASH source file contains sensitive additional survey fields. Keep the file local. The loader retains only the listed study columns. Use each repository's terms and attribution. Remove the download option to repeat offline. A stale or altered source fails verification.

```sh
python3 -m pip install -e '.[science]' pandas
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/telo-followup"
python3 -m studies.telomere.longitudinal.evaluate "$data" --download --check
python3 -m studies.telomere.longitudinal.adults "$data" --download --check
python3 -m studies.telomere.longitudinal.refit "$data" --check
python3 -m studies.telomere.longitudinal.demo --check
python3 -m unittest tests.test_telo_followup
```

Without the check option, analysis commands print aggregate JSON. The demo command regenerates the offline HTML. All estimates are rounded to seven decimals for replay. To test a biological mechanism, a stronger dataset would pair repeated measurements in different tissues within the same people, include replicate assays to estimate measurement error and reserve an independent cohort for validation.
