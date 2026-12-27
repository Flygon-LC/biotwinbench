# Which blood tests improve a ten-year forecast?

[Open the offline research demo](demo.html) · [All estimates](results.json) · [Original plan](PLAN.md) · [Follow-up checks](CHALLENGE.md)

**Three additional blood tests reduced ten-year mortality forecast error by 4.64% and 4.65% in two later U.S. survey groups.** The harder test asked whether both sets of markers were necessary and whether adding a term for their interaction improved predictions. Neither passed. Relative blood telomere length also showed no clear additional benefit.

This research branch adds a statistical survival forecast to TeloBench. It uses actual baseline assays and no patient-specific follow-up measurements. The model can estimate a survival curve at three horizons. It cannot simulate organ physiology, establish why someone aged, estimate the impact of activating telomerase or guide care. Official model scores are unchanged.

## Replay

The [demo](demo.html) works without a server or internet connection. The standalone archive contains code and aggregate results. Use CPython 3.14.4 on Linux for the reference replay. Work from the repository or extracted bundle root. Read the [NCHS data user agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html) first. Use these public files exclusively for statistical analysis and reporting. Keep the cache private, outside the checkout. Do not try to identify anyone.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/cardiorenal/requirements.txt
python -m unittest tests.test_telo_cardiorenal tests.test_telo_crtrees tests.test_telo_kidney tests.test_telo_marrow
cache=$(mktemp -d)
python -m studies.telomere.cardiorenal.verify "$cache" --fetch
```

A full check verifies 52 published inputs, refits all models and checks the saved aggregates and static demo. Omit `--fetch` for subsequent offline runs. Use `--jobs 1` for a serial run. The replay verifies the Zhang article digest and computes bounds from hand-transcribed correlations in [kidney.py](kidney.py). It reads the other studies directly from the public tables, charts and survey files. Rebuild the graphic with `python -m studies.telomere.cardiorenal.view` and create the bundle with `python -m studies.telomere.cardiorenal.package /tmp/TeloBench-cardiorenal.zip`. Check `sha256sum -c SHA256SUMS` from the unzipped root. No source data, identifiers or individual predictions are in the archive.

## Who was tested

The 1999–2000 training sample contained 1,955 adults aged 40–79 at examination, including 337 recorded deaths by month 120. We froze all fits and transferred them unchanged to new participants in 2001–02 and 2003–04. These are distinct people from the same survey program. The project has previously used these outcomes, including in the earlier TeloBench survival analysis. The added measurements are new to this analysis. Cardiac risk associations in this survey were already [published](https://pmc.ncbi.nlm.nih.gov/articles/PMC10382006/). Our question is how much information remains after refitting increasingly strong alternatives.

We compared forecasts on exactly the same people within each test. The Brier score averages the squared difference between the probability forecast and the observed 0 or 1. Lower scores are better. The gain is 100 × (1 − new score / comparison score). A 4.64% gain describes prediction error. It does not measure accuracy, years of life or risk reduction.

| Survey | People | Deaths by year 10 | 17 inputs | Plus 3 tests | Relative gain and paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 2001–02 | 2,200 | 302 | 0.095713 | 0.091275 | 4.64% [1.08, 7.33] |
| 2003–04 | 2,292 | 373 | 0.107740 | 0.102733 | 4.65% [0.65, 7.01] |

Average predicted mortality still exceeded the observed proportion by 2.93 and 3.10 percentage points. Before adding the three tests these gaps were 3.74 and 4.47 points. The point estimates also improved when scoring with the NT-proBNP subsample weights. The target is the observed sample, with no claim of U.S. population calibration. The assays have different response weights and complete cases are selective.

## What contributed

Every row below compares separately fitted models, including separate penalty selection. Positive numbers mean less error. The two main marker groups did **not** each beat the other group alone with a positive lower interval endpoint in both surveys. This fails the [joint criterion](PLAN.md). Estimates are rounded to two decimals.

| Added last | Earlier test, % [95%] | Later test, % [95%] |
|---|---:|---:|
| NT-proBNP and troponin T after cystatin C | 3.48 [0.61, 5.60] | 1.54 [−1.60, 3.92] |
| Cystatin C after the two heart markers | 0.35 [−0.98, 1.51] | 2.06 [0.25, 3.31] |
| Troponin T after NT-proBNP and cystatin C | 0.10 [−2.06, 1.04] | 0.22 [−1.70, 2.07] |
| Heart × kidney interaction after all three | −0.02 [−0.61, 0.19] | −0.18 [−1.07, 0.14] |
| Telomere T/S after all three | 0.37 [−1.44, 1.90] | Unavailable |
| Telomere interactions after T/S and all three | 0.06 [−1.57, 1.02] | Unavailable |

All three markers together also beat routine alone in a second model family. The [tree comparison](TREES.md) improved by 3.27% [0.15, 6.42] and 4.61% [1.25, 7.89] against its own routine model. Cystatin C actually made the first cardiac tree forecast worse. Simpler linear-logit fits gained 4.19% and 4.00% from all three assays, with both intervals spanning zero. Replacing troponin T with Abbott troponin I on the same complete cases barely changed the scores. None of 999 joint shuffles of the cardiac readings within sex and five-year age groups matched the actual score in either survey. This tests whether person matching matters. It cannot isolate a causal pathway or rule out confounding.

## Stress tests

- **Training dependence.** With one training sampling unit removed, new folds and fresh tuning, the three-marker gain stayed positive in all 27 runs in each test. It ranged from 4.21% to 5.05% and 4.27% to 5.10%. All six matched penalties in the training grid retained a positive sign. Omissions overlap heavily.
- **More predictors.** We added eight more controls after seeing the initial gains. Among 1,838 training and 2,098 and 2,114 test adults with complete data, the three tests gained 3.40% [2.17, 10.50] and 5.04% [2.36, 13.00]. The intervals are asymmetric and condition on different selected penalties in the two arms. Held at identical penalties, gains ranged from 2.52% to 3.27% and 2.50% to 4.54%.
- **Time.** We independently fitted 5-, 10- and 15-year forecasts. In about 15% of test cases the three-marker predictions initially put a later cumulative probability below an earlier one. Enforcing monotonicity by least squares gave gains of 3.45%, 4.54%, 3.91% and 1.21%, 4.55%, 4.54% in the respective surveys. We kept the untouched ten-year fits for the primary test.
- **Ages 80 and up.** Error fell from 0.19279 to 0.18832 and from 0.18310 to 0.17185 in 257 and 363 older participants. These fits underpredicted average mortality by 2.44 and 4.74 points. We used the released age cap of 85. These are exploratory point estimates.
- **Specificity.** The cardiac pair above cystatin C appeared more useful for deaths attributed to heart disease than for cancer deaths. The relative gain differences were 4.79 points [−0.16, 7.68] and 2.05 [−4.51, 4.25]. Both comparisons are uncertain. The public files substitute time or cause for selected records.
- **Independent site.** We transferred a smaller model trained in the U.S. to [367 vascular patients in Graz](https://doi.org/10.1371/journal.pone.0321491). The AUC rose from 0.513 with age, sex, smoking and diabetes to 0.636 with two heart markers. The gain was 0.124 [0.044, 0.207]. With troponin alone as the extra marker it reached 0.635. The pair gained just 0.001 [−0.033, 0.036] over that model. The basic model ranked barely above chance. Using BMI as well gave 0.512 and 0.630. Restricting to training ages gave 0.602 and 0.710. This is a selected sample with 53 death flags and no observation times, so it cannot validate a ten-year forecast. See [Graz design and limitations](GRAZ.md).
- **Other telomere tests.** The U.S. same-exam gain from T/S for predicting log cystatin C over routine data was 0.08% [−1.64, 0.55]. That differs from predicting change. [Beijing follow-up](KIDNEY.md) shows why omitting age can suggest a stronger result. A [separate aplastic anemia study](../marrow/README.md) tests a prediction that failed across cohorts.

## Reproducibility and limits

The 17 inputs are exam age, sex, BMI, former and current smoking indicators, hemoglobin, red-cell distribution width, platelets, white count, lymphocyte and monocyte percentages, albumin, glucose, CRP, creatinine, urea nitrogen and GGT. We use the earlier study's creatinine adjustment. The main model includes standardized log labs, their squares and age products, age and BMI curvature and age by sex. The heart × kidney term multiplies standardized log cystatin C by the mean of both standardized log cardiac readings. The telomere interactions multiply negative standardized log T/S by each of the three standardized log readings. These are proxies for biological functions.

Fits minimize mean logistic loss plus half the penalty times the sum of squared slopes. Training-only five-fold validation keeps sampling units intact. We use 1,200 paired stratified refits, with independent training and test draws. The eight-control extension and cause tests use 600. Percentile intervals condition on penalties and use masked survey design variables. Tree intervals use 2,000 test-only draws holding fits fixed. These are exploratory checks with multiple comparisons and relatively few survey units. They do not capture model search, selection into complete cases, new populations or measurement change.

**Correction.** The first pass used screening age from the earlier survival study. Review found that [the plan](PLAN.md) specifies age at examination. We corrected all inputs, inclusion and age-group shuffling and repeated the full analysis. The initial screening-age primary comparison remains in `screening_age` in the archive. The local plan digests track design changes, without establishing the timing of a public registration.

The [source reader](sources.py) lists exact public files and digests. Codebooks cover [telomere T/S](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm), [cystatin C](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SSCARD_A.htm), [NT-proBNP](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SSBNP_A.htm), [troponins](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SSTROP_A.htm) and [mortality fields](https://www.cdc.gov/nchs/data/datalinkage/public-use-linked-mortality-files-data-dictionary.pdf). See the [linked file description](https://www.cdc.gov/nchs/data/datalinkage/public-use-linked-mortality-file-description.pdf) for disclosure protection. External studies retain their own data terms.
