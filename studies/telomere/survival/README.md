# What does a telomere measurement add to a survival forecast?

[Interactive results](demo.html) · [First plan](PLAN.md) · [Later test plan](REPLICATION.md) · [Model](../../../biotwinbench/simulators/telomere_survival.py) · [Early results](results.json) · [Later results](later.json)

**The telomere test failed. Two routine laboratory panels carried complementary information.** A model trained on 2,014 US adults had lower average prediction error than six single-panel alternatives in each of three later survey cycles covering 8,002 other adults. Explicit interactions between panels did worse on average. The predictions overestimated mortality. This is a retrospective research benchmark and leaves official results unchanged.

## First test, with telomere measurements

We used 1999–2000 NHANES for training and froze the model before scoring 2,263 different people in 2001–02. We asked whether a person's relative blood telomere length could help forecast all-cause mortality by 5, 10 and 15 years. Brier error is the average squared difference between predicted probabilities and event indicators. Lower is better. This is an analysis of the public sample, with equal weight for each time horizon.

| Inputs beyond demographics, smoking and BMI | Mean error |
|---|---:|
| None | 0.097399 |
| Age and sex adjusted telomere rank | 0.097310 |
| Counts and chemistry, linear laboratory terms | 0.091787 |
| Same plus telomere rank | 0.091809 |
| Both panels with flexible terms | 0.090934 |
| Flexible panels with log T/S, its square and age product | 0.091083 |
| Flexible panels with telomere rank and its interactions | 0.091740 |

The primary linked forecast increased error by 0.000806. With coefficients fixed, the 95% resampling range for that increase was 0.000474 to 0.001150. With training and test samples varied it was −0.000253 to +0.002711. The model lost at all three horizons and in the reverse comparison. Correctly paired T/S beat 169 of 999 shuffles within age and sex groups. We recomputed the rank for the recipient's age and sex. Shuffling the previously calculated rank instead gave 184 of 999. Neither met the 95% requirement.

The [earlier German analysis](../course/assay_results.md) used a healthy comparison group. Here we use the development sample as the reference, with no assumption of good health. The T/S ratio measures relative telomere length in a mixture of blood cells. The analysis cannot establish how fast telomeres shorten, effects of telomerase or proofreading, or effects of treatment on cancer or lifespan.

## Three later tests of the routine panels

We wrote a second local plan after the first comparison, before analyzing the three later waves. These waves have no T/S input. This part tests only the contribution of the routine panels. The baseline includes age, sex, age squared, age by sex, smoking status, body mass index and its square. Blood counts add hemoglobin, red-cell distribution width, platelets, white count, lymphocyte percentage and monocyte percentage. Chemistry adds albumin, glucose, C-reactive protein, creatinine, urea nitrogen and gamma-glutamyl transferase. They represent overlapping processes. They cannot identify physical connections between organs.

| Survey | People | Counts | Chemistry | Both | Both with 36 additional interactions | Ten-year forecast / observed for both |
|---|---:|---:|---:|---:|---:|---:|
| 2003–04 | 2,428 | 0.08320 | 0.08302 | 0.08028 | 0.08203 | 19.3% / 16.1% |
| 2005–06 | 2,394 | 0.07173 | 0.07258 | 0.07101 | 0.07045 | 18.6% / 13.9% |
| 2007–08 | 3,180 | 0.07746 | 0.07690 | 0.07540 | 0.07596 | 18.9% / 15.2% |

The table compares flexible fits using squares and age interactions for every included laboratory measurement. Each wave averages 5- and 10-year error. The equally weighted three-wave error fell from 0.08182 with background information alone to 0.07557 with both panels, a **7.64% relative reduction**. The improvement over the stronger flexible single-panel model was **2.45%**. These are reductions in error. The predicted ten-year mortality averaged 18.9% against 15.1% observed, a meaningful calibration failure.

| Error reduction from the two-panel flexible model | Estimate | 95% range with fixed training | 95% range with refitting |
|---|---:|---:|---:|
| Versus flexible blood counts | 0.001899 | 0.001078 to 0.002717 | −0.000170 to 0.003045 |
| Versus flexible chemistry | 0.001932 | 0.001543 to 0.002310 | 0.000853 to 0.002491 |
| Versus counts with added bends | 0.002029 | 0.001163 to 0.002883 | −0.000340 to 0.003129 |
| Versus chemistry with added bends | 0.002303 | 0.001856 to 0.002760 | 0.001261 to 0.003221 |

The forecast passed the planned comparisons against all single-panel controls, including the simple linear terms. Both panels helped at each time horizon averaged over waves, under exam weighting, and with 2001–02 as the sole training sample. In each wave, shuffling either panel among people of the same sex and five-year age band raised error in all 999 trials. That comparison also disrupts other correlations. It tests the value of matching the person and cannot identify a causal pathway.

The conclusion depends on what changes. Varying the training sample makes the gain over flexible blood counts uncertain. The linear two-panel fit lost to linear counts in 2005–06. Adding the 36 cross-panel terms to the flexible fit raised mean error by 0.000582, with a fixed-training range from −0.000099 to +0.001208. A two-panel model with added bends scored 0.07547. There is no compelling case here for a more elaborate simulator.

## How the forecasts work

We fit a conditional probability of death in each successive five-year period among people alive at its start. Each period has a distinct baseline. Age advances by five years and the model carries other baseline readings forward. Multiplying conditional survival probabilities gives cumulative mortality. No later laboratory value is an input. The published follow-up endpoint through 2019 is a separate one-step fit with unequal follow-up between waves.

Training-only steps include clipping continuous values at the 1st and 99th percentiles, taking logs of positive laboratory readings, fitting the age and sex reference for log T/S, and standardizing within the risk sets. The optional piecewise linear control adds bends at the training 20th, 50th and 80th percentiles. Cross-panel interaction terms use products centered on training medians. We fit ridge logistic models with separate unpenalized period intercepts, minimizing mean logistic loss over observed risk intervals plus half the penalty times the sum of squared slopes. Each variant chooses its penalty from 0.0003, 0.003 and 0.03 using five training folds grouped by masked sampling unit. Later cohorts use the same 15-year development objective. No calibration uses test outcomes.

We resampled masked sampling units with replacement within each survey stratum. The 2,000 paired test draws hold training fixed. The 200 paired refits also vary training, keeping the penalty choice fixed. These are descriptive percentile ranges with few sampling units. The intervals omit uncertainty from model and penalty selection and have no multiplicity adjustment. The written plans are local and have no independent timestamp. The source data are retrospective, publicly studied and drawn from one US survey program. The participants differ across waves. Complete cases, survival linkage eligibility and assay availability can select a different population. None of the results is an individual risk estimate or a nationally representative prevalence estimate.

## Sources and replay

Use CDC/NCHS public NHANES files for [T/S in 1999–2000](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm) and [T/S in 2001–02](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/TELO_B.htm), and linked [public mortality data through 2019](https://www.cdc.gov/nchs/data/datalinkage/public-use-linked-mortality-file-description.Pdf). NCHS substitutes some follow-up times and causes to protect confidentiality. Vital status itself is unperturbed. We use exam months and all-cause status. Creatinine corrections follow the [1999–2000](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB18.htm) and [2005–06](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/BIOPRO_D.htm) documentation. CDC/NCHS is responsible for the source data. The analysis and conclusions are ours.

The [source manifest](sources.py) pins 37 public files by SHA-256. Keep them outside the checkout and observe [NCHS data use restrictions](https://www.cdc.gov/nchs/policy/data-user-agreement.html). Only aggregate results ship. The replay uses NumPy and pandas on Python 3.11+. With an empty local directory on first use, run

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
data="$HOME/.cache/biotwinbench/survival"
python -m studies.telomere.survival.evaluate "$data" --download --check
python -m studies.telomere.survival.replicate "$data" --download --check
python -m studies.telomere.survival.demo --check
python -m unittest tests.test_telo_survival
```

Omit both download flags for subsequent offline runs. To regenerate the explorer from the aggregate results alone, run the demo command without the check flag.

## Additional check with boosted trees

This check came after scoring. We refitted a nonlinear model for each input set using histogram gradient boosting, predicting each horizon directly. Each fit uses up to seven leaves per tree, learning rate 0.05, minimum leaf size 35 and L2 penalty 3. Five grouped training folds select 30, 60 or 120 rounds by Brier error. These independent horizon forecasts need not be monotone. The earlier survey still supplies the only training participants.

Adding T/S to both routine panels increased average error by 0.001063 in 2001–02. Across the three later waves, using both panels reduced average error by 0.001391 [0.000641, 0.002095] versus counts and by 0.001533 [0.001165, 0.001909] versus chemistry. Brackets give the fixed-training 95% ranges. Both panels beat either panel in each wave. The main flexible survival model also had lower average error than all three of these tree fits. Only this [additional check](trees.json) requires scikit-learn. To repeat it after the main replay, install the tested scikit-learn 1.10.0 in a compatible Python environment and run

```sh
OMP_NUM_THREADS=1 python -m studies.telomere.survival.trees "$data" --check
```
