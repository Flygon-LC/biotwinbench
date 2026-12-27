# Does a blood measurement improve forecasts of neurological decline?

[Open the comparison](demo.html) · [Change the assay scale](calibration.html) · [Follow-up sensitivity](assay_results.md) · [Simulator module](../../../biotwinbench/simulators/telomere_course.py) · [Local plan](PLAN.md) · [Primary results](results.json)

**The same telomere rule helped forecast the transition to secondary progressive multiple sclerosis and hurt forecasts of first relapse after enrollment.** This was a small retrospective study. The main test for an added predictive contribution failed. A simple cutoff used by the German authors did better on progression, and disability forecasts were worse with the blood term.

## What crossed between studies?

[Krysko and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC7135931/) studied 516 people in the US. In a matched subset of 46, their adjusted estimate of the odds of secondary progression was 1.4 times higher per 0.2 lower baseline leukocyte telomere to single-copy gene ratio (T/S). The 95% interval was 0.61 to 3.4. The estimate was uncertain and included the opposite direction.

We transported that coefficient to a different country and assay. Every German fit adds the same term, log(1.4) × (1 − T/S) / 0.2, to the log odds and re-estimates the intercept and the other coefficients with the predicted participant held out. The trial compares models with a fixed blood term, no blood term, a blood term fitted locally and a locally fitted indicator for T/S below 1. The reference DNA in Germany came from a pool of baseline samples. The numerical cutoff is specific to that assay. For the separate annual disability check we used the US longitudinal association of 0.25 disability points per 0.2 lower baseline T/S. The US authors did not estimate an individual rate of change with that coefficient.

[Hecker and colleagues](https://doi.org/10.1007/s12035-021-02315-y) released [Online Resource 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC8128833.1/12035_2021_2315_MOESM1_ESM.xlsx). We use all 40 participants who started with relapsing-remitting disease. The blood measure averages three baseline runs. The clinical fit uses age, sex, disease duration, prior-year relapse count, baseline Expanded Disability Status Scale (EDSS), a missing-score indicator and an indicator of baseline treatment. Each fit estimates means, fills missing EDSS and scales predictors within its training group. Future treatments and follow-up blood samples are excluded.

The German paper already reported an association between short telomeres and progression. We read it before specifying this test. Only the blood coefficient transferred from the US. Clinical coefficients were fitted in Germany. The local predictors use other people's outcomes from this same study. There was no sealed replication.

## Primary test

Brier score is the mean squared difference between the predicted probability and a zero or one outcome. Lower is better. Each person has a separate out-of-sample prediction. Exclude early censoring only if the event is still unknown at the specified horizon.

| Outcome | Scorable / enrolled | Events | Clinical | Clinical + US rule | + local continuous term | + local cutoff |
|---|---:|---:|---:|---:|---:|---:|
| Progression by 10 years | 27 / 40 | 12 | 0.2511 | 0.2299 | 0.2369 | 0.2285 |
| Progression by 5 years | 33 / 40 | 5 | 0.1337 | 0.1263 | 0.1302 | 0.1266 |
| First relapse by 10 years | 31 / 40 | 18 | 0.2437 | 0.2798 | 0.2274 | 0.2495 |

Ten-year progression error was 8.4% lower than the clinical model. Predicting 0.5 for everyone scored 0.2500. The main comparison improved for 16 of 27 people. The table below gives absolute reductions in Brier score. A gain of zero means equal average error.

| Reference | Gain | 95% range holding forecasts fixed | 95% range refitting |
|---|---:|---:|---:|
| Clinical | +0.0211 | −0.0057 to +0.0499 | −0.0093 to +0.0632 |
| Local continuous term | +0.0070 | +0.0031 to +0.0119 | −0.0173 to +0.0308 |
| Local cutoff | −0.0014 | −0.0258 to +0.0254 | −0.0508 to +0.0451 |

The fixed comparison draws 10,000 whole-person samples. The second reruns the entire held-out fit on 2,000 samples and excludes every copy of the predicted person. The latter captures more sources of variability. Both condition on the US coefficient and study selection. Replacing that coefficient with the low end of its published range changed the clinical comparison to −0.0490. The upper end gave +0.0123.

All three assay runs, both alternate penalties and the quadratic fit retained the positive direction against the clinical comparator. Within sex and age strata, 93.4% of 999 shuffles did worse. This fell short of the planned 95%. The 13 unknown progression outcomes matter. Giving each its more favorable or less favorable possible label at fixed forecasts bounds the all-person gain at −0.0075 to +0.0328. Informative dropout could reverse the sign. Pooled leave-one-out AUC in the JSON can be misleading because each fit has a different event fraction. Training prevalence alone mechanically reverses event order. Use the paired ordering test below for discrimination.

Across 303 recorded annual visits in 36 people, participant-weighted EDSS root mean squared error increased from 1.067 to 1.113 points with the transferred association. Repeating baseline gave 1.096. EDSS is ordinal. These scores approximate its spacing and exclude unobserved visits.

## Same people, different outcomes

[Follow-up plan](COURSE.md) · [Timing and paired results](course.json)

We saw opposite directions in the original analysis and then checked them on identical participants. For the 26 people with both ten-year outcomes known, the progression improvement was +0.0218 and the relapse improvement was −0.0323. The difference was +0.0541 [0.0070, 0.1142] over 2,000 jointly refitted bootstrap draws. About 99% of matched shuffles gave a smaller difference. The five-year contrast was +0.0127 [−0.0127, 0.0424], with 1,892 valid draws. The two events can occur in the same person. A difference between gains does not establish either gain on its own.

The demo shows separate forecasts at years 3 through 10. All eight comparisons favored the US rule over clinical predictors for progression and disfavored it for relapse. Against the cutoff the rule lost on progression at seven horizons. The horizons reuse observations and people. The samples and fitted models differ across years. These are separate forecasts, with no monotonicity constraint.

## Event timing with all 40 people

[Stress test plan](RISK.md) · [Risk set results](risk.json)

A constant-rate model used follow-up until event or censoring. The progression gain in negative log likelihood was +0.0525 [0.0022, 0.1047] at fixed predictions. We then relaxed the constant-rate assumption with a Cox model and Breslow handling of ties. Both analyses treat the US log odds as a candidate log rate contribution. This is a modeling assumption.

We withheld both members of each pair where one person's event preceded the other's last observation. The rate ratio determines the predicted probability of the observed order. The same person participates in many pairs. These are 40 participants throughout.

| Model | Progression order correct, 316 pairs | Progression log loss | Relapse order correct, 519 pairs | Relapse log loss |
|---|---:|---:|---:|---:|
| Clinical | 71.4% | 0.571 | 57.2% | 0.695 |
| Clinical + US rule | 76.6% | 0.499 | 50.7% | 0.735 |
| Clinical + local continuous | 75.9% | 0.508 | 53.8% | 0.707 |
| Clinical + local cutoff | 81.0% | 0.465 | 54.9% | 0.712 |
| US rule alone | 69.3% | 0.630 | 48.2% | 0.748 |

After refitting with each person removed in turn, the US rule always beat clinical predictors on progression log loss and always lost to the cutoff. In 1,998 usable resampled training sets with a median of 15 unseen people per test, it beat clinical predictors 94.3% of the time on progression and 25.0% on relapse. On progression it beat the cutoff just 22.9% of the time. These overlapping stress tests are not independent replications. Pair exclusion cannot correct informative censoring.

All follow-ups are exploratory with no multiplicity adjustment. This is evidence about a published blood proxy in one disease cohort. It cannot identify mechanisms of aging, telomerase activity, polymerase errors, or treatment effects. No patient advice or official ranking changes.

## An external test of disability status

[Plan and field checks](TRANSFER.md) · [Transport results](transfer.json) · [Mexico study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9862686/) · [Source workbook](https://doi.org/10.6084/m9.figshare.17097470.v2)

The Mexican study has a single visit. It cannot replicate ten-year progression. We estimated the probability of being in the higher disability group (EDSS ≥ 3.5) given age, sex and disease duration. The extended model adds the log telomere measurement, standardized within each cohort to account for assay scales. This requires an unlabeled target group. Coefficients and intercept came from the source cohort only. Neither baseline direction showed an improvement.

| Source → target | People scored | Clinical Brier | With telomeres | Gain with refitted 95% range |
|---|---:|---:|---:|---:|
| Mexico → Germany at baseline | 38 | 0.2577 | 0.2655 | −0.0078 [−0.0290, +0.0166] |
| Germany → Mexico at baseline | 71 | 0.2313 | 0.2338 | −0.0025 [−0.0214, +0.0156] |
| Mexico → Germany at year 5 | 32 | 0.2123 | 0.2247 | −0.0124 [−0.0366, +0.0107] |
| Mexico → Germany at year 10 | 23 | 0.2846 | 0.2802 | +0.0043 [−0.0316, +0.0319] |

Both training and target participants were resampled 2,000 times. Directly including initial disability in local German clinical fits was much more useful at ten years (0.1469). Adding the log blood measurement increased error to 0.1628. A local clinical model uses information unavailable to the Mexican fit, so this is a benchmark for usefulness, not a matched comparison of those two models.

The workbook lacks an explicit codebook. We inferred the OCOK grouping and sex code from group counts and matching demographic means in Table 1. Four of 75 records lack a telomere result. The workbook’s available group means (3.924 and 2.854 kb) differ from the paper's (3.98 and 2.98). The two deposited versions list identical checksums. Removing the smallest reading still left both baseline comparisons negative. Replacing log lengths with normal scores of ranks gave changes of −0.0057 and +0.0001. These concerns limit the weight of this secondary analysis.

## Replay

Use NumPy and openpyxl from the source checkout or replay bundle. Source files stay in a private directory. Only aggregate scores ship.

```sh
data="$HOME/.cache/biotwinbench/telo-replay"
export OPENBLAS_NUM_THREADS=1
python -m studies.telomere.course.evaluate "$data" --download --check
python -m studies.telomere.course.course "$data" --check
python -m studies.telomere.course.risk "$data" --check
python -m studies.telomere.course.transfer "$data" --download --check
python -m studies.telomere.course.demo --check
python -m unittest tests.test_telo_course
```
