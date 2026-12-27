# Whose blood counts?

[Try the forecast](demo.html) · [Initial plan](PLAN.md) · [Results](results.json) · [New studies](transfer.json) · [Same people across visits](timing.json) · [Sample exchange](alignment.json)

**A 39% reduction in squared error survived removing each person's RNA from their own forecast.** A different signal ranked first out of 346 in one task and last out of the same 346 after changing vaccines and assay. The proposed interaction between telomere protection and DNA copying did not meet our criteria. The strongest result here is a check on how to evaluate personalized models.

This is an unranked retrospective TeloBench study. We test whether a signal in early blood RNA improves prediction of a later antibody measurement. No measurement here establishes telomere length, telomerase activity, copying errors, immunity to infection, treatment effects or an individual's rate of aging.

## How the test works

We used [the HIPC-II Immune Signatures Data Resource](https://doi.org/10.6084/m9.figshare.17096978.v1) and the study and location metadata from [Diray-Arce et al.](https://doi.org/10.1038/s41597-022-01714-7). [Prior work](https://doi.org/10.1038/s41590-022-01328-6) describes the association of plasma cell gene expression with antibody responses. Our comparisons concern a different question about out-of-study prediction, input timing and personal specificity. All figures below are our reanalysis. No new data collection or independent preregistration took place.

Each participant gets a percentile for each antigen among people in the same study. Ties use the middle position, with the lowest possible score at 0.5/n and the highest at 1 − 0.5/n. The outcome is the average of these later percentiles. A forecast of 0.5 represents the middle of the group. The score is mean squared error, so smaller is better. A gain of 39% means 39% less squared error compared with a specified model. It says nothing about the percentage of people who responded.

We computed day 0 inputs independently from the original antibody table, using all eligible antigens. We avoided the resource's summary fields that can choose an initial value using the greatest later response. Replicates use their median. A complete set of measurements and a later visit are required. Study labels and early measurements from peers are available to calculate ranks and scale expression. This is a batch comparison. We cannot forecast a single person in isolation from it. No held-out antibody outcomes enter fitting or input scaling.

### The discovery studies

- Georgia contributed SDY56, SDY269, SDY270 and SDY1119 (154 records). Connecticut contributed SDY63, SDY400, SDY404, SDY520 and SDY640 (119). We trained on each region and tested on the other, holding all companion studies together. Each retained participant code belongs to a single study. We cannot exclude undocumented repeat enrollment in different seasons.
- All 273 records had day 0 and roughly day 7 blood RNA (days 6–8) and later influenza hemagglutination inhibition (HAI) readings closest to day 28 in the planned day 21–46 window. Of these, 113 were aged 60+. [Counts](counts.txt) give the study, adult participant codes in the expression object after assay selection, and complete records before the minimum of 12. Counts include the five later checks below. SDY67 and SDY1276 use other RNA days and never enter training.
- For the baseline we used age, age squared, sex, the mean, minimum and maximum day 0 ranks and the square of the mean. The generic comparator added changes in T-cell, myeloid, cycling, repair and senescence panels from [our previous lung study](../respiratory/README.md). We then added the established plasma cell module M156.1, shelterin and polymerase panels, and their product, in that order. A flexible comparator used all remaining squares and pairwise products among the eight panels.
- For each gene, the primary input was the difference in deposited expression from day 0. We standardized within study, averaged available genes in each panel and standardized each panel. The day 7 level alternative used the follow-up expression itself. The [coverage note](COVERAGE.md) explains shared-gene checks. We used the noNorm object to avoid the additional harmonization of the combined expression set. Original studies may have processed samples jointly.
- [The simulator](../../../biotwinbench/simulators/telomere_response.py) predicts deviation from 0.5. Each ridge fit selects a penalty by holding out one training study at a time. Contributors have equal weight within studies. Studies have equal weight in training and equal weight within each held-out region. Each region contributes half of the overall loss. We report 100 × (1 − ratio of mean losses). The 95% ranges resample participant codes within studies. The 5,000 fixed-forecast draws and 500 retuned draws both keep the original ranks and input scales. Neither accounts for new-study uncertainty, all preprocessing choices or searching many models.

## What happened to the telomere hypothesis?

| Extra predictor | Test in CT | Test in GA | Combined | 95% range with retuning |
|---|---:|---:|---:|---:|
| M156.1 over generic RNA | +0.56% | +4.74% | +2.55% | −12.93 to +14.32% |
| Shelterin and polymerase over the previous fit | +3.76% | −0.27% | +1.89% | −16.92 to +8.88% |
| Their product over separate terms | +5.56% | −0.83% | +2.53% | −10.07 to +13.36% |
| Same product over flexible control | +0.13% | +0.08% | +0.10% | −3.10 to +1.44% |

The product ranked sixth of 28 pairs. Shuffling its polymerase input in baseline and age bands yielded a tail fraction of 0.034. The direction still differed between regions. In Connecticut the selected penalty rose from 0.1 to 1 when we added the product. Holding it at 0.1 for both fits left +0.185%, and holding it at 1 left +0.006%. The corresponding Georgia gains were negative at both settings. Restricting to shared genes produced −0.27% overall. The model has not earned a mechanistic link.

## One signature went from first to last

The [follow-up plan](TRANSFER.md) was written after searching the original flu studies. S3, a plasma cell surface signature, was the strongest extra module against generic RNA. It lowered error in all nine studies. Selection used these results, so they cannot independently confirm S3. We then froze the nine-study fits. Three new day 7 cohorts had a different assay, measuring total IgG near day 30. They included meningococcal vaccination (SDY1260, 30), a tuberculosis vaccine study (SDY1364, 12) and shingles vaccination (SDY984, 35). Some ages represent cohort-level values and two studies did not supply sex. A constant predictor centers to zero. We excluded SDY1328 because the raw and summary visit labels disagreed.

| Added S3 over generic | Discovery | New IgG studies |
|---|---:|---:|
| Retuned ridge | +13.15% | −9.40% |
| Penalty 0.1 throughout | +15.87% | −17.77% |
| Penalty 1 throughout | +9.72% | −6.69% |
| Rank for all three comparisons | 1 / 346 | 346 / 346 |
| 95% range for gain with retuning | −0.2 to +22.8% | −28.6 to +7.0% |

The 346 include M156.1 and all 345 other eligible modules. The initial external search in transfer.json listed only the 345 alternatives. The matched inventory in timing.json includes M156.1 on both sides. Retuning means using training studies only. The two fixed penalties were checked after inspecting the original fits. In the discovery data, S3 helped on both sides of the 60-year threshold in each region. Deleting one measured S3 gene at a time left gains of 10.80–14.56%.

In the new studies the gains were −20.8%, −10.9% and +2.3% respectively. The S3 model's error of 0.05066 exceeded 0.04630 for generic RNA, 0.04503 for age, sex and baseline mean rank, and 0.04972 for all eligible alternative modules together. Copying a same-week IgG rank also beat S3 in both studies where possible. In fixed-forecast draws S3 ranked first in 95.1% of discovery resamples and last in 70.0% of transfer resamples. The middle 95% of transfer ranks spanned 4–346. The reversal describes these samples. It cannot identify a vaccine, assay, timing or biological cause.

## The 39% result and a stricter control

The early and late flu checks used the same frozen fits. The model using six RNA levels (the generic five plus M156.1) at day 3 in SDY67 lost 18.7% versus baseline. At day 14 in [the Texas study SDY1276](https://www.immport.org/shared/study/SDY1276), it gained 38.98%. The [original publication](https://pubmed.ncbi.nlm.nih.gov/21357945/) asked different questions. Sample timing is confounded with study here. Everything below follows our observation of that large gain.

We used the same 196 people and day 28 target throughout the [alignment audit](ALIGNMENT.md). In these records, sex, study arm and expression batch label coincide. We cannot assign the difference to one of them. The arm means explain 49.1% of the variation in the pooled target. Even though the baseline includes sex, the coefficient came from other studies.

| Squared error | Group mean component | Within groups | Total |
|---|---:|---:|---:|
| Initial antibodies and demographics | 0.014388 | 0.019715 | 0.034102 |
| Plus personal RNA | 0.000174 | 0.020634 | 0.020808 |

The first component is the weighted mean of squared group-average errors. The second is the average squared deviation of each error from its own group mean. They sum before rounding. Mean error fell enough to mask a 4.66% rise within groups. Standardizing only RNA inside each arm reduced the overall gain to +6.12% [−4.19, +15.13]. Also ranking the antibody measurements inside arms gave −2.92% [−13.02, +6.32] on that different target.

**No personal expression required.** In each of [500 disjoint splits](DISJOINT.md), standardize genes and panels using one half only, give its group averages to people in the opposite half, then reverse. A recipient keeps their own demographics and baseline antibodies. The model uses no expression from that recipient in our calculation. Original array processing may still be shared. Averaging losses over the splits gives 0.02069, a 39.34% gain over baseline. The middle 95% of split gains were 38.95 to 39.61%. The paired participant range for improvement versus personal RNA was −8.70 to +9.43% with split predictions fixed. Similar point scores do not prove equivalence.

**Why shuffling can mislead.** Only 1.88% in the shuffle comparison (including the observed assignment) beat or tied correct matching when each person got a different person's RNA within their arm. Shuffles inject variation. Let e be the error with the arm average and d the person's RNA contribution minus that average. The extra squared error is mean(d²) + 2 mean(e d). The terms here are +0.002349 and −0.002218. Matching helps relative to random swaps, yet the remaining variation costs slightly more than it saves relative to the arm mean. For a uniform shuffle with no self-matches the expected cross term inside an arm of size n is the original cross term divided by −(n−1). This gives 0.02305 expected wrong-person error versus 0.02303 simulated.

A [post hoc halfway blend](BLEND.md) of personal and disjoint predictions gave 0.02016, a 2.57% improvement over disjoint alone [−1.98, +6.75]. Learning the individual weight from one arm to predict the other lost 1.59% relative to the full arm average. The data do not establish a reliable personal advantage.

### Would measuring antibodies again work better?

In a separate [complete-visit check](TIMING.md), 176 Texas records had all four RNA visits and concurrent day 14 antibody readings. We ranked and scaled within arm and compared the same people across times. Copying day 14 antibody rank scored 0.0056 and 0.0090, versus 0.0361 and 0.0319 with the day 14 RNA model. Equal-arm average squared error was about 4.7 times higher with RNA. Training on one Texas arm and testing the other, adding the six RNA panels to antibody histories raised error by 11.22% (retuned range from a 40.39% loss to a 4.25% gain). A single plasma marker panel also failed. This is a relative laboratory forecast, with no clinical application.

## Reproduce it

Use Python 3.14, NumPy and base R (tested on R 4.5.2). From the repository root run

```sh
python -m pip install -r studies/telomere/response/requirements.txt
python -m unittest tests.test_telo_response
python studies/telomere/response/replay.py ~/.cache/telobench-response --download
```

Use `--rscript /path/to/Rscript` if needed. The replay fetches three compressed members by byte range (about 549 MB) from [HIPC-II v1](https://doi.org/10.6084/m9.figshare.17096978.v1), verifies SHA-256 before reading R objects and uses a temporary directory for derived records. If range requests fail, place the original 4.25 GB immunesignatures.zip in the private cache and omit `--download`. Omit the flag for all later offline runs. Keep the cache outside the checkout. Source terms apply separately.

The independent [R audit](audit.R) uses the same extracted inputs and recomputes the Texas comparison with explicit folds and QR regression. The Python replay checks all four aggregate reports and seven local plan digests. No independent review or timestamp is implied. The demo and archive contain no individual rows. No paid model service was used.
