# Two surgeries and two telomere maintenance tests

[Interactive forecast](demo.html) · [Primary results](results.json) · [State model](transition.json) · [Extraction audit](audit.json) · [Lookup limits](limit.json)

**The proposed biological link failed its primary forecast.** In 64 people with glioma, adding two tissue markers to the initial assays and tumor type raised the error of a forecast for the next surgery by 2.06%. A simple model that kept some information from the initial assays did better than one relying entirely on tissue markers. Once we included those initial assays, we could not demonstrate that the two markers or a joint transition improved on simpler alternatives.

This exploratory, unranked analysis extends TeloBench from estimating one measurement using another at the same visit to testing a change of state across visits. The labels record whether a tumor tested positive for telomerase activity and whether it had a positive C-circle test, a sign of alternative lengthening of telomeres (ALT). Both can be positive and both can be negative. The tissue markers are TERT promoter mutation status and ATRX loss. Neither marker directly measures enzyme activity. The case series contains no repeated length outcome for this analysis, and does not test SBS9, polymerase fidelity, cancer risk, normal aging or the effect of treatment.

## Source and timing

[Kim et al., Genome Medicine (2022)](https://doi.org/10.1186/s13073-022-01095-x) reported the original measurements, changing tumor profiles and limits of genetic classification. The publication describes a diagnostic series of 412 tumors and a separate longitudinal group at one hospital. They do not provide external hospital replication. We had read the conclusions and seen the plots before analysis. Local plans record the order of decisions and have no independent timestamp. The source is public. The replay uses only the published graphics, and the package contains no participant table.

* Figure 4c depicts 59 pairs and five triplets. We manually transcribed the path geometry and checked every direction against the arrowhead in the pinned image. The program reads the six histology colors and two marker calls at each starting node. It verifies 133 unique nodes, 64 paths, five triplets, four cases with marker changes and 37 unchanged profiles from first to last. Shifting each sampling strip up or down one pixel preserves every decoded label. The first-to-second count is 38 unchanged. The program uses only the first observation as input. It never uses the chart order, which depends on later events. We use the authors' state labels throughout. We did not infer quantitative activity from panel 4b or try to pair plotted points between panels.
* The paper reports 83 to 3,039 days between the first two surgeries, with median 538 days. The model predicts the next observed surgery, with no information about timing or therapies. This selects people with repeat samples. It does not estimate the chance of returning, time to progression or an untreated course.
* The plans and code are [primary comparison](PLAN.md), [transition comparison](TRANSITION.md), [alignment audit](AUDIT.md), [supplement check](SUPPLEMENT.md) and [arithmetic check](LIMIT.md). All comparisons after the first were motivated by results already known.

## Primary test

Each person has one held-out forecast. Each training set selects ridge shrinkage internally by leaving out one training person at a time. The four output probabilities are projected onto the simplex. The loss is the mean sum of squared differences between predicted probabilities and four outcome indicators (multiclass Brier, lower is better). Improvement means 100 × (1 − new loss / comparison loss).

| First-surgery inputs | Next-surgery loss |
|---|---:|
| Predict exact repetition with certainty | 0.81250 |
| Frequencies in other patients | 0.71454 |
| Initial pair of test results | **0.61635** |
| Initial tests and tumor type | 0.64242 |
| Add ATRX status only | 0.64840 |
| Add TERT promoter status only | 0.65219 |
| Add both markers | 0.65564 |
| Initial tests, tumor type and their interactions | 0.63364 |
| Add both markers to the interaction model | 0.64798 |

The gain for adding both markers was −2.06% [−3.81, −0.35] on the additive model and −2.26% [−3.98, −0.63] with interactions. Ranges here are 95% percentiles from 10,000 paired person draws **at fixed forecasts**, ignoring shared training uncertainty. Removing any one person and repeating the fits still gave −2.43% to −1.30% against the additive control. Marker shuffles within the initial test pair and histology did at least as well in 751 of 999 draws. Only 45 people belonged to strata with varying markers.

Both single-assay margins worsened. Scoring the final surgery instead gave −1.46% and excluding the triplets gave −2.55%. For separate binary models, adding initial ALT when forecasting later telomerase beyond initial telomerase, markers and histology gave −15.36%. Reversing those assay roles gave −1.61%. These outcomes do not establish independence of the underlying mechanisms.

## What the simulator learned

[Transition model](../../../biotwinbench/simulators/telomere_advance.py) forecasts a mixture of the initial state and a reference distribution. Each outer fit estimates a common weight on the first tests by least squares on the other people and constrains it to the unit interval. Its mean was 0.388 with marker-specific frequencies. The weight is a predictive coefficient, unrelated to a measured biological rate. We also fit the two assay margins independently and multiply the probabilities to form four states.

| Comparison for the marker-specific update (loss 0.59103) | Comparison loss | Improvement, 95% refit range |
|---|---:|---:|
| Marker-specific frequencies alone | 0.67305 | +12.19% [0.34, 28.50] |
| Same update with pooled diagnostic frequencies | 0.59216 | +0.19% [−4.72, 4.07] |
| Same update with local training frequencies | 0.59642 | +0.90% [−5.98, 5.95] |
| Refit ridge on first tests alone | 0.61635 | +4.11% [−5.78, 19.68] |
| Separate retention for each assay | 0.60553 | +2.39% [−1.99, 7.13] |
| Independent margins at shared retention | 0.60100 | +1.66% [−2.04, 4.31] |

These are 2,000 resamples of both diagnostic counts and longitudinal people. All copies of a test person stay out of training, including inner tuning. The marker-only comparison looks suggestive, but its fixed-prediction range spans −1.54 to +25.68%. Only one of 999 shuffles of the initial assays together within histology and marker group matched or beat the update. This supports the importance of the person's own starting measurements in this sample. The small differences against stronger controls do not establish an advantage from the marker link or joint modeling. Leaving entire histology categories out of training gave 0.59433 with marker-specific rates and 0.59510 without.

### A reference count discrepancy

Figure 1c displays 412 very narrow columns, with gray and white cells hard to distinguish. The central reading reproduced the four class totals (160 neither, 64 ALT only, 149 telomerase only, 39 both) but classified **285** as having both marker results. The supplement's Figure S3a groups **269** observations and notes one more exceptional case. We cannot reconcile exact marker availability from these graphics. The primary test above is independent of this reading.

As a sensitivity check we reconstructed the grouped S3a strips from color boundaries. Using those 269 observations, the gain versus pooled updating was +0.14% [−4.61, 3.94]. Perturbing nine boundaries by up to one case produced 19,683 combinations, with gains from −0.91% to +0.84%. The 75 alignment and missing-shade settings in Figure 1c gave −1.17% to +0.65%. The direction depends on small extraction choices. The grouped strips and main figure describe the same source. Neither supplies independent confirmation.

## What even a lookup with all the answers misses

A deterministic rule must assign the same answer to identical inputs. Allow it to see every answer and choose the most common outcome in each group. The minimum mistakes equal the number of people minus the sum of the largest outcome count per group. For probability error, the best answer is the observed outcome distribution in each group.

| Starting categories | Distinct profiles | Profiles with different outcomes | Minimum mistakes | Minimum Brier |
|---|---:|---:|---:|---:|
| Markers and tumor type | 9 | 7 | 31 | 0.61295 |
| First two assays | 4 | 4 | 26 | 0.54234 |
| All four tests and tumor type | 20 | 10 | 19 | 0.37500 |

These are hindsight calculations for these exact categories and cases. Changing inputs, grading or time information changes the bound. They do not bound biological predictability or what an algorithm can learn on another cohort.

The [slider](demo.html) mixes the initial assays with the **published four frequencies in all 412 tumors**, bypassing the disputed marker reconstruction. At 50% weight the error was 0.58489, 4.58% below even the best marker-and-type lookup. Any weight strictly between 21.87% and 64.04% achieves a gain on these records. We noticed the comparison after seeing outcomes. The margin held after any single omission and 2,004 of 2,016 double omissions, and after every single starting assay bit flip. Two of 128 possible later assay flips reversed it. The gain fell to 0.05% on the final surgery. In only 2,700 of 10,000 person resamples did it beat the newly optimized hindsight lookup. Duplicating observations makes a hindsight lookup especially favorable. This check describes sample dependence and is not a test of population effects.

## Replay

Open [demo.html](demo.html) directly. In the extracted package or repository root on Linux with Python 3.14, run the following. The first command after tests checks the archived calculations and display. The second downloads the [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9367055/) and its supplement from the public PMC archive, verifies both hashes and rebuilds the four reports. Omit the download flag to repeat from a populated external cache. The PDF bytes must match. Local extraction uses the exact pinned figure layouts. Publication rights remain with the source authors.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/advance/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_advance
python -m studies.telomere.advance.replay
python -m studies.telomere.advance.replay "$HOME/.cache/telobench-advance" --download
```

To move beyond this comparison, freeze the transition before evaluating it at another hospital with dated observations, both functional assays and an independent repeated telomere-length outcome. Compare against a refitted time-aware model of the two assays separately. Do not infer telomere maintenance safety or a clinical benefit from this benchmark.
