# How far can one blood test go?

[Offline demo](demo.html) · [Observation model](../../../biotwinbench/simulators/telomere_triangulation.py) · [Original plan](PLAN.md) · [Results](results.json) · [Extra checks](checks.json) · [Lab comparison](labs.json)

**A second assay helped predict relative Southern blot readings. Only one of two groups passed the matching check.** The rule is ordinary linear regression reconstructed from published correlations. Training a regression locally gave similar errors. This is an unranked measurement study. It cannot establish faster or slower aging, a polymerase mechanism, risk from telomerase activation or intervention safety.

## What transferred

[Khincha et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5578154/) report 35 people with dyskeratosis congenita and 53 unaffected relatives from 36 families. We used their signed age correlations and the positive square roots of their inter-assay R² in the results section. In age, qPCR, flow-FISH, Southern blot order, the upper triangle in row order is (−.29, −.31, −.23, √.49, √.54, √.68) in patients and (−.12, −.37, −.50, √.42, √.43, √.73) in relatives. We averaged the two correlation matrices equally and solved separate normal equations for every subset. The full score is −0.097 × age + 0.241 × qPCR + 0.644 × flow-FISH, all standardized. The US paper already reported the relative associations of the tests.

[Gutiérrez-Rodrigues et al., Table S1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4237503/#supplementary-material1) provided the Brazilian test via the [public supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC4237503.1/pone.0113747.s002.pdf). The clinical series contains 45 patients and six relatives. We used the printed qPCR ratio and ignored the converted kb column. The US flow reading is for lymphocytes and the Brazilian study reports leukocyte readings. Neither assay is a direct measure of aging. Both papers and their qualitative findings were known. The hashed local plans document sequence and scope. They cannot establish independent registration or blinding.

Each group's unlabeled inputs set its own means and SDs. We score against the Southern blot terminal restriction fragment (TRF) reading in units of its group SD around its group mean. Thus this comparison requires a batch and only tests relative readings. No TRF observations enter these US predictions. Percentages are reductions in mean squared error relative to the named comparator. Parentheses show paired 95% percentile ranges from 10,000 row resamples with scaling recomputed and fits fixed.

| Full US fit compared with | 70 controls | 51 clinical records |
|---|---:|---:|
| US age + qPCR | 32.9% (10.6, 49.0) | 40.2% (14.0, 58.3) |
| US age + flow | 8.5% (−6.5, 22.1) | 15.2% (−2.2, 29.8) |
| Opposite Brazilian group, age + qPCR | 31.3% (10.2, 47.8) | 51.9% (27.0, 69.7) |
| Opposite Brazilian group, all inputs | 10.0% (1.9, 19.1) | 23.0% (6.6, 40.7) |

Ridge uses the other group's standardized coefficients, selecting a penalty by leave-one-out error in kb. Repeating the full comparison while resampling both groups and refitting ridge widened the last row's ranges to −1.9 to 37.2% and 1.9 to 47.9%. We held the US summaries fixed since we lack family-level records. Unknown dependence among Brazilian rows may also narrow intervals. The main gain remained positive after dropping both cord samples together or one clinical category at a time, and over all 4,096 corners of ±0.005 rounding of the US inputs. The rounding exercise omits sampling uncertainty. Reversing the transfer with the two averaged Brazilian correlation matrices reduced error against age and qPCR by 52.2% in US cases and 41.1% in US relatives. That check reuses development evidence.

**Why the planned result failed.** Pair similar people greedily on standardized age and qPCR and exchange flow readings. In 35 control pairs, squared error rose from 0.347 to 0.415. In 25 clinical pairs it rose from 0.463 to 0.844. With 19,999 random within-pair swap patterns, the one-sided probabilities of doing as well as the true assignment were .089 and .0035. We required both below .025. Minimizing total distance instead gave .152 and .0025. All 500 randomized nearest-neighbor pairings per group favored correct matching in a full swap, but they reuse the same observations. Some matches were distant, and the exchangeability assumption is approximate. Failure of the original check stands.

## What an ideal conversion could do

The following numbers are mean squared errors in kb². We gave each order-preserving conversion access to the answers. For the local fits in the [follow-up](CHECKS.md) we held out one row at a time, selecting ridge penalties inside each training set. The quadratic models include pair products and squares. Cross-validation folds overlap.

| Method | Controls | Clinical series |
|---|---:|---:|
| Best increasing or flat qPCR conversion | 1.380 | 1.430 |
| Same with arbitrary favorable tie breaking | 1.341 | 1.362 |
| Best conversion also allowed to decrease with age | 0.504 | 0.888 |
| Flow reading unchanged | 1.077 | 1.434 |
| Local age + qPCR | 1.128 | 2.104 |
| Local age + qPCR, quadratic | 1.112 | 2.378 |
| Local age + flow | 0.960 | 1.270 |
| Local all inputs | 0.913 | 1.260 |
| Local all inputs, quadratic | 0.963 | 1.320 |
| US score with local slope and intercept | 0.924 | 1.239 |

Adding flow to local age and qPCR helped 43 of 70 and 33 of 51 rows. Removing the largest single gain from the fixed predictions still left 17.5% and 35.7% lower error. The opposite-group all-input fit had errors 1.060 and 1.473, missing even the qPCR-only bound in the clinical series. The local result against qPCR alone survives rounding. Allowing age weakens the order constraints enough to beat the models in both groups with access to the answers. Neither floor is an out-of-sample estimate.

For each required comparison, one row of A takes the higher fit minus the lower. The fitted vector f must satisfy Af ≥ 0. For any nonnegative multipliers λ the squared loss has lower bound ‖y‖² − ‖y + Aᵀλ‖² by completing the square. We solve nonnegative least squares, enforce feasibility by taking the maximum over predecessors including self, and check the total gap below 10⁻⁷. These are numerical certificates.

[Precision check](PRECISION.md). Let each printed ratio move by at most d. If two ratios differ by at least 2d their order cannot reverse. This condition is also sufficient for realizability of a proposed monotone fit. For d positive, sort intervals by fitted value, resolving ties by increasing center. Each earlier lower endpoint is strictly below every later upper endpoint. The running maximum of the lower endpoints, plus sufficiently small increasing offsets, supplies ordered distinct readings. For d zero ties must be equal. Sweeping the finite set of pairwise half-gaps, the minimum error first reaches the local full model's error just **above** 0.045 T/S in controls and 0.030 in clinical records. Half a displayed hundredth is 0.005. These are worst-case tolerances for these printed outcomes. They are unrelated to estimates of biological or laboratory noise.

## When laboratories agree within a method

Exploratory after inspecting [Martin-Ruiz et al.](https://doi.org/10.1093/ije/dyu191) and their [workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC4681105.1/supp_dyu191_ije-2013-11-1173-File008.xlsx). We enumerated every complete pair for the six shared qPCR labs (4–9) and the two TRF labs (1–2), separately by round. We averaged available duplicate measurements per code, treating G* as G. Missing H in one qPCR lab in round one and missing L in a TRF lab in round two leave nine and six samples.

* Round one. All six qPCR labs agreed on 26 of 36 pairs. Both TRF labs gave the opposite order on I versus D and J versus D.
* Round two. The six agreed on 12 of 15 pairs. Both TRF labs reversed I versus K. Lab 10 participated only in round two. Its two triplicate means followed the six, with five of six individual readings in that direction.
* Lab 3 used STELA and sided with the TRF labs on all three conflicts. On I versus D the six qPCR estimates were 33–186% higher for I. The two TRF estimates were 12–16% lower.

Any combination nondecreasing in every one of those six qPCR readings can at best tie each reversed pair. The examples share samples and include cell lines of different origins. These are neither independent biological replications nor proof of which assay measures true length. The lab check tests a mathematical limitation on conversion, separate from the human prediction experiment.

## Reproduce

From the project or extracted replay root, use Python 3.14. The linked model is in [telomere_triangulation.py](../../../biotwinbench/simulators/telomere_triangulation.py). Only aggregate results ship. The download option fetches two public files and verifies their hashes. The PDF reader warns about two object offsets in the source PDF. A second parser independently reproduced all 484 analysis values. Set OPENBLAS_NUM_THREADS=1 for the tested configuration.

```sh
python -m pip install -r studies/telomere/triangulation/requirements.txt
python -m unittest tests.test_telo_triangulation
python -m studies.telomere.triangulation.replay ~/.cache/telobench-triangulation --download
```

For a separate local panel use a CSV with header `ratio,target,prediction` and 3–150 rows, using a prediction made without that row's target. The [checker](audit.py) reports only aggregate errors and a threshold. It does not verify provenance or independence.

```sh
python -m studies.telomere.triangulation.audit panel.csv --decimals 2
```
