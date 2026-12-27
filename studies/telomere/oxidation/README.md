# Can stress markers help forecast the next blood telomere measurement?

[Interactive comparison](demo.html) · [Forecast plan](PLAN.md) · [Forecast scores](results.json) · [Upper limits](ceiling.json) · [Independent calculation](audit.json)

**The proposed connection failed in 464 children.** A year-one index combining four urinary markers of oxidative stress and three stool markers of gut health increased squared prediction error by 0.039%. Four of five training splits assigned it zero weight.

**Even with the answers visible**, the best decreasing correction we found across every blend of the two indices in both specified families could remove at most 2.11% of the baseline error. That ceiling fell to **0.86%** if the bottom 5% had to receive one correction and the top 5% another. A flexible curve learned using other children alone increased held-out error by 0.93% at equal weights with the interaction.

This is an unranked, retrospective TeloBench study of childhood development. It extends the earlier growth-only comparison using overlapping public data. This is one trial, with held-out randomization blocks. We have no independent cohort replication. The results do not establish a causal pathway, an intervention effect, an adult aging rate or a limit on what other biological measurements might predict.

## Three public analyses of the same trial

| Source | Measurements used | Public release |
|---|---|---|
| [Telomere length and growth](https://doi.org/10.7554/eLife.60389) | Blood T/S, body growth, maternal and baseline variables | [OSF 9snat](https://osf.io/9snat/), xhsgw |
| [Stress and epigenetic programming](https://doi.org/10.1038/s41467-024-47896-z) | Four urinary F2-isoprostane readings at year one | [OSF 9573v](https://osf.io/9573v/), nfyh8 |
| [Gut health and growth](https://doi.org/10.1371/journal.pntd.0012881) | Stool myeloperoxidase, neopterin and alpha-1-antitrypsin, urinary lactulose and mannitol | [OSF cg8dv](https://osf.io/cg8dv/), 84dhz |

We matched records using the published compound key. We excluded duplicates in each release before filtering and checked cluster, block, sex, assignment, urine age and month. Those checks agreed on all 730 unique three-way matches. A compound key does not independently establish identity. We used the recorded ages at the health, growth, urine and stool visits to check the ordering. The first year-two visit occurred at least 294 days after the last year-one input, with a median gap of 424 days. Health-visit age is a timing proxy for the blood measurement.

We retained 464 complete records in 124 clusters and 67 randomization blocks, including 260 assigned to the combined intervention and 204 controls. These are the two arms in the telomere file. We required complete year-two growth and stool outcomes for the secondary analysis. Selection on observed follow-up limits the scope to these returnees. No year-two values, gaps or IDs are predictors. The two-year urine sugar measurements are unused.

T/S is the ratio of a blood telomere signal to a single-copy gene signal. We predicted the signed difference of its natural logs. Repeated readings can change with blood cell composition and assay variation. The stress markers are indirect measures. These files do not tell us which chromosome copies accumulated damage or whether telomerase or polymerase activity changed.

## The forecast

Each child contributes once to test error. We assigned whole blocks to five outer folds. Within each training fold, four block folds selected separate ridge penalties for every model and outcome. We recalculated means, scales and nonlinear terms in training, including inner splits. A common baseline contained the initial log T/S, standardized length, weight and head circumference for age, age in days, sex, month represented by sine and cosine, assignment, maternal age and maternal height. The assignment column is constant in each arm-transfer training sample and has zero fitted slope there.

Let O be the mean of the four standardized log urine readings, and G the mean of the three standardized log stool readings. The one-step [simulator](../../../biotwinbench/simulators/telomere_oxidation.py) adds the following term to the baseline regression and re-estimates all coefficients.

```text
load = (O + G)/2 + 0.5 × max(O, 0) × max(G, 0)
predicted change = refitted baseline + b × standardized load
b ≤ 0
```

The sign restriction encodes the hypothesis that higher load can only decrease the predicted change at fixed baseline. The extra product is a working hypothesis about simultaneous elevations. Neither number is a measured damage rate. If the unconstrained estimate of b is positive, the solver refits the remaining coefficients with b fixed to zero.

| Prediction | RMSE, log T/S | Reduction in squared error against baseline |
|---|---:|---:|
| Repeat the first reading | 0.13724 | −18.58% |
| Unpenalized baseline | 0.12627 | −0.39% |
| Ridge baseline | 0.12603 | 0 |
| Baseline and O | 0.12611 | −0.14% |
| Baseline and G | 0.12645 | −0.67% |
| Baseline and both free indices | 0.12737 | −2.15% |
| Baseline and joint load, sign restricted | 0.12605 | −0.04% |
| Baseline and joint load, free sign | 0.12707 | −1.66% |
| Baseline and seven individual markers | 0.12718 | −1.84% |
| Quadratic baseline | 0.13389 | −12.87% |
| Quadratic with all markers | 0.13554 | −15.68% |

The signed gain is 100 × (1 − model squared error / comparison squared error). The joint model beat repeating the first measurement by 15.64%, but the simpler baseline did slightly better. The joint model needed at least 2% improvement against each of four separately fitted controls, with positive lower bounds and successful specificity and sensitivity checks. It failed. The publication directions and prior analyses were known. Local plan hashes check file integrity only.

* **Paired uncertainty.** The joint model gained −0.039% [−0.094, +0.008] against baseline and +1.77% [−0.82, +4.49] against all seven individual markers. The 95% ranges resample 67 blocks 5,000 times with forecasts fixed. They omit training uncertainty. The particularly narrow first interval reflects identical predictions in four folds.
* **Specificity.** With the seven markers exchanged together inside test folds and trial arms, 96.9% of assignments scored as well or better under the one-sided calculation with a plus-one correction. The intended grouping ranked 29th out of 35 four-versus-three splits. These are diagnostics of matched predictions, with no randomization-based causal interpretation.
* **Sensitivity.** The second block split gave zero weight in all folds. After adding two urine sugar readings to both controls and forecasts, the joint model lost 0.13% [−0.28, −0.002]. Training in the control arm and testing in the combined arm across held-out blocks gave +0.18% [−0.62, +1.12]. The reverse gave +1.18% [−2.92, +5.01]. These tests reuse people.
* **Reverse and cross-system checks.** Across changes in three growth and three stool measures, adding the four urine markers to clinical and starting outcome values averaged −0.13% [−1.10, +0.89]. Then adding T/S gave +0.007% [−0.31, +0.30]. The quadratic versions gave −2.26% and −0.61%. The per-outcome comparisons in [results.json](results.json) include failures. We made no multiplicity-adjusted discovery claim.

## How much room is left for a better curve?

[Exploratory plan](CEILING.md) · [Exhaustive search](ceiling.py) · [Extremes check](INFLUENCE.md) · [Separate implementation](audit.py)

After seeing the failure we kept the original out-of-fold baseline forecasts fixed. We asked how much of their residual error a single shared correction could remove. We allowed the correction to have any non-increasing shape and a free intercept. We allowed every weight w between 0 and 1 in each of two families.

```text
score(w) = w O + (1 − w) G + c × max(O, 0) × max(G, 0)
c ∈ {0, 0.5}
```

We rounded the two endpoints of each child's score line to six decimals. Between consecutive line crossings the order is constant, so the optimal decreasing fit has the same error throughout. Tied scores at a crossing require equal fitted values, which can only restrict the fit. The same argument applies at 0 and 1. We therefore need only one ordering per open interval. The upper limits apply to the rounded lines, this residual vector and these two model families. The search does not cover arbitrary nonlinear combinations, alternative baseline refits or other populations.

| Maximum possible error reduction with answers visible | Additive | With product |
|---|---:|---:|
| Order intervals checked | 53,162 | 50,549 |
| Equal weights only | 1.408% | 1.408% |
| Every weight | 2.107% | 2.108% |
| Every weight, after subtracting a common residual mean | 2.105% | 2.106% |
| First and last 5 children grouped separately | 2.095% | 2.101% |
| First and last 24 children grouped separately | 0.862% | 0.862% |
| First and last 47 children grouped separately | 0.432% | 0.432% |
| Opposite sign, no grouping | 2.174% | 1.463% |

Requiring the first and last 24 scores to share a fitted value within each extreme allows arbitrary decreasing steps in the middle. The 0.862% limit therefore also holds if **every** plateau must have at least 24 members. It does not mean that a small group really responds differently. The extra flexibility at the extremes could be fitting noise. In 99 random residual shuffles, even a grid of only 21 weights gave median apparent improvements of 1.88% and 1.69%. That is a flexibility check, with a coarser search and no block adjustment.

The main calculation uses exact rational crossings, integer ordering and isotonic regression. The independent check reconstructs the baseline and two additional forecasts by singular value decomposition, updates ranks by adjacent swaps, and fits the curve using maximal slopes on cumulative sums. Grouping the extremes removes the corresponding inner knots. Both calculations agree on order counts and unrestricted maxima to eight decimal places. They share source extraction and fold allocation.

**What happens with the answers hidden?** We kept equal weights and learned a decreasing correction from inner held-out residuals, interpolating between fitted values. In outer held-out blocks the additive curve gained −0.96% [−3.51, +1.09] and the product curve gained −0.93% [−3.45, +1.11]. We did not use the best hindsight weight as a new prediction.

## Reproduce locally

Use Python 3.14 from the checkout or the extracted bundle root. The first replay checks the published fold totals, model comparison, plan digests, ceiling agreement and standalone demo. Only the second replay checks the full predictions, resampling and two independent sweeps against the source files.

```sh
python -m pip install -r studies/telomere/oxidation/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_oxidation
python -m studies.telomere.oxidation.replay
python -m studies.telomere.oxidation.replay "$HOME/.cache/telobench-oxidation" --download
```

Keep the private cache outside the checkout. Use the public OSF files under their original terms. They include sensitive unrelated survey fields. The [reader](sources.py) verifies the file digests and retains only specified columns for analysis. Keep files local and omit the download flag to replay again offline. The archive contains only code, plans, aggregate results and the demo. The original surveys and publications retain their own terms.
