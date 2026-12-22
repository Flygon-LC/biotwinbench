# Can limits on clearance and regeneration explain differences in aging?

**The new mechanisms change simulated recovery substantially. We found no reliable improvement over chronological age in the human measurements.** The original [adult simulator](aging.md) remains the default. Both experimental mechanisms are available separately or together.

```sh
biotwinbench aging --feedback combined --scenario impaired_clearance --injury-organ renal --injury-age 80 --html exports/whole_body_feedback.html
biotwinbench aging --feedback replication --full > replication.json
biotwinbench aging-feedback --html exports/aging_feedback.html > comparison.json
python -m scripts.check_aging_feedback --workers 4 > pairs.json
```

Select `--feedback combined --scenario baseline --html exports/compare.html` to open the two-mechanism run beside the original baseline. Each experimental report includes all four uninjured baseline modes. In the display a zero for a disabled path means the equation is off. For combined perturbations the default peer has the same feedback settings and injury, without the mechanism change.

## What changes inside the simulation

Each of the ten tissues can carry two additional variables. They describe local conditions on a scale from zero to one. The combined simulation integrates 202 coordinates. The five site fractions still sum to one, and a cleared site still requires a separate replacement event to restore function.

* **Immune workload** (`--feedback immune`). Transiently and persistently arrested sites compete for a limited rate of removal. Even after demand falls, previous workload temporarily reduces the immune contribution to clearance. The independent losses continue. The [mouse turnover study by Karin et al.](https://www.nature.com/articles/s41467-019-13192-4) motivates the saturation hypothesis. It does not establish the recovery time or the allocation between the two pools in humans.
* **Replicative stress** (`--feedback replication`). Ordinary turnover and actual replacement drive a local stress state. Autophagy helps it resolve. Stress reduces subsequent replacement, increases DNA and telomere damage, and raises arrest and stem reserve loss rates. Lower replacement can also spare stem reserve, so the net change depends on the tissue. [Research on replication stress and stem cell aging](https://pmc.ncbi.nlm.nih.gov/articles/PMC2505188/) motivates testing such costs. The coefficients and feedback paths are hypotheses.
* **Both mechanisms** (`--feedback combined`). The same local tissue and body equations propagate both processes. The simulator reads each intermediate state during integration. Injuries move sites once and leave the two new indices continuous. The original age-20 state initializes every branch. The new indices begin at zero. The competition term changes clearance immediately, so the immune branches can show an early adjustment from that shared starting state. In a single-mechanism run the other new index stays zero.

The [plan and equations](aging_feedback_plan.md) were recorded before extracting the new blood measurements. We kept those coefficients fixed. The [implementation](../biotwinbench/simulators/tissue_aging.py) feeds the changed rates into the [organ coupler](../biotwinbench/simulators/aging.py). The RNA observation model never feeds back into the dynamics.

## How much does a simulated injury change?

At ages 30 and 80, we separately displaced 15% of functional sites in each system. Each injury has a matched peer with identical feedback settings and no injury. The following are equal-weight means over ten separate simulations at each age. Recovery is the percentage of the initial functional deficit closed at five years. Persistent excess is the injured minus peer difference in persistent site fraction at five years, in percentage points.

| Dynamics | Recovery at 30 | Recovery at 80 | Persistent excess at 30 | Persistent excess at 80 |
|---|---:|---:|---:|---:|
| Original | 94.82% | 88.13% | 0.068 | 0.336 |
| Immune workload | 94.68% | 87.16% | 0.081 | 0.479 |
| Replicative stress | 94.13% | 84.35% | 0.074 | 0.397 |
| Both | 93.97% | 83.20% | 0.089 | 0.587 |

At age 80, the replication branch produced the larger reduction in simulated recovery. The immune branch produced the larger increase in persistent excess. This separates two effects that a single senescence score would conflate. See the [per-system pairs](../evals/aging_feedback_pairs.json) for details. Peak site accounting error was below 5 × 10⁻¹⁵. The age and injury choices are illustrative. No human recovery measurements enter this experiment.

### Does the starting state matter?

We repeated the age-80 kidney injury using seeds 0–4 in both developmental arms, with a fresh uninjured peer for every setting. Relative to the original simulation for the same seed and arm, enabling both mechanisms reduced recovery by **5.12 to 5.72 percentage points** and increased persistent excess by **0.220 to 0.273 percentage points** across all ten comparisons. The replication branch had the larger recovery effect and the immune branch had the larger persistent effect in each comparison. This exploratory check varies initial conditions while keeping all rate coefficients fixed. The ranges describe these runs only.

## Independent blood measurements

We used [two separate NHANES samples](aging_telomeres.md) with 3,310 and 3,930 eligible observations. For each mode we mapped the immune tissue's mean retained telomere index to the observed blood T/S ratio with a fitted intercept and slope. The age control uses the same regression with decade midpoint as its predictor. Each decade contributes equally. These are cross-sectional measurements, with no individual follow-up. The simulation has no explicit mix of blood cell types.

| Fit → test | Original | Immune | Replication | Both | Linear age | Flat |
|---|---:|---:|---:|---:|---:|---:|
| 1999–2000 → 2001–2002 | 0.04347 | 0.04347 | 0.04347 | 0.04347 | 0.04347 | 0.10017 |
| Reverse | 0.04567 | 0.04566 | 0.04579 | 0.04578 | 0.04514 | 0.09185 |
| Fit 20–49 → test 50–79 | 0.01287 | 0.01297 | 0.01637 | 0.01648 | 0.03095 | 0.14224 |
| Reverse, fit 20–49 → test 50–79 | 0.03816 | 0.03810 | 0.03706 | 0.03700 | 0.03013 | 0.22918 |

The primary mean absolute error ties by construction **given the observed sign pattern**. Each regression includes an intercept, so its predictions across the six fitting ages have the same mean as the fitting outcomes. All five regressions undershoot every test decade. Their mean absolute errors therefore equal the gap between survey averages even though the curves differ. Copying the training decade means scores 0.04811 in both directions. In the older-age tests that control would need unavailable older data. The apparent extrapolation gain reverses with the surveys swapped. Each younger fit has just three points for two parameters.

Across the six decades, each simulated retention curve has a Pearson correlation between −0.9989 and −0.9984 with chronological age. Once each curve can shift and rescale, that leaves little difference in shape to test. The combined model has a slightly smaller root mean squared error than age in the primary direction (0.04707 vs 0.04753) and a larger one in reverse (0.04962 vs 0.04896). Changing the error measure does not produce a consistent advantage.

The [full comparison](../evals/aging_feedback.json) includes the retention curves, signed errors, root mean squared errors and fits. The correlations, additional error measures and the [57 survey omissions](../evals/aging_telomere_sensitivity.json) are exploratory. All 57 preserve the primary tie. In the older test the combined model beats the age line in 55 of 57 omissions, falling to 1 of 57 in reverse. These are dependent sensitivity checks. They do not supply confidence intervals.

## Previously seen tissue and organ measurements

The [GTEx readout](aging_rna.md) refits the same half-shared, half-local slope on training donors for each branch. The combined error for CDKN2A was 0.09404 versus 0.09155 with age alone. For CDKN1A it was 0.26553 versus 0.26645. This small advantage reverses when the donor groups swap. The command `aging --feedback combined --rna` uses the combined reference at seed 42 and 12 steps per year for calibration, even when a different seed or arm is requested.

An exploratory repeat of the [staining comparison](aging_markers.md) matched 21 of 21 p16 pairs and 8 of 10 p21 pairs with the combined model. Giving every tissue the **same** age curve, averaged across systems, matched just as many. The age windows differ across tissues, so this cannot verify tissue-specific rates.

Of the [seven organ profiles](aging_organs.md), the combined model reduced error only against the female filtration reference, from 3.40 to 3.00 index points. It increased error on both grip curves, male filtration, pulse wave velocity and both hemoglobin curves. The simulated trajectory is the same for the male and female comparisons. Extra damage may duplicate losses already encoded in the original model. Disentangling these mechanisms needs direct tissue measurements over time, especially of clearance and replacement after injury.
