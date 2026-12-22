# Separating muscle size from strength during recovery

The [earlier longitudinal check](aging_longitudinal.md) mapped loss of muscle volume directly to a loss of functional tissue sites. Here we ask whether an additional response over days helps predict **both size and strength** after disuse. The [acute model](../biotwinbench/simulators/aging_muscle.py) reads the existing whole-body state. It leaves the [chronic equations](aging_feedback.md) and the underlying trajectory intact.

## Run a conditional prediction

The example below starts a synthetic group at 90% of its pre-disuse size and 79% of its pre-disuse strength. Each endpoint has its own baseline of 100.

```python
from biotwinbench.simulators import aging_muscle as muscle

case = dict(age=45, size0=90, force0=79, days=[7, 14, 120],
            measure="volume", mode="usual")
print(muscle.controls(case)["fast"][14])
print(muscle.simulate(case)["trajectory"][14])
print(muscle.simulate(case, coupled=False)["trajectory"][14])
```

Use an integer age from 20 through 114, endpoint indices from 1 through 200, and a list of increasing follow-up days from 1 through 120. Day zero means the start of recovery. The model takes the initial loss as given. It makes no prediction of the preceding loss during disuse.

The labels `volume`, `area` and `lean` distinguish muscle volume, cross-sectional area and regional lean mass. The labels `usual`, `resistance` and `aerobic` describe the recovery setting. These six controls use common rates across labels. They test how well the same equations transfer across settings. Lean mass includes other tissues, and force and torque depend on the test apparatus. Indexing does not remove those differences.

## Development data

[Rejc et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5813607/) report measurements before bed rest, after 14 days of bed rest, and after a further 14 days of supervised retraining. Table 2 provides the right quadriceps MRI volumes. [Figure 2A](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/3caf/5813607/9a6c7e3edd45/TJP-596-647-g003.jpg) provides maximal voluntary isometric knee-extension force. Table 3 describes a separate explosive effort.

| Development stratum | Men | MRI volume, cm³ | Approximate force, N |
|---|---:|---|---|
| Younger, model age 23 | 7 | 1988, 1867, 1954 | 681, 614, 665 |
| Older, model age 60 | 16 | 1682.5, 1542.5, 1630.5 | 545.5, 476, 548.5 |

For the force estimates, the 300 and 800 N ticks lie near image rows 270.5 and 26.5. Each pixel represents about 2 N. Reading the marker centres at the three visits gives approximately 564, 507, 581 N for filled circles and 527, 445, 516 N for diamonds. The two older groups' percentage losses in the text appear reversed relative to the symbol key. We average both groups of eight before normalizing either endpoint. This includes a group that also received cognitive training and whey. No arm effect can be inferred from the pooled data. The open circles represent the younger group.

All three fitted quantities use these two strata only. They describe ratios of group means. One follow-up per stratum and uncertainty in the plotted force make the fitted timescales tentative. This is a retrospective comparison. External studies were already visible during design, so the control model has no claim to prospective blinding.

## Two timescales

For each endpoint, divide its end-of-disuse value and follow-up by its pre-disuse value to obtain ratios `p` and `v`. Fit one exponential rate per endpoint by pooling deficits across the two strata.

```text
k = −log( sum(1 − v) / sum(1 − p) ) / 14
```

This gives 0.07850 per day for size and 0.18068 per day for strength. The simple exponential control multiplies each initial deficit by its own `exp(−k × days)`.

The fast model starts at size ratio `s₀ = size0/100` and quality ratio `q₀ = (force0/100)/s₀`. Quality summarizes strength per unit size relative to baseline. It combines activation, contractile properties and measurement effects. The measurements cannot isolate any one of these.

```text
ds/du = k_size × (1 − s)
dq/du = k_strength × (1 − q) + gain × max(0, ds/du)
strength ratio = s × q
```

The second equation tests whether a temporary increase in quality during regrowth can describe a return of strength beyond baseline. The size equation itself cannot overshoot. We solve both equations analytically. Since predicted strength is linear in gain, we take the pooled day-14 strength residual at gain zero and divide it by the change in pooled strength from gain zero to gain one. This yields a gain of 1.34707 at 14 unscaled days. An individual stratum can still miss by several points.

The clock `u` advances with the musculoskeletal tissue environment. We divide stem reserve times matrix integrity by one plus the inflammatory signal, then normalize by the mean pre-disuse value at ages 23 and 60 (0.80633). The signal combines 62% local secretory activity and 38% circulating inflammation, as in the chronic model. Each day uses the mean clock rate at its two ends. This scaling is a hypothesis. The `coupled=False` ablation uses calendar days with no change in the chronic trajectories or fitted constants.

## Controls and checks

| Key | Size | Strength |
|---|---|---|
| `persistence` | Carry day zero forward | Carry day zero forward |
| `return` | Immediate return to 100 | Immediate return to 100 |
| `exponential` | Exponential | Separate exponential |
| `frozen` | Slow functional-site recovery | Same fraction of initial deficit closed |
| `size_only` | Fast size equation | Frozen strength |
| `fast` | Fast size equation | Size times quality |

The slow control pairs a challenged and unchallenged copy of the combined feedback model with seed 42 and the original developmental arm. It initializes the musculoskeletal challenge using the fractional size deficit, divided between stressed sites (70%) and vacancies (30%). It multiplies each observed deficit by the remaining functional-site gap relative to the initial gap. A fractional size deficit below 1e−8, including an initial excess, gives no injury and no closure signal. This avoids magnifying floating-point noise. The frozen control then preserves both starting values.

The fast states have no effect on conserved site counts. The daily output includes functional fractions and cumulative arrest, removal and replacement for each copy. The [tests](../tests/test_aging_muscle.py) compare both copies with a separate integration without the ledger, check site accounting and halve the chronic step size. The clock always samples the daily endpoints. Numerical agreement checks the implementation only. Evidence for a better biological model requires independent size and strength predictions that outperform simple controls.
