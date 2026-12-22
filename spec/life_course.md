# A paired experiment from early development through aging

[The life-course simulator](../biotwinbench/simulators/virtual_human.py) asks how swapping two inherited markers in a toy model changes later outcomes when both runs share the same starting conditions. Each run passes its computed values to the next stage. The conversion rules are explicit assumptions. **These simulations cannot forecast a person's health or lifespan.**

For a population estimate, use the [release-date-aware forecast](population.md). The paired command below preserves its original scenario outputs, including the older survival adjustment, to keep published comparisons reproducible.

## Run and inspect

```sh
biotwinbench life-course --seed 42
biotwinbench life-course --seed 42 --full
biotwinbench life-course --seed 42 --cohort 8 --supply-scale 0.95 --catchup 0.08 --loss 0.045
biotwinbench life-course --protocol pulmonary_ipf_short_telomere
biotwinbench audit --life-course
```

Seeds must be nonnegative integers. Negative and positive values of the same magnitude generate identical pseudorandom streams and would duplicate pairs. The default adult protocol is `wildtype_human_aging`. Use either `--full` for one complete pair or `--cohort N` for 1–256 pairs. Each pair shares the seed and parameters. A cohort uses consecutive seeds, calculates reciprocal minus original **within each pair**, then reports the minimum, median, maximum and mean of those differences. Seeds vary the synthetic placental inputs. This spread measures sensitivity to those draws. It supplies no population confidence interval.

```python
from biotwinbench.simulators import virtual_human

pair = virtual_human.simulate(seed=42)
for name, arm in pair["arms"].items():
    years = arm["years"]
    print(name, arm["delivery"]["mean_mass"])
    print(years[20]["reserves"], years[20]["applied_reserves"])
    print(years[80]["adult"]["survival"], years[80]["survival_from_birth"])
```

Each arm includes a daily prenatal record and one annual row per age from live birth through 115. Age 20 has both the last childhood state and the first adult observation. The two survival values in the example have different starting ages and different calibration.

## How one stage feeds the next

### Prenatal accounting

The [development engine](../biotwinbench/simulators/development_engine.py) balances initial ATP plus regeneration against final ATP plus use. Final ATP scales placental capacity to `49.53 × ATP / 0.70`. Both arms use the same 17 synthetic cell exposures and weights, the same placental simulation and the same parent-specific marks. These early modules run on local clocks. Daily fetal growth begins separately at day 84 after fertilization.

Let `bᵢ` be the inherited binary marker at parent position `i`, `mᵢ` its retained mark and `S` the syncytial compartment at local time 10. Swapping the markers while keeping the marks in place changes the expression sum `I`. The resulting conductance `G` sets daily inflow `J` on each interval starting on day `d` from 84 through 279.

```text
I = sum_i (0.7 + 0.6 bᵢ) (0.05 + 0.95 mᵢ² / (mᵢ² + 0.5²))
G = (S / 10) (0.55 + 0.45 I) (0.09 + 1.15 ((d − 84) / 196)²)
J = 78.9 × supply_scale / (1/G + 1/1.47 + 1/1.24)
```

The free pool starts at 4, structure at 84 and reserve at 6. At a use rate of 1.25 times the pool per day, 18% of use is spent and the rest adds to structure plus reserve, called mass `M`. The pool, mass and cumulative spending sum to 94 plus cumulative inflow. The daily curve continues under the assumption of remaining undelivered. Its units are substrate equivalents.

The first interval for labor onset ends on day 225. Let `O` denote cumulative onset probability and `B` cumulative delivery probability, both zero before that interval. The delivery lag is one to three days.

```text
B[d] = 0.22 O[d−1] + 0.53 O[d−2] + 0.25 O[d−3]
mean_mass = sum_d (B[d] − B[d−1]) M[d] / B[280]
```

At day 280 the three probabilities are `1 − O[280]` without onset, `O[280] − B[280]` in labor and `B[280]` delivered. Only deliveries through that cutoff contribute to the mean passed to childhood. The model collapses the distribution to one mean per arm. It does not model prenatal mortality or use the delivered fraction as a live-birth probability.

### Childhood and the age-20 handoff

The [childhood module](../biotwinbench/simulators/lifecourse.py) initializes nephron reserve `N = min(1, mean_mass / 3100)` and imprint fraction `p = I / 2`. Each of 92 chromosome ends starts at `kᵢ N + 0.4 p` using the [telomere model's](../biotwinbench/simulators/telomere_engine.py) initial lengths `kᵢ`. Mosaic fraction `m` starts at the [polymerase model's](../biotwinbench/simulators/polymerase_engine.py) escape fraction times `2 − p`. Follicle reserve `F` starts at `0.6 N + 0.4 p`.

For ages 2–20, `H[a]` is the arithmetic mean of the two sex-specific [CDC 2000 reference medians](https://www.cdc.gov/growthcharts/cdc-data-files.htm) in centimeters. It supplies a common growth schedule. The first two annual weights are 1. For ages 2–19, `w[a] = 18 (H[a+1] − H[a]) / (H[20] − H[2])`. The 20 weights sum to 20. With `r` the current fraction of ends shorter than 5 kb, each year uses the previous state to compute

```text
gain = (1 − N) × catchup × w[a]
cost = loss × (1 + 25 gain + r)
N′ = N + gain
endᵢ′ = max(0, endᵢ − cost (1 + 0.05 (i mod 3)))
m′ = m + 0.02 (1 − m) (gain + r)
F′ = F (1 − 0.004 − 0.03 r)
```

The allowed ranges for `supply_scale`, `catchup` and `loss` are [0.85, 1.15], [0, 0.2] and [0, 0.1]. Defaults are 1, 0.08 and 0.045. These are numerical sensitivity controls.

At 20, let `A` be one minus the mean of the five shortest ends divided by 6.5, clipped to [0, 1]. The six entries in `reserves` are nephron reserve `N`, telomere attrition `A`, alveolar cell reserve `1 − 0.65 A`, somatic mutation burden `0.04 + m`, follicle reserve `F` and NAD pool `0.90 + 0.1 p`. The [adult engine](../biotwinbench/simulators/human_body_engine.py) adds each protocol's initial difference from wild type and bounds the resulting state. The actual six inputs appear in `applied_reserves`. The other adult state variables retain their protocol initial conditions.

## Reading the two survival curves

- `adult.survival` is the raw adult model's survival conditional on reaching 20. The `raw_adult_summary` retains native outputs, including the age when any organ reserve first falls below 0.45, capped at the reporting horizon. Population adjustment leaves the organ trajectories, healthspan and cause-specific outputs unchanged.
- `survival_from_birth` takes the [2019 U.S. period life table, Table 1](https://www.cdc.gov/nchs/data/nvsr/nvsr70/nvsr70-19.pdf#page=10) directly through age 20. At ages 21–100 it multiplies the adjusted adult curve by 0.98975, the table's proportion reaching 20. It is `null` after 100 because the source stops there.

For the adjustment, `U` is the default adult curve run without developmental inputs and `T` the 2019 curve conditional on age 20. For each five-year band starting at `b = 20, 25, …, 95`, compute a multiplier on cumulative hazard. Apply these same 16 factors to every raw curve `R` without refitting for an arm or protocol.

```text
k[b] = log(T[b] / T[b+5]) / log(U[b] / U[b+5])
C[20] = 1
C[a+1] = C[a] × (R[a+1] / R[a]) ^ k[b]       for b ≤ a < b+5
```

Zero survival stays zero. By construction, adjusted `U` matches the 2019 table at five-year boundaries. `virtual_human.adjust_survival(rows)` accepts a nonempty annual series starting at 20 with survival 1, and returns the adjusted conditional series through at most age 100.

## What the comparisons show

`virtual_human.validate(seed=42)` compares adult survival against [2023 U.S. period life table, Table 1](https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-06.pdf#page=14) at 80 equally weighted ages from 21 through 100, conditional on age 20. The report returns probability differences. The table below multiplies them by 100.

| Curve | Mean absolute error in percentage points | Largest absolute error in points | Age at largest error |
|---|---:|---:|---:|
| Repeat 2019 table unchanged | 0.474 | 0.894 | 73 |
| Unlinked adult, raw | 8.438 | 30.335 | 94 |
| Unlinked adult, adjusted | 0.407 | 0.876 | 70 |
| Original, raw | 5.957 | 19.850 | 94 |
| Original, adjusted | 2.746 | 10.619 | 87 |
| Reciprocal, raw | 3.860 | 10.517 | 95 |
| Reciprocal, adjusted | 5.484 | 20.135 | 86 |

**Repeating the 2019 table beats both linked scenarios.** The adjustment improves the unlinked and original curves but increases the reciprocal arm's error. The 2023 data do not enter the multipliers. We inspected these public results during development. The two periods come from the same statistical system, the ages on a survival curve are correlated, and neither synthetic scenario represents the population mix. See [adult survival comparison](adult_validation.md) for extraction, attribution and limitations.

The [saved audit](../evals/life_course_comparison.json) also varies the synthetic starting conditions across 32 consecutive seeds, 0 through 31. For the original arm, adjustment reduced error in 32 of 32 runs, with average error falling from 5.97 to 2.73 percentage points. For the reciprocal arm it helped in only 1 of 32 runs, with average error rising from 3.92 to 5.48 points. Neither adjusted arm beat the unchanged table in any run. These are repeated comparisons with the same 2023 population curve. Each arm represents an illustrative scenario rather than a sampled population. The exercise measures sensitivity to assumptions and provides no independent replication.

Two additional comparisons check separate stages.

- **Prenatal shape.** Using [Kiserud et al. (2017), WHO fetal growth charts, Table 11](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002220#pmed.1002220.t011), gestational week `w` maps to day `7w − 14` after fertilization. Divide each modeled mass by its day-266 value and each [published median](../benchmarks/ontogenybench/data/22_who_efw.tsv) by the week-40 value of 3,617 g. Mean absolute differences over weeks 14–39 are 0.01890 original and 0.01830 reciprocal. Normalization removes absolute scale and excludes the shared anchor from scoring. This checks only the shape of an existing public benchmark curve.
- **Stature.** The [growth chart comparison](growth.md) checks 36 age and sex cells against [NHANES 2015–2018, Table 7](https://www.cdc.gov/nchs/data/series/sr_03/sr03-046-508.pdf#page=18). The mean absolute difference is 1.070 cm. This checks reference medians at age-bin midpoints. It cannot establish the accuracy of the childhood reserve equations.

No comparison follows the same people across these stages. The data cannot validate the links between stages, the causal effects of the marker swap or the response to an intervention.
