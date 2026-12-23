# A mechanistic control for two future visits

The [projection script](../scripts/personal_simulator.py) asks how far a shared
synthetic aging curve can predict change after observing a person's first two
visits. The raw projections are also reported separately. The fitted policies can use both projection blocks. The simulator gets
baseline age in addition to the measurements in the trajectory task. Its unadjusted errors
do not affect rankings.

## Forecast rule

Use the [existing aging simulator](../biotwinbench/simulators/aging.py) twice,
once with `original` feedback and once with `combined`. The latter adds immune
workload and replicative stress. Both runs use the uninjured baseline, seed 42,
the original developmental arm and 12 time steps per year from age 20 to 115.
Only the synthetic annual readouts are cached. Report both modes without
selecting one from the outcomes.

Let `a` be `v7age`. In the absence of individual dates, assign ages `a`, `a+4`,
`a+8` and `a+12` to visits 7–10. Interpolate linearly between adjacent birthdays
for fractional ages. For a single readout `S` and observed values `x7` and
`x8` in kg, the projected level at age `t` is

```
forecast(t) = (x7 × S(t) / S(a) + x8 × S(t) / S(a+4)) / 2
```

Each visit independently sets the scale of the same synthetic curve. Equal
weights use both measurements without extrapolating a slope from two noisy
observations. The procedure fits no cohort parameters and uses no later
measurements. Subtract `x8` from each projected level for change over roughly
four and eight years after visit 8.

| Measurement in kg | Simulator readout | Assumption |
|---|---|---|
| Grip strength | `musculoskeletal.grip_strength_kg` | The synthetic strength proxy gives the relative change in measured handgrip. |
| Subtotal lean mass | `musculoskeletal.lean_mass_kg` | The relative change in the skeletal muscle proxy applies to DXA subtotal lean tissue, which also includes other tissues. |
| Subtotal fat mass | `metabolic_hepatic.visceral_adiposity` | Relative change in a dimensionless visceral fat burden applies to subtotal DXA fat. This is an indirect proxy that cannot represent redistribution between fat depots. |

The engine uses one curve across sexes. The local join retains the unmodified
`sex` field for subgroup checks, and changing it alone leaves both forecasts
unchanged. People of the same age have the same underlying relative dynamics.
Only their measurement scales differ. Even a good prediction would leave the
underlying mechanisms unverified.

## Local replay

Use the [physical panel builder and split](v3_physical.md) unchanged. The
selection requires complete measurements through visit 10, so conclusions
apply only to selected returnees. Use the designated split only after freezing
the rules for evaluation. For a local workbook folder `folder`, a trajectory
pseudonym `key` and its four visits `visits`, call

```python
from scripts import personal_simulator as sim

demographics = sim.baseline(folder)  # Once per workbook
first, second = visits[:2]
projections = {
    mode: sim.predict(first, second, *demographics[key], mode)
    for mode in sim.MODES
}
```

Each result holds two triples in visit order, with grip, subtotal lean and
subtotal fat in kg. Keep all participant information, local keys and individual
forecasts in memory. Share only aggregates. The synthetic tests require no
workbook and run with `python -m unittest discover -s tests -p test_personal_simulator.py`.

Source credit for derived summaries goes to Arindam RoyChoudhury (2019),
[Rancho Bernardo Study dataset, version 4](https://doi.org/10.17632/pfxd9j49xg.4),
Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The adaptation uses the selected trajectory panel, converts DXA grams to kg
and joins baseline age and sex locally.
