# How closely do simulated organs follow human age profiles?

The largest discrepancy in direction is hemoglobin. From ages 25–34 to 65–74, the simulated concentration falls 12.1%. The [US survey means](https://www.cdc.gov/nchs/data/series/sr_11/sr11_232.pdf#page=21) fall 3.3% for men and rise 3.0% for women. A constant profile gives smaller errors for both groups.

The table reports mean absolute error in index points for the default unperturbed run, seed 42, original arm, 12 steps per year. A smaller number indicates a closer match on that row. The model has one trajectory per readout, so the male and female rows test the same predictions against separate references.

| Readout | Reference group | Scored ages or bands | Model | Constant | Straight line |
|---|---|---:|---:|---:|---:|
| Grip | Male | 6 | 9.23 | 16.99 | 10.76 |
| Grip | Female | 6 | 7.26 | 15.05 | 8.79 |
| Filtration | Male | 6 | 2.31 | 14.00 | 2.50 |
| Filtration | Female | 6 | 3.40 | 16.84 | 3.20 |
| Pulse wave velocity | All | 12 | 11.12 | 18.29 | 12.48 |
| Hemoglobin | Male | 4 | 4.57 | 1.63 | 5.94 |
| Hemoglobin | Female | 4 | 8.46 | 2.26 | 9.83 |

Pulse wave velocity rises too quickly relative to the age-30 value. At 65, the model reaches 141.43 and the published curve reaches 119.44. The 21.99-point difference partly reflects the low simulated starting level at age 30 (6.47 versus 7.2 m/s). Grip misses the early adult rise. At 20 the model is 5.83 points above its age-30 value while both reference medians are lower at 20. The straight line slightly outperforms the model for the female filtration profile.

## What the errors measure

Divide each series by its own value at age 30 and multiply by 100. For hemoglobin the anchor is the mean for ages 25–34. One control stays at 100. The other draws a straight line from 100 at the anchor to the **simulated** index at the last comparison age, extending the line backwards where needed. All grids have equal spacing. The line checks whether curvature helps given the model's net change. It uses the simulated endpoint and therefore cannot serve as an independent forecast. Neither control takes its slope or level from human measurements.

Signed error equals prediction minus reference. The report displays all errors and excludes the forced zero at the anchor from mean absolute error, mean signed error (bias) and root mean squared error. Each other age or band has equal weight. The scores measure shape only. The two added profiles also include original levels to show what normalization hides.

These are descriptive comparisons against cross-sectional summaries. Different cohorts, selection criteria and measurement protocols can change the shape. Repeated ages from a fitted curve are correlated, and a shared anchor adds dependence. The counts above describe comparison points. They give no basis for significance tests, subject-level uncertainty or a pooled score. We inspected the published targets during development and used none to tune the simulator. These comparisons cannot establish a mechanism or predict an individual's trajectory.

## Does the coupled simulator improve on the earlier body model?

The [paired comparison](../evals/aging_validation.json) gives both engines the same age-20 reserves and a time step of one twelfth of a year. It compares the earlier 22-variable body model under its default aging protocol with the 182-variable coupled model. Each engine uses its own output precision and its own index anchor. The earlier engine rounds measurements to six decimals. The comparison includes all changes to tissue coupling and inflammation together. It cannot isolate which change produced a difference.

For the default run, the earlier engine's mean absolute errors in the table's row order were 10.94, 8.92, 3.59, 2.22, 19.23, 6.86 and 10.75. Coupling reduced the error on six of seven rows. Female filtration worsened from 2.22 to 3.40. A constant value still beat both engines on hemoglobin for both groups. The comparison direction against the earlier engine held for each of five seeds (42, 0, 1, 2, 3) under both developmental arms. The ten paired runs vary initial conditions and reuse the same seven references.

## Sources, transformations and limits

**Pulse wave velocity.** [Daniel Bia and Yanina Zócalo (2021), Tables 2 and 8](https://doi.org/10.3390/jcdd8010003), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected the first 50th-centile column, `cfPWV_Real_SCOR` in m/s, for the authors' combined group every five years from 20 to 80. This is the fitted carotid–femoral curve for the screened reference group in Uruguay (1,289 of 3,619 people). The reference group's median age was 17.6, so older ages have limited representation. The simulator's `cardiovascular.pwv_m_s` describes an aortic proxy. It lacks the measurement path and instrument used in the study. Matching units alone cannot establish agreement between methods.

**Hemoglobin.** [R. Fulwood et al., NCHS, Vital and Health Statistics 11(232), Tables 1 and 2](https://www.cdc.gov/nchs/data/series/sr_11/sr11_232.pdf#page=21), [public domain](https://stacks.cdc.gov/view/cdc/12721). We transcribed the all-races mean column in g/dL separately for males and females. The five complete adult age bands from 25–34 through 65–74 cover 4,889 examined men and 5,457 examined women. The 18–24 band extends below the model's starting age. The US civilian, noninstitutionalized population in NHANES II (1976–80) provides a historical comparison. The model uses an equal-weight average of the ten annual `immune_hematopoietic.hb_g_dl` values in each inclusive band. Its age composition differs from the survey's weighted population and the model lacks sex-specific physiology.

**Grip and filtration.** The evaluator reuses [the audit's age profiles](../biotwinbench/simulators/aging_audit.py) at ten-year intervals from age 20 to 80.

- [Robert M. Dodds et al. (2014), Table 2](https://doi.org/10.1371/journal.pone.0113637), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sex-specific median grip in kg comes from 60,803 observations on 49,964 participants across 12 British studies. Devices and protocols varied. The model reports a single grip estimate.
- [Anthony Fenton et al. (2018), Table 1](https://doi.org/10.1186/s12882-018-1126-8), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Mean measured filtration curves use 2,974 prospective living kidney donors from 18 UK centres. Ages 20 and 30 share the same published 20–34 entry. The score at 20 therefore checks divergence from a flat segment. Their mL/min/1.73 m² and the model's mL/min use different body surface conventions. We compare indices only.

## Reproduce offline

```python
from biotwinbench.simulators import aging, aging_organs

report = aging_organs.compare(aging.simulate())
for name, profile in report["profiles"].items():
    for group, data in profile["strata"].items():
        print(name, group, {k: round(v["mae"], 2) for k, v in data["scores"].items()})
```

The evaluator expects an uninjured baseline with consecutive annual records starting at 20 and reaching at least 80. Later records do not contribute to scores.
