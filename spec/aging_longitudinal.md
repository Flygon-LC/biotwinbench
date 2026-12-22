# How quickly do muscle and liver recover?

**The simulator misses much of the early recovery.** After bed rest and two weeks of retraining, older controls regained 64.0% of the lost quadriceps volume on the study's group means. Our combined model closed 2.6% of the corresponding functional-site deficit. In a liver donor series, the day-11 CT ratios imply 40.6% recovery of the deficit. The combined model gave 2.7%. These are different physical quantities. This comparison tests whether a simple translation between them is useful.

The [analysis plan](aging_longitudinal_plan.md) records our choices after seeing published summaries and before calculating the model comparisons. This is retrospective. We kept the [chronic equations](aging_feedback.md), parameters and developmental draw fixed. The [measurements](../biotwinbench/simulators/aging_series.py), [calculation](../biotwinbench/simulators/aging_longitudinal.py) and [results](../evals/aging_longitudinal.json) are included. The comparison uses published group statistics only.

## Run the report

```sh
biotwinbench aging-longitudinal --html exports/aging_longitudinal.html > visits.json
```

Open the HTML offline to switch series, see how the initial injury is represented and inspect simulated entry into arrest, removal and replacement. The command also works without the HTML option. The [model leaderboard](aging_recovery_v3.md) has a separate question, how well agents predict **synthetic** recovery after five years.

## A common denominator

Call the pre-event value B, the value at the start of recovery P and a later value V. We report 100 × (V − P) / (B − P). With published mean changes from baseline, use those changes for P and V and set B to zero in this expression. A negative result means further loss. Ratios of summary values differ from averages of individual recovery percentages. Small initial losses, measurement noise and different participants at successive visits can strongly affect the result.

For the model, start on the nearest integer birthday at the group's mean age. Use seed 42 and the original developmental arm. In the challenged copy displace the observed fractional deficit of functional sites. Use 70% stressed and 30% vacant for disuse, and 100% vacant for removed tissue. Compute the remaining deficit against an uninjured copy at the same time. Both copies advance together on the same daily grid after initialization at 12 steps per year. One year is 365.25 days. Report 100 times one minus the remaining gap divided by its initial size.

The two models use the original and combined feedback settings. The mapping omits the effects of bed rest, retraining, altered load, surgery and changes in cell size. It also treats the initial loss as known. The model does not infer that loss. Swapping the injury allocations gave only 1.84% recovery for the older MRI control and 2.51% for the early donor CT in the combined model. Doubling the steps per day shifted every recovery estimate by less than 0.000001 points. Time resolution and the choice between these two allocations cannot explain the gap.

We also repeated the two early volume comparisons after seeing the results, with seeds 0–9 and both developmental arms. Across these 20 starts with the original allocations, combined recovery ranged from 2.54% to 2.64% for older MRI controls and from 2.62% to 2.72% for day-11 CT. Neither simulation mode reached 3% in either comparison. This probes sensitivity to initialization within the model. It does not quantify uncertainty in the human measurements.

## What the studies measured

- [Rejc et al., Tables 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5813607/#tjp12761-tbl-0002) measured quadriceps volume by MRI in 23 men at the start of bed rest, at the end of 14 days and after 14 days of supervised retraining. The younger group (7) closed 71.9% of the gap. The older control group (8) closed 64.0%, and the additional cognitive training and whey group (8) closed 61.7%. The young loss was uncertain (P = 0.052). The group-by-time interaction (P = 0.981) gives no basis for inferring an age effect from this ordering.
- [Skiles et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13082186/) report type I and IIA fibre area in [supplementary Table A3](https://pmc-oa-opendata.s3.amazonaws.com/PMC13082186.1/TJP-604-3379-s001.docx) before and after 14 days of immobilization and after 2 and 7 days of walking recovery. Each age group enrolled 18. One younger biopsy is missing on day 2 and one older biopsy on day 7. Exact fibre-specific visit counts are unclear. We use the published mean changes. For young type I at day 2 those give −5.9% versus +24.4% from the visit means. For older type I at day 7 the values are 16.5% and 32.1%. Change standard deviations are large relative to mean losses. Treat individual reversals cautiously.
- [Everson et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3600052/#T2) report CT volumes relative to each donor's pre-donation volume. The full group of 12 averaged age 38. The estimated remnant and follow-up means were 0.31, 0.59, 0.78 and 0.84 (10, 8, 10 and 10 donors). Follow-up times averaged 11 ± 3, 91 ± 9 and 185 ± 17 days. The remnant was estimated from pre-donation scans. Using the raw group mL means instead gives 34.6% at day 11. The exponential comparison depends on this choice.
- [Pomfret et al., Methods and Table 3](https://www.hods.org/pdf/content/Liver%20Regneration%20and%20Surgical%20Outcomes.pdf#page=3) provide an independent donor series. We used each sex's reported percentages of original volume at days 0, 7, 30, 90, 180 and 365. The remnant subtracts graft weight from estimated total volume. We used the cohort age of 36 (51 donors) for both groups. Although the text describes 43 complete cases, the table gives female counts of 16, 16, 15, 14, 15 and 11, and male counts of 27, 27, 27, 23, 22 and 18. We preserve these changing denominators. The simulator has no sex-specific setting here. Its two estimates differ through initial deficit size.

## How much does the model miss?

For each tissue we fixed a simple comparison curve, 100 × (1 − exp(−days/τ)). The young MRI visit fixes τ at 11.03 days and the first Everson CT visit fixes it at 21.13 days. We excluded those two visits from **every** error calculation. The other comparisons assume immediate complete recovery or no recovery. All 24 visits remain visible.

Mean absolute errors below are in points of initial deficit closed. The final column converts the combined error back to percentage points of the original baseline by multiplying each absolute error by the series' initial fractional loss before averaging. Each follow-up contributes equally within a row. The two Rejc follow-ups stay separate. Visits and fibre types from the same people are correlated.

| Measurements | Visits scored | Original | Combined | No recovery | Full | Exponential | Combined, baseline pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rejc older controls | 1 | 61.34 | 61.41 | 64.03 | 35.97 | 7.87 | 5.13 |
| Rejc extra intervention | 1 | 59.00 | 59.07 | 61.70 | 38.30 | 10.20 | 4.89 |
| Skiles fibres | 8 | 27.86 | 27.86 | 28.23 | 85.17 | 29.05 | 2.87 |
| Everson later CT | 2 | 42.30 | 45.46 | 72.46 | 27.54 | 26.85 | 31.37 |
| Pomfret CT | 10 | 21.42 | 23.15 | 47.15 | 52.85 | 33.36 | 11.69 |

The exponential overshoots later liver recovery. On the independent Pomfret series each simulator has smaller mean error than the exponential, despite missing the rapid initial gain. On Skiles both simulators perform close to assuming no recovery. These results show a mismatch in timing in the MRI and CT comparisons. Three of eight fibre-area changes went in the opposite direction to the predicted increase. They cannot distinguish a missing acute repair process from a poor mapping between structural measurements and functional sites.

## Senescence and the limits of marker data

[Skiles Fig. 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC13082186/#tjp70466-fig-0005) reports a greater increase from pre-immobilization in SA-β-Gal-positive cell density in older muscle on recovery days 2 and 7. This is a direction check only. Marker density per area and arrested sites per 100 model sites have different units. The CD11b-positive, p21-positive macrophage subset has no counterpart in this model.

In the combined simulation with the type I loss applied at onset, the older-minus-younger changes were +0.039 and +0.051 sites per 100. Both directions persist with equal 10% losses, a pulse on day 14, or the original equations. All settings cover the same 16 and 21 days. **Even uninjured aging gives both directions** (+0.0031 and +0.0040 in a post hoc combined control). Repeating the sign across these settings gives little evidence for the injury mechanism.

At each integration stage we separately accumulate entry to arrest, removal from transient and persistent states, and replacement into vacant sites. Transition between arrested states cancels. Entry minus removal matches the change in their sum to within 1e-10 points. Replacement can also fill vacancies from other losses. A net change of one could equally reflect two entries and one removal, or four entries and three removals. The model calculates these gross flows. The human measurements cannot determine a clearance rate.

Three additional observations are displayed without scores.

- [Chia et al., Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8135007/) measured wounded skin in 12 younger and 12 older adults at varying biopsy intervals. The within-younger rise in p21 and lack of significant p16 induction cannot establish a difference between ages.
- [Justice et al., Fig. 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6001887/) found lower thigh adipose p16 positivity in six of eight pairs after five months. The model lacks a separate adipose compartment.
- [Rodrigo-Torres et al., Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12331437/) studied liver biopsies during disease resolution across two trial arms. RNA changes over 28 days in 27 pairs did not translate into a clear p21 staining change in the 12 pairs assessed. These samples cannot stand in for liver donation.

No individual outcomes, intervention benefits or human rates of senescent cell removal are inferred.

## Repeating the initialization check

This optional check reports the first visit in the two volume series on 20 alternative starting states. The main report always uses the planned seed and arm.

```python
from itertools import product
from biotwinbench.simulators import aging_longitudinal as study

series = {s.id: s for s in study.SERIES}
controls = study._controls(series)
scores = {k: [] for k in ("older_mri", "donors_ct")}
for seed, arm in product(range(10), ("original", "reciprocal")):
    states = {
        m: study._birthdays(m, {38, 60}, seed=seed, arm=arm)
        for m in study.MODES
    }
    for name in scores:
        s = series[name]
        row = study._recovery(s, states, controls[s.tissue], 1)
        scores[name].append(row["points"][0]["predictions"])
for name, rows in scores.items():
    for mode in study.MODES:
        values = [p[mode] for p in rows]
        print(name, mode, min(values), max(values))
```
