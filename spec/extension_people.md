# Forecasting the next physical assessment

The [loader](../scripts/extension_people.py) uses two consecutive visits to forecast the third. It keeps the original [Trajectory split and measurement definitions](v3_physical.md#trajectory). The 160 development and 161 repeat participants had complete visits 7–10. Here their target is visit 9. Visit 10 determines eligibility only.

A further 224 people had exactly three consecutive complete visits. They are disjoint from all 321 Trajectory participants. Each contributes once. The split includes only returnees with positive, finite grip and both DXA measurements at every required visit. Missing visits can reflect illness, death or missed assessments. The results describe these selected returnees in one California cohort.

| Inputs | Target | Additional participants | Also in the earlier Mobility test |
|---|---|---:|---:|
| Visits 7 and 8 | Visit 9 | 216 | 213 |
| Visits 8 and 9 | Visit 10 | 8 | 8 |

Of the 224, **221 appeared in Mobility**. That test used visit 9 grip as an outcome. Here the same grip measurement is an outcome for 213 people and an input for eight. Mobility omitted DXA measurements. This is a retrospective extension within the same cohort, with only three participants outside both earlier panels.

## Source and timing

Use Arindam RoyChoudhury's [Rancho Bernardo dataset, version 4](https://data.mendeley.com/datasets/pfxd9j49xg/4) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Follow the [workbook instructions](v3_physical.md#rebuild-locally) for `DIB4.xlsx` only. Call `scripts.extension_people.panels(folder)` on the directory containing that file. Keep records in memory locally. This adaptation selects visit windows, preserves grip in kg and converts subtotal lean and fat mass from grams to kg. The [data article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6997633/) describes these measurements. The original sex codes 1 and 2 have counts of 588 and 878 across the workbook, consistent with men and women respectively in the [associated analysis](https://doi.org/10.1016/j.mad.2019.111130). The labels are inferred from those counts.

The workbook gives age at visit 7 only. We add four years for the eight people starting at visit 8, using the deposit's nominal spacing. [Clinic waves](https://pmc.ncbi.nlm.nih.gov/articles/PMC4419462/) spanned 1992–96, 1997–99, 1999–2002 and 2003–06. Visits 8 and 9 averaged [2.5 years apart in a related sample](https://pmc.ncbi.nlm.nih.gov/articles/PMC2665924/). Individual dates are unavailable here. Interpret a forecast as a next-visit estimate. The data cannot establish accuracy at exactly four years.
