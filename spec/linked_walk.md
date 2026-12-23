# RESILIENT walking and heart rate panel

This retrospective panel asks whether two baseline blood chemistries add to
baseline functional measurements when forecasting changes three months later.
Both measurements come from the same participants at each visit.

## Source and replay

John Dodson and colleagues released the [RESILIENT trial data and data dictionary](https://doi.org/10.5281/zenodo.15784638)
on July 9, 2025 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [trial report](https://doi.org/10.1001/jamanetworkopen.2024.53499) describes
400 randomized adults aged 65 or older following hospitalization for ischemic
heart disease. The public release may have been seen by models before evaluation.

Download `RESILIENT De-identification Data.xlsx` from that record and save it
unchanged as `walk.xlsx` in the local input directory. Its SHA-256 is
`affedaea8fbfbb3fa5b8ad1fc0f752f5137de46dbeb3383b5773e6a21ea67ea2`.
The companion `RESILIENT De-identification Data Dictionary.xlsx` documents
the units and timing. Its SHA-256 is
`2a3509cdc955f5fc78cae5b8d40515837dff4e14e379b4acd754592f6708928e`.

With `openpyxl` installed, call `scripts.build_linked_walk.load(folder)` with
a local directory path. The loader verifies the workbook digest, reads the
first sheet and returns records in memory. Only aggregate moments leave the
local build. Keep the workbook, row identifiers and participant records out
of the repository.

## Cohort and measurements

Match `Baseline` and `3-Month Follow-Up` by `Record ID`. Reject duplicate
records for either event before filtering. Ignore other events. The workbook
contains more screening records than randomized participants.

| Retention rule, applied in order | People |
| --- | ---: |
| Baseline record | 403 |
| Also has a three-month record | 400 |
| Both six-minute distances and both baseline chemistries positive and finite | 354 |
| Both tests marked valid | 346 |
| Both five-minute recovery heart rates positive and finite | 336 |
| All remaining baseline covariates present and valid | 336 |

The retained participants were aged 65–86. The workbook records 89 as female
and 247 as male. The predictor order is fixed.

| Baseline field | Unit or transformation |
| --- | --- |
| Six-minute walk distance | Feet as recorded, even though the article reports meters |
| Recovery heart rate | Beats per minute five minutes after exercise, an absolute rate |
| Age | Years from the numeric age field for participants under 90 |
| Sex | Male 0, female 1 |
| Body mass index | kg/m² |
| Resting heart rate | Beats per minute before exercise |
| End-of-test heart rate | Beats per minute immediately after exercise |
| Additional creatinine | Natural logarithm of the value in mg/dL |
| Additional glucose | Natural logarithm of the value in mg/dL |

The loader returns the follow-up distance and recovery heart rate in that
order. The aggregate builder subtracts each corresponding baseline value to
obtain two changes. The recovery heart rate target is the change between
visits in the rate measured five minutes after exercise. The baseline event
identifies the two laboratory values. It gives no precise time relative to
the walk or fasting status for this analysis.

## Limits

The loader retains positive finite lab values, including creatinine as low
as 0.01 mg/dL and glucose as high as 614 mg/dL. The latter exceeds the
dictionary's 500 mg/dL validation maximum. Neither value was manually
corrected. Within each fold the aggregate builder clips predictors at three
training standard deviations from the training mean, then recomputes the
training center and scale. Outcome changes are standardized without clipping.

The analysis pools trial arms and omits assignment from the predictors.
Recovery conditions, medication, effort and selection for valid repeat tests
can all affect associations. This is a complete-case forecasting comparison
in a post-hospital cohort. It cannot identify treatment effects, biological
aging rates or causal links between chemistry and functional recovery.
