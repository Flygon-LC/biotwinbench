# External grip follow-up

This unranked check asks whether a grip forecast transfers to older adults undergoing
dental rehabilitation. The public study has a different setting and visit schedule
from the development data. It supplies no untreated comparison or body-composition
measurements. It cannot separate aging from rehabilitation, other changes in health
or measurement error.

## Source and access

Erik Dreyer, [HS_dataset.csv, Figshare, version 1 (2020)](https://doi.org/10.6084/m9.figshare.13368776.v1).
The [National Library of Medicine record](https://datasetcatalog.nlm.nih.gov/dataset?q=0002572293)
lists the license as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)
and describes manual dynamometry at baseline, 15 days after use of removable
partial dentures, and six and 18 months of follow-up.

Download [the original CSV](https://ndownloader.figshare.com/files/25760429)
as `HS_dataset.csv` in a local data directory outside the checkout. Keep the original
line endings. The loader verifies SHA-256
`4b075809759c63de1af54e9ac5a9da1dce3662c2cb8afa41fd7fb1defa88dc59`
before parsing. The repository contains no records from this file.

## Selection and timing

`scripts.visit_external.records(folder)` takes a directory path and reads the
semicolon-delimited file in source order. Each wide row is assumed to represent
one participant. There is no participant key to verify uniqueness independently.
Of 60 nonempty records, five have a period in both follow-up columns.
The remaining 55 have complete histories. The 15 blank rows contribute nothing.
This comparison describes completers only. Reasons for missing visits are unknown.

| Field | Interpretation |
| --- | --- |
| `AGE` | Age in years, assumed to be at baseline. All participants are in their eighties. |
| `BHS` | Grip at baseline |
| `HS6M` | Grip at the six-month forecast origin |
| `HS18M` | Grip 12 months after the forecast origin, reserved for evaluation |

Visit times use the nominal schedule. The file contains no exact visit dates.
The loader leaves grip in the original numeric units. The deposit does not specify
the scale, so calibration in kilograms would require an additional assumption.
The 15-day measurement (`PHS`), unlabeled gender codes, dental classifications,
weight, nutrition fields and final assessments are excluded from the inputs.
