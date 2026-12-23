# External check of grip change across exercise studies

Can a forecast fitted to women in a 12-week resistance training study predict
individual changes in grip in a different population over 24 weeks? This is a
retrospective check on public data. Source review included descriptive
aggregates before the scoring rules were fixed. The data were never sealed.

## Rules fixed before scoring

Fit the age and baseline grip model on the 30 age-eligible placebo participants
in the Liu and Chen workbook. Lock the fit, including any input scaling. Apply
it unchanged to all 72 paired Printes records, pooling the three groups. Feed
only baseline age and grip to the model. Use follow-up grip solely to compute
the observed change, `HGS2 - HGS1`. Do not use group, adherence, other tests or
any Printes values to train, select or recalibrate the model. Compare changes
on the recorded scales without doubling a 12-week prediction or annualizing it.

| Study | Population and protocol | Grip measurement |
|---|---|---|
| [Liu et al., Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12384908/) | Women aged 60–75 with sarcopenia. The placebo arm also trained with elastic bands three times a week for 12 weeks. | Seated, dominant hand, mean of three readings on a hydraulic Jamar dynamometer with 15 seconds between efforts. The workbook labels grip in kg. |
| [Printes et al., Methods and Results](https://cdn.publisher.gn1.link/ggaging.com/pdf/v18e0000210.pdf) | Physically independent older women and men in Brazil. The active groups did orienteering or hiking twice a week for 24 weeks. Controls continued usual activities. | Seated, dominant hand, mean of three readings on a digital Jamar Plus dynamometer with 6 seconds between efforts. Grip is in kilogram-force (kgf). |

The comparison assumes that a unit on the training dynamometer's kg scale
corresponds numerically to one kgf. Device, testing procedure, population,
exercise and time all change together. A prediction error cannot isolate the
effect of any of these changes.

The Liu and Chen deposit describes 70 randomized women, its workbook contains
61 complete records, and the related paper reports 60 randomized. Applying
the stated age range leaves 30 placebo records. The Printes study enrolled
96 people. The workbook contains 72 pairs across groups of 24, 22 and 26,
while the paper reports groups of 24, 23 and 25. Preserve the workbook rows
without reassigning arms. Results apply only to participants with recorded
follow-up. Pooled errors cannot establish a treatment effect or a person's
response under another assignment.

## Local reproduction

Run from the repository root with Python 3.11 or newer. Install
`openpyxl==3.1.5` in the analysis environment. This session downloads the
[version 1 archive](https://data.mendeley.com/public-api/zip/y4hh6s84g2/download/1)
into a private temporary directory and checks the extracted workbook.

```sh
folder="$(mktemp -d)"
curl --fail --location --silent --show-error \
  https://data.mendeley.com/public-api/zip/y4hh6s84g2/download/1 \
  --output "$folder/printes.zip"
unzip -p "$folder/printes.zip" '*/Research Data.xlsx' > "$folder/external.xlsx"
python3 - "$folder" <<'PY'
import sys
from pathlib import Path
from scripts.personal_external import load

pairs = load(Path(sys.argv[1]))
assert len(pairs) == 72
PY
```

The [loader](../scripts/personal_external.py) requires SHA-256
`97b570acc53f03142e84d0cd421d48958d9dac6f044fac365f1c75680f3abe32`
for the unmodified XLSX file. It checks the `Data` sheet headers, skips
only empty rows, requires unique positive integer IDs and parses decimal
commas in both grip columns. Age must be 60–120 years and both grip values
must be positive and at most 100 kgf. These are input checks. An invalid
record stops the import. The return value contains only `(age, HGS1, HGS2)`
in workbook order. Keep records, identifiers and forecasts local and share
only aggregate results. Run the synthetic tests without study files using
`python3 -m unittest discover -s tests -p test_personal_external.py`.

## Data credits

- Clarissa Printes, Tatiana Irigaray, José Otávio Dornelles and Rafael Baptista
  (2024), [orienteering and hiking trial, Mendeley Data, version 1](https://doi.org/10.17632/y4hh6s84g2.1).
  This adaptation selects three columns, parses the decimal text and pools groups.
- Xu Liu and Bo Chen (2024), [vitamins C and E and resistance training trial, Mendeley Data, version 1](https://doi.org/10.17632/zwmhyt6vd2.1).
  This comparison uses the age-eligible placebo group and computes within-person changes.

Both deposits use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Retain attribution, the license link and a description of changes when
sharing derived material.
