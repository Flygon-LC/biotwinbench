# Physical measurements in BioTwinBench 3

The [builder](../scripts/build_v3_physical.py) follows people across visits within each study. Every person contributes to only one of the four groups below. Each visit contains measurements in the order shown.

| Task | Development | Test | Measurements per visit |
|---|---|---|---|
| Trajectory | 160 Rancho Bernardo participants | 161 other Rancho Bernardo participants | Grip strength (kg), subtotal lean mass (kg), subtotal fat mass (kg) |
| Mobility | 124 Kosovo participants | 328 Rancho Bernardo participants | Grip strength (kg), natural log of Timed Up and Go duration in seconds |

## Sources and credit

Both workbooks are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep these credits and links with derived results. This adaptation selects participants, visits and variables, converts mass units, takes logarithms of times and assigns groups.

- Arindam RoyChoudhury (2019), [A Dataset on Body Composition, Strength and Performance in Older Adults, Created from Rancho Bernardo Study](https://data.mendeley.com/datasets/pfxd9j49xg/4), Mendeley Data, version 4. The [data article by RoyChoudhury and Xu](https://doi.org/10.1016/j.dib.2019.105103) describes the measurements. The California cohort includes 1,466 people aged 60–97 at visit 7. Clinic visits 7–10 span approximately 12 years. Individual visit dates are unavailable in this workbook.
- Ermira Krasniqi, Arben Boshnjaku and Barbara Wessner (2024), [Raw Data on Genetic Variants and Muscular Fitness in a Follow-Up Study of Middle-Aged and Older Adults](https://data.mendeley.com/datasets/jcfjfh8ybk/1), Mendeley Data, version 1. [Krasniqi et al.](https://doi.org/10.3389/fpubh.2025.1476492) describe 138 community-dwelling adults aged 40 or older from the Prishtina region of Kosovo. Follow-up averaged 2.7 years.

## Trajectory

Require finite, strictly positive values of all three measurements at each of visits 7, 8, 9 and 10. At visit N, read `vNgrip` in kg and `stleanVN` in grams. The subtotal fat columns in chronological order are `V7ST_FAT`, `V8ST_FAT`, `V9SBFAT` and `V10ST_FAT`. Divide both DXA mass readings by 1,000 to convert grams to kg. These are subtotals. The workbook also contains total fat and appendicular measures, which this task omits.

The gram scale is consistent with the workbook's component sums and ratios. At visits 8–10, subtotal fat minus appendicular fat matches 1,000 times the trunk fat column within 1 g for 1,873 of 1,884 scans. The supplied log₂ lean-to-fat ratio agrees with the two subtotal columns. The builder keeps positive source values without using the component checks to correct or exclude scans.

For each of the 321 qualifying people, compute SHA-256 of the UTF-8 string `v3|` followed by the decimal `SubjNo`. Sort the hexadecimal digests in ascending order. The first half, rounded down, forms the development group. The remaining participants form the test group.

## Mobility

In Kosovo, use the [linked mobility panel](linked_sources.md#mobility) unchanged for eligibility. Of 138 records with a study code, 136 have positive results for all four physical tests at both visits. The earlier panel's additional completeness checks on baseline information and five genotype codes leave 124 people. Retain only grip and Timed Up and Go at baseline and follow-up. Neither task returns demographics, BMI or genetic variables.

In Rancho Bernardo, require positive, finite `v8grip`, `v8up_go_av`, `v9grip` and `v9up_go_av`. Of 647 eligible people, 319 already belong to one of the trajectory groups. Excluding them leaves 328 for the mobility test. This exclusion depends on availability of measurements through visit 10, so the test group is a selected subset of returnees.

For both studies, take the natural logarithm of each recorded time in seconds. Lower values mean faster performance. Follow-up in California was roughly four years, longer than in Kosovo. The Kosovo team used the best of two dominant-hand grip trials. The California team averaged the best result for each hand and averaged two Timed Up and Go trials over a 3 m course. Differences in measurement protocol, follow-up and population can all affect transfer. The split cannot isolate their effects or establish a common rate of aging.

## Rebuild locally

Run from the repository root with Python 3.11 or newer, curl and unzip. The [loader](../scripts/build_linked_sources.py) checks for duplicate study identifiers. The builder verifies SHA-256 on the extracted workbooks before reading either one. Keep participant rows and pseudonymous keys local. The verification below prints only counts.

```sh
set -eu
inputs=$(mktemp -d)
curl -fsSL https://data.mendeley.com/public-api/zip/pfxd9j49xg/download/4 -o "$inputs/rancho.zip"
curl -fsSL https://data.mendeley.com/public-api/zip/jcfjfh8ybk/download/1 -o "$inputs/kosovo.zip"
unzip -p "$inputs/rancho.zip" '*/DIB4.xlsx' > "$inputs/DIB4.xlsx"
unzip -p "$inputs/kosovo.zip" '*/2024-06-27_Raw data longitudinal study.xlsx' > "$inputs/jcfjfh8ybk0.xlsx"
python3 -m venv "$inputs/.venv"
"$inputs/.venv/bin/python" -m pip install openpyxl==3.1.5
"$inputs/.venv/bin/python" -B - "$inputs" <<'PY'
import sys
from pathlib import Path
from scripts.build_v3_physical import build

panels = build(Path(sys.argv[1]))
print({name: (len(dev), len(test)) for name, (dev, test) in panels.items()})
PY
```
