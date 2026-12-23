# Linked follow-up cohorts

Each panel links predictors to a later observation on the same participant. The four studies are independent. A row in one study has no counterpart in another. A model can test whether the additional measurements improve prediction within a study. These comparisons cannot establish causal effects or show that one participant's organs age together.

The [loader](../scripts/build_linked_sources.py) reads version 1 of four public Mendeley Data releases, retrieved 2026-12-23. All four list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adaptations select variables, join records within studies, filter for completeness, encode categories and take the natural logarithms indicated below. Retain the source credits and links with derived results.

| Study and source credit | Released | Source participants | Eligible with outcome | Complete panel |
|---|---|---:|---:|---:|
| [Muscular fitness and genetic variants](https://data.mendeley.com/datasets/jcfjfh8ybk/1), Ermira Krasniqi, Arben Boshnjaku and Barbara Wessner | 2024-08-05 | 138 | 136 | 124 |
| [Serum glypican-4 and future kidney function](https://data.mendeley.com/datasets/nx94z23388/1), Axel Muendlein, Eva Maria Brandtner, Andreas Leiherer, Kathrin Geiger, Christine Heinzle, Stella Gaenger, Peter Fraunberger, Dominik Haider, Christoph Saely and Heinz Drexel | 2022-02-11 | 456 | 456 | 456 |
| [Kidney allograft recipients](https://data.mendeley.com/datasets/3vdszzmz2n/1), Chukwuma Austin Chukwu | 2025-10-06 | 436 | 374 | 360 |
| [Cellular circadian period and brain aging](https://data.mendeley.com/datasets/p34n2kfwxx/1), Hyun Woong Roh, Sang Joon Son and Eun Young Kim | 2025-09-17 | 135 | 119 | 112 |

Eligibility requires the indicated follow-up and any corresponding baseline tests. A complete panel also requires all clinical and additional predictors. The same people enter both feature comparisons. Results condition on returning for follow-up and having measurements available. They can underrepresent loss to follow-up, clinical deterioration or missing samples. The datasets and outcomes are public, so a retrospective split cannot guarantee unseen examples.

## Mobility

The Kosovo cohort has baseline and follow-up tests about 2.7 years apart. Use the populated `Study code` rows and skip the workbook's units row. Require positive results on all four tests at both visits. One follow-up chair test is blank and one walk has the sentinel −999.

- Clinical predictors in order are handgrip strength in kg, 30-second chair stands in repetitions, timed up-and-go in seconds, six-minute walk distance in metres, baseline age in years, the source gender code (1 female, 2 male) and BMI in kg/m².
- Additional predictors are the five supplied genotype codes for rs7975232, rs2228570, rs731236, rs4588 and rs2282679, in that order. Each must equal 1, 2 or 3. The codes follow the workbook's allele order. They carry no assumed direction of risk. Genotypes are treated as fixed information. The deposit does not establish when those results became available.
- Targets are the same four tests in order at follow-up. Lower times indicate faster mobility. The deposit reports vitamin D only at follow-up, so the loader excludes it.

## Kidney

Each `PAT_ID` belongs to a participant referred for elective coronary angiography. Investigators reassessed kidney function after a mean of 3.5 years. Individual intervals are unavailable.

- Clinical predictors are baseline estimated glomerular filtration rate (eGFR), ln of urinary albumin-to-creatinine ratio (ACR in mg/g), age in years, sex (0 male, 1 female) and BMI in kg/m².
- The additional predictor is ln of raw serum glypican-4 in ng/mL. The workbook's standardized log value is unused.
- Targets are follow-up eGFR and ln of follow-up ACR. Both eGFR measurements retain their original scale in mL/min/1.73 m².

## Graft

The prediction point for each `studyno` is three months after a kidney transplant. Of 374 recipients with both eGFR measurements, 14 lack complete donor or recipient serology.

- Clinical predictors are month-three eGFR, age at transplant in years and sex (0 male, 1 female).
- Additional predictors are the total mismatch count (`totalmm`), panel-reactive antibody value (`pra` on its original scale), donor CMV serostatus and recipient CMV serostatus. For each status, 1 means positive and 0 means negative. Unknown values exclude the record.
- The target is month-twelve eGFR, nine months after the prediction point. The loader omits later treatment, infection, rejection and survival variables. The retrospective treatment groups do not provide a randomized comparison.

## Cognition

The deposit asks for research use only and citation of both the dataset above and [Roh et al., PNAS 123, e2527236123 (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12974411/). The paper reports that the clinical examination, blood collection and cognitive testing occurred within four weeks of the baseline biopsy. The first two workbooks therefore represent a baseline window that can span several weeks.

Match on `subject_id` across workbooks 1, 2, 4 and 5. Each contains the same 135 unique keys. Keep a finite, positive follow-up duration and a binary progression label. Seven of the 119 participants with follow-up lack complete plasma measurements. Of the remaining 112, 22 had progression.

- Clinical predictors from workbook 1 are MMSE score, Clinical Dementia Rating Sum of Boxes (CDR-SB), age in years, source sex code and years of education.
- Additional predictors are fibroblast circadian period in hours and its absolute deviation from 24 hours from workbook 4, then natural logs of plasma neurofilament light and glial fibrillary acidic protein from workbook 2. The deviation is a deterministic transformation of the period.
- The target from workbook 5 is `clinical_progression_yn` (0 or 1). Figure 3 defines progression by an annualized increase of at least one CDR-SB point from baseline to the last assessment. Follow-up duration varies and only determines eligibility. This binary prediction estimates neither time to progression nor risk at a fixed horizon.

## Rebuild from public archives

Run from the repository root with Python 3.11 or newer, curl and unzip. Keep inputs in a temporary directory outside the repository. Only the builder needs openpyxl. The filenames below select the original unmodified members, independent of ZIP order or top-level directory.

```sh
set -eu
inputs=$(mktemp -d)
for study in jcfjfh8ybk nx94z23388 3vdszzmz2n p34n2kfwxx
do
    curl -fsSL "https://data.mendeley.com/public-api/zip/$study/download/1" -o "$inputs/$study.zip"
done
unzip -p "$inputs/jcfjfh8ybk.zip" '*/2024-06-27_Raw data longitudinal study.xlsx' > "$inputs/jcfjfh8ybk0.xlsx"
unzip -p "$inputs/nx94z23388.zip" '*/Raw Data.xlsx' > "$inputs/renal.xlsx"
unzip -p "$inputs/3vdszzmz2n.zip" '*/campath.simulect_anonymised_data.csv' > "$inputs/chukwu.csv"
unzip -p "$inputs/p34n2kfwxx.zip" '*/1_demographics_covariates.xlsx' > "$inputs/p34n2kfwxx0.xlsx"
unzip -p "$inputs/p34n2kfwxx.zip" '*/2_neuroimaging_plasma_biomarkers.xlsx' > "$inputs/p34n2kfwxx1.xlsx"
unzip -p "$inputs/p34n2kfwxx.zip" '*/4_cell_circadian_metrics.xlsx' > "$inputs/p34n2kfwxx3.xlsx"
unzip -p "$inputs/p34n2kfwxx.zip" '*/5_longitudinal_data.xlsx' > "$inputs/p34n2kfwxx4.xlsx"

python3 -m venv "$inputs/.venv"
"$inputs/.venv/bin/python" -m pip install openpyxl==3.1.5
"$inputs/.venv/bin/python" -B - "$inputs" <<'PY'
import sys
from pathlib import Path
from scripts.build_linked_sources import load

print({name: len(rows) for name, rows in load(Path(sys.argv[1])).items()})
PY
python3 -B -m unittest discover -s tests -p 'test_linked_sources.py'
```

The loader checks all seven SHA-256 digests in `SHA256` before parsing. They cover the extracted files, so resaving a workbook can invalidate it. It strips surrounding whitespace from local keys, rejects duplicates and returns records sorted by key within each study. All returned values except the key are finite floats. Log inputs must be positive. The `PANELS` mapping gives the column order for the clinical, additional and target vectors. Keep record keys and participant-level data local. The verification command prints only counts.
