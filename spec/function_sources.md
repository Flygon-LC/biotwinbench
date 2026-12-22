# NHANES sources for the organ function benchmark

The [prediction plan](function_plan.md) uses three separate pairs of public CDC National Health and Nutrition Examination Survey samples. Each row below links to the CDC examination and laboratory codebooks. Counts are the people left after all filters in the [builder](../scripts/build_function.py).

| Outcome | Cycle | Role | Exam | Serum | Blood count | Telomeres | Included |
|---|---|---|---|---|---|---|---:|
| Knee extension | 1999–2000 | Fit | [MSX](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/MSX.htm) | [LAB18](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB18.htm) | [LAB25](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB25.htm) | [TELO_A](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm) | 683 |
| Knee extension | 2001–02 | Test | [MSX_B](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/MSX_B.htm) | [L40_B](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L40_B.htm) | [L25_B](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L25_B.htm) | [TELO_B](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/TELO_B.htm) | 736 |
| FEV₁ | 2007–08 | Fit | [SPX_E](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SPX_E.htm) | [BIOPRO_E](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/BIOPRO_E.htm) | [CBC_E](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/CBC_E.htm) | — | 1,306 |
| FEV₁ | 2009–10 | Test | [SPX_F](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/SPX_F.htm) | [BIOPRO_F](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BIOPRO_F.htm) | [CBC_F](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/CBC_F.htm) | — | 1,346 |
| Grip | 2011–12 | Fit | [MGX_G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/MGX_G.htm) | [BIOPRO_G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BIOPRO_G.htm) | [CBC_G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/CBC_G.htm) | — | 1,407 |
| Grip | 2013–14 | Test | [MGX_H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/MGX_H.htm) | [BIOPRO_H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/BIOPRO_H.htm) | [CBC_H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/CBC_H.htm) | — | 1,558 |

## How measurements are linked

Within each cycle, join examination, interview and laboratory files one-to-one by `SEQN`. Only aggregates leave the build step. The six demographic files have disjoint respondent numbers. No person contributes measurements for multiple endpoints.

Use [demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/DEMO.htm) for age in years (`RIDAGEYR` 50–69 inclusive) and recorded sex (`RIAGENDR` 1 male, 2 female). Require positive [measured height and weight](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/BMX_H.htm) (`BMXHT` in cm, `BMXWT` in kg). For [cigarette smoking](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/SMQ_H.htm#SMQ020), “never” means fewer than 100 lifetime cigarettes (`SMQ020 = 2`). With at least 100 (`SMQ020 = 1`), classify daily or some-day smoking as current (`SMQ040 = 1` or `2`) and no current smoking as former (`3`). Exclude unresolved responses. The DEMO, BMX and SMQ files follow the exam file suffix in each cycle.

## Outcome rules

- **Knee.** Use positive peak quadriceps force (`MSDPF`) in newtons. The first protocol narrative mentions torque, but both variable labels and the second protocol specify force. Require all six trials (`MSDNTR = 6`) and a selected peak from trials 4–6 (`MSDPFTR`) after three warmups. The benchmark restricts peak velocity (`MSDPFVEL`) to 55–65°/s inclusive around the nominal 60°/s. CDC specifies the nominal speed only. `MSAEXSTS` also covers the timed walk, so a partial status can qualify when the force criteria hold.
- **Lung.** Use positive baseline forced expiratory volume in one second (`SPXNFEV1`, mL), the best value from the first test. Require its own quality grade (`SPXNQFV1`) to meet or exceed American Thoracic Society collection standards (B or A). Exclude the selected follow-up test after bronchodilator.
- **Grip.** Require both hands tested (`MGDEXSTS = 1`) and positive combined strength (`MGDCGSZ`, kg). Sum the best reading for each hand across three alternating trials per hand. Both cycles allowed seated testing for physical limitations. This affected 27 of 1,407 and 62 of 1,558 included respondents respectively.

## Blood measurements and transfer limits

Require finite positive serum albumin (`LBXSAL`, g/dL), hemoglobin (`LBXHGB`, g/dL), red cell distribution width (`LBXRDW`, %) and platelet count (`LBXPLTSI`). Absolute lymphocyte, segmented neutrophil and monocyte counts (`LBDLYMNO`, `LBDNENO`, `LBDMONO`) must be finite and nonnegative. Keep counts in thousands per µL. The two earliest codebooks label platelets with a percent sign despite values exceeding 100. We retain the released count scale used in [CBC_H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/CBC_H.htm#LBXPLTSI). Knee alone also requires a positive leukocyte DNA telomere to single-copy gene ratio (`TeloMean`). The [telomere notes](aging_telomeres.md) document differences between the public files and the codebook totals.

The chemistry laboratory changed during 2001–02 and the chemistry analyzer changed during 2007–08. The blood count analyzer changed from MAXM to DxH 800 between grip cycles. In the selected samples, mean albumin shifted from 4.43 to 4.23 g/dL across knee cycles and mean red cell distribution width from 13.14% to 13.76% across grip cycles. These differences could reflect equipment, sampling or participant mix.

Each comparison asks how well a model transfers to other respondents measured under a similar protocol. Eligibility, ability to complete the exam and availability of all assays select the sample. Errors are unweighted and apply to those respondents. [CDC survey weighting](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx) would be needed for national estimates. These cross-sectional data cannot establish individual aging rates, mechanisms or clinical effects.

## Reproduction

The [source hashes](../evals/aging_function/sources.json) identify each XPT download by file stem. Download the Data File from each codebook above and the corresponding DEMO, BMX and SMQ files. Use the survey start year in the URL, for example [DEMO_B.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/DEMO_B.xpt). Use the filenames in the hash list with a lowercase `.xpt` extension. Keep these files outside the repository.

Rebuilding requires Python 3.11 or later with NumPy and pandas. We used NumPy 2.5.4 and pandas 3.1.2. Use pandas below 4 because the frozen builder uses the deprecated `verify_integrity` argument to `set_index`. The archive replay runs without either dependency. The builder verifies input hashes and counts and compares the rebuilt and archived statistics within an absolute tolerance of 10⁻⁹ for floating point differences. The second script verifies errors from individual records, then omits one survey unit at a time. Neither command writes individual records.

```sh
python3 -m scripts.build_function /path/to/xpt evals/aging_function
python3 -m scripts.check_function_units /path/to/xpt evals/aging_function > /tmp/units.json
diff -u evals/aging_function/units.json /tmp/units.json
```
