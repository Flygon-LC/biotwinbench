# ICU vital signs in BioTwinBench 3

This task measures how well short-term forecasts transfer between two hospital systems. The [builder](../scripts/build_v3_vitals.py) uses the first 24 recorded hours for each eligible patient aged 65 or older. Hospital A supplies 754 development records. Hospital B supplies 606 held-out records. Both come from the public training release. The original challenge's private test data play no part here.

## Sources and credit

- Reyna, Josef, Jeter, Shashikumar, Moody, Westover, Sharma, Nemati and Clifford (2019), [Early Prediction of Sepsis from Clinical Data, PhysioNet/Computing in Cardiology Challenge 2019](https://doi.org/10.13026/v64v-d857), PhysioNet, version 1.0.0, [CC BY 4.0](https://physionet.org/content/challenge-2019/view-license/1.0.0/).
- [Reyna et al. (2020)](https://doi.org/10.1097/CCM.0000000000004145), *Critical Care Medicine* 48(2), 210–217, describe the original challenge and the hospital systems.
- [Pollard et al. (2026)](https://doi.org/10.1038/s44360-026-00096-z), *Nature Health* 2, 792–795, describe the PhysioNet platform.

Keep these credits and the license link with derived results. This adaptation selects a sample and four measurements, averages each measurement over six hours and assigns the two hospitals to different roles.

## Eligibility and measurements

Sort the patient filenames separately in [set A](https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/) and [set B](https://physionet.org/files/challenge-2019/1.0.0/training/training_setB/). Use the first 2,000 from each to limit requests. Apply all exclusions after selecting files, without replacing excluded records. This is a fixed convenience sample. File order could reflect differences in case mix or recording practices.

| Records remaining | Hospital A | Hospital B |
|---|---:|---:|
| Public release | 20,336 | 20,000 |
| First 2,000 filenames | 2,000 | 2,000 |
| Recorded age at least 65 | 999 | 863 |
| At least 24 hourly rows | 785 | 682 |
| Complete through rows 1–6 | 779 | 660 |
| Complete through rows 7–12 | 770 | 639 |
| Complete through rows 13–18 | 765 | 630 |
| Complete through rows 19–24 | 754 | 606 |

Read the finite `Age` value in the first row as recorded. PhysioNet codes ages of 90 and above as 100. The four consecutive windows begin with the first available hourly row, which can come after the first hour of the ICU stay. For each window, calculate the arithmetic mean of the available hourly values in each column, in this order.

| Column | Measurement | Unit |
|---|---|---|
| `HR` | Heart rate | beats per minute |
| `O2Sat` | Pulse oximetry | percent |
| `MAP` | Mean arterial pressure | mm Hg |
| `Resp` | Respiratory rate | breaths per minute |

Skip `NaN` independently in each column. Each of the 16 means must have at least one observed value and be finite and positive. Do not fill missing hours, move observations between windows or use later rows. Age determines eligibility only. The panel excludes sepsis labels, treatments, other clinical variables and identifiers.

Requiring observations through hour 24 selects for longer records and sufficient monitoring. Differences in recording practice, treatment and case mix can affect these forecasts. The four windows describe a single ICU encounter. They cannot establish a rate of aging, a treatment effect or performance on sepsis detection.

## Rebuild locally

From the repository root, use Python 3.11 or newer. The downloader reads individual files from the [public PhysioNet S3 bucket](https://physionet.org/content/challenge-2019/1.0.0/#files-panel) without credentials, resuming from any missing files. Keep the input directory outside the checkout.

```sh
inputs=$(mktemp -d)
python3 -B scripts/build_v3_vitals.py "$inputs" --download
```

Rerun without `--download` for offline verification. The command prints only the counts. For each hospital, hash each file's unmodified bytes with SHA-256, concatenate the 2,000 binary digests in ascending filename order and take SHA-256 again. The builder verifies both hashes before returning the panels.

| Directory | SHA-256 |
|---|---|
| `training_setA` | `d2bfcef80e5a7b60e0b6d8cff485513b998f50d159a335caef92c9561ffd9492` |
| `training_setB` | `2f2e14fc782b9bae139bd129a61f74ea2108d2164603b9fd83bf233aa94e6847` |
