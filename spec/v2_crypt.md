# BioTwinBench 2.0 · Predicting three measurements in normal intestinal crypts

Do the differences between two inherited proofreading variants in younger people predict the differences observed in older people? Each forecast covers three measurements from the same tissue samples. Two count single-base substitutions (SBS) and small insertions and deletions (indels). The third estimates telomere content using TelomereHunter in relative units. It cannot be converted directly to telomere length in kilobases or telomerase activity.

## Source and reproduction

The source is Robinson et al., [*Increased somatic mutation burdens in normal human cells due to defective DNA polymerases*](https://doi.org/10.1038/s41588-021-00930-y), Nature Genetics (2021), [Supplementary Table 2](https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-021-00930-y/MediaObjects/41588_2021_930_MOESM3_ESM.xlsx), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected normal intestinal crypts, split donors into age groups and aggregated each measurement. The paper's estimates of mutation rates serve a different purpose. This panel compares **counts per crypt** across age groups.

Download the linked workbook as `crypt.xlsx`, then run the [standard-library importer](../scripts/build_v2_crypt.py) from the repository root.

```sh
python3 scripts/build_v2_crypt.py crypt.xlsx --out crypt.json
```

The script verifies SHA-256 `03dbf30bf847e00cd5f96183db1618fd29259c08f9c84fbe98ffcb03aa672bd7` before reading the workbook. The output contains only four group summaries. The workbook and participant records stay outside the repository.

## Selection and weighting

1. Select rows with `sample_type` equal to `intestinal crypt`. The source contains 109 distinct normal crypts from 13 people. Check that each person has one age and one inherited variant across their samples.
2. Use participants younger than 55 for development and those aged 55 or older for testing. Retain each variant with at least two people on each side. This excludes the 17 crypts from the two people carrying D316N or L474P. The remaining 92 crypts represent 11 people aged 17–72.
3. Average `age`, `SBStotal`, `IDtotal` and `telomere_content` within each person. Average the resulting person-level values equally within each group, rounding only the final values to six decimals. This prevents someone contributing many samples from dominating the means. Both arrays use the row order below.

| Group | Development donors | Development crypts | Test donors | Test crypts |
|---|---:|---:|---:|---:|
| POLE L424V | 4 | 40 | 3 | 25 |
| POLD1 S478N | 2 | 12 | 2 | 15 |

## Limits of the comparison

The benchmark team inspected the public measurements, including the older group, before collecting submissions. We first examined a cutoff of 50 years. It left only one younger POLD1 S478N donor. We then checked coverage at several ages and chose 55 to keep at least two people per cell. The split was exploratory. Prior knowledge of the published results remains possible.

Each person belongs to only one age group. The younger and older means describe different people, potentially including relatives. They cannot establish how an individual changes over time. With two to four people per group, family background, sampling site and measurement variation can dominate a contrast. A good forecast alone cannot identify an enzyme rate, demonstrate causation or establish that a molecular change predicts whole-body aging.
