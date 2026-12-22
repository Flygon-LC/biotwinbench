# Sources for the muscle recovery test

The [evaluation plan](muscle_plan.md) uses one development study and five other published studies. The inputs and outcomes are **group summaries**. The five test studies contribute nine groups and 13 follow-up visits. Groups share study conditions, and visits can repeat participants. The 26 outcomes therefore provide far fewer than 26 independent tests.

Each series starts with the pre-disuse value, then the post-disuse value used for day zero, then follow-ups in time order. We divide by the first value in the same series and multiply by 100. A ratio of group means or medians can differ from the average of individual ratios. Force in newtons (N) and joint torque in newton-metres (N·m) remain separate in native units. The size measures cover different anatomical regions and include lean mass, which can also change with hydration. A ratio of normalized strength to size cannot isolate neural activation or intrinsic muscle quality.

## Development only · Rejc et al. (2018)

[Table 2 and Figure 2A](https://pmc.ncbi.nlm.nih.gov/articles/PMC5813607/) cover 14 days of bed rest and 14 days of supervised retraining. Right quadriceps volume came from MRI. Strength came from isometric knee extension against an ankle strap. Table 3 instead describes explosive efforts. MRI and force sessions were close in time but fell on different sides of the bed rest boundary.

| Group | Men | Model age | MRI volume (cm³) | Approximate force (N) |
|---|---:|---:|---|---|
| Young | 7 | 23 | 1988 / 1867 / 1954 | 681 / 614 / 665 |
| Older, pooled | 16 | 60 | 1682.5 / 1542.5 / 1630.5 | 545.5 / 476 / 548.5 |

The two older groups each included eight men. One also received cognitive training and whey supplementation. The [Figure 2A image](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/3caf/5813607/9a6c7e3edd45/TJP-596-647-g003.jpg) assigns the solid circle to control and diamond to intervention. Reading those markers gives declines of roughly 10% and 16%, respectively. The text reports 15% and 11%. Averaging the two groups with equal weights removes dependence on that assignment. The pooled result cannot estimate an intervention effect.

To reproduce the approximate digitization, measure vertical pixel coordinates from the top of the 512 × 295 image. The axis maps y to 300 + 500 × (270.5 − y) / 244 N. At x near 84, 146 and 209, the centers are approximately 84.8 / 117.2 / 92.6 for open circles, 141.6 / 169.5 / 133.5 for solid circles and 159.8 / 199.9 / 165.2 for diamonds. The fixed readings use whole newtons before pooling, with about 2 N per pixel. Image SHA-256 is `4ca422ffb96e6c5390b063a5d53b30ccd68fa0e204429f29cfa9cbc2200196a5`.

## Test · Suetta et al. (2009)

[Table 1 and Results](https://journals.physiology.org/doi/full/10.1152/japplphysiol.00290.2009) report MRI quadriceps volume and maximal voluntary isometric knee-extension torque in the immobilized leg. Eleven younger men (model age 24) and nine older men (67) underwent two weeks of immobilization followed by four weeks of resistance retraining. We use day 28. Related [reports on the same participants](https://pmc.ncbi.nlm.nih.gov/articles/PMC3213421/) provide no additional independent cohort.

| Group | Volume (cm³) | Torque (N·m) |
|---|---|---|
| Young | 1841.3 / 1676.9 / 1813.7 | 214 / 171 / 226 |
| Older | 1633.1 / estimated / 1605.5 | 139 / 118 / 145 |

The publisher's HTML displays 11,545.0 cm³ for older post-disuse volume. This is incompatible with both adjacent visits and the reported decline of 5.2%. We use **0.948 × 1633.1** as an approximate starting value only. The final volume comes directly from the table. Rounding and differences between group and individual percentage changes introduce uncertainty in this input.

## Test · Franchi et al. (2025)

[Study design, active recovery and Figure 2A–B](https://physoc.onlinelibrary.wiley.com/doi/full/10.1113/JP287003) describe 11 men (model age 22) after 10 days of unilateral lower-limb suspension and 21 days of resistance training. The smaller final biopsy count applies to the molecular analyses. The reported mean ultrasound quadriceps volumes were 1696.22 / 1634.53 / 1938.83 cm³ and knee-extension forces were 797 / 563 / 792 N.

Franchi and colleagues identify Sarto et al. (2022) as an earlier publication from the same campaign in their [Methods](https://physoc.onlinelibrary.wiley.com/doi/full/10.1113/JP287003). The strength data were published there, and part of the ultrasound data contributed to the volume estimates. Carbon [recalled Sarto](../evals/aging_muscle/submissions/carbon.json). We treat this as another potential source of familiarity and count the cohort once.

Day 21 denotes the duration of the training programme. Training began three days after the post-suspension assessment according to the methods, and investigators measured the final outcomes three days after the last training session. The exact gap between measurements therefore differs from the model horizon. We retain the observed volume above baseline and count this cohort once.

## Test · Lim et al. (2023)

[Methods and Figures 2 and 4](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0286222) describe single-leg immobilization followed by 14 days of ordinary activity. Of 24 men recruited, 22 completed the study. Two placebo participants were excluded for low brace compliance. We use the [S3 workbook](https://doi.org/10.1371/journal.pone.0286222.s005) for the 20 analyzed participants. The supplement and placebo groups remain separate.

| Group | Men | Model age | Vastus lateralis area (cm²) | Knee-extension torque (N·m) |
|---|---:|---:|---|---|
| FOR | 11 | 22 | 29.8500 / 26.9264 / 27.4436 | 161.7045 / 122.9955 / 157.8258 |
| PLA | 9 | 23 | 27.3822 / 25.3056 / 25.0122 | 157.1778 / 133.0296 / 153.6528 |

Run the [offline importer](../scripts/build_muscle_lim.py) on the original download.

```sh
python3 scripts/build_muscle_lim.py pone.0286222.s005.xlsx
```

The importer checks SHA-256 `e22dc025aed4ab81961ccad8763bb49097215b4d7d50d232a79dfbb6ce8ee1e8`, sheet identities, headers and counts. It averages each arm independently within each sheet using rows 3–22. Column A identifies the arm. Sheet 1 gives age in column B, rounded after averaging. Sheets 2 and 6 give ultrasound area and torque in columns C–E at days 14, 28 and 42. Day 1 precedes the run-in and is excluded. We round arm means to four decimal places before normalization. The sheets lack a common participant identifier, so we cannot link individuals across measurements. Pooled raw torque means differ slightly from the article's main-effect summaries. The workbook determines the scores.

## Test · Vigelsø et al. (2015)

[Figure 3A and C, page 555](https://www.medicaljournals.se/jrm/content_files/download.php?doi=10.2340%2F16501977-1961#page=4) gives group means after two weeks of immobilization and three and six weeks of supervised cycling. We use the previously immobilized leg at days 21 and 42. The [paper](https://www.medicaljournals.se/jrm/content/html/10.2340/16501977-1961) reports enrollment counts in Table I. The plot does not give separate visit counts.

| Group | Men | Model age | Approximate DXA leg lean mass (kg) | Approximate knee torque (N·m) |
|---|---:|---:|---|---|
| Young | 17 | 23 | 10.46 / 10.10 / 10.40 / 10.61 | 201.5 / 143.4 / 183.3 / 175.3 |
| Older | 15 | 68 | 9.61 / 9.37 / 9.54 / 9.57 | 158.7 / 121.5 / 149.1 / 139.2 |

For reproducibility, the PDF SHA-256 is `c57a3c5a48fbc61f313b5cc019f6a516cd021cb1694ce34036de221995a48714`. On page 4, take the vertical midpoint of each filled symbol's vector bounding box in points from the top edge. Solid circles represent younger men and solid triangles represent older men. The break near zero on each axis makes the labeled ticks important.

| Panel | Ticks (y → value) | Younger y | Older y |
|---|---|---|---|
| A | 419.027 → 100, 319.954 → 220 | 335.238 / 383.236 / 350.267 / 356.825 | 370.536 / 401.257 / 378.507 / 386.639 |
| C | 585.630 → 9, 486.257 → 11 | 513.247 / 530.815 / 515.912 / 505.673 | 555.225 / 567.389 / 558.888 / 557.223 |

Interpolate linearly between the two ticks, then round to 0.1 N·m and 0.01 kg. Plot readings imply about 0.35 kg mean loss for the young group before rounding. The Results text reports 0.485 kg. We retain the same plotted series for every visit. The source does not establish why the estimates differ.

## Test · Lagacé et al. (2026)

[Tables 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13394170/) report medians for a 14-day head-down bed rest study. One group exercised during bed rest. Both groups resumed ambulation during recovery. We use DXA lower-limb lean mass (Table 2, LL LBM) and isometric knee-extensor torque (Table 3, KES). The separate MRI series has a different visit schedule.

| Group | Model age | Lean mass (kg) | Torque (N·m) |
|---|---:|---|---|
| Control | 58 | 15.3 / 15.5 / 15.8 / 16.3 | 140 / 136 / 140 / 154 |
| Exercise | 59 | 15.9 / 15.6 / 16.0 / 17.7 | 199 / 181 / 180 / 187 |

Of 23 enrolled, 22 completed bed rest and 20 completed the protocol. Control included five women and six men, exercise six women and five men. Table 2 gives control counts 11 / 11 / 9 / 9 and exercise counts 11 / 11 / 11 / 10. Table 3 lists 10 controls and 11 exercise participants for torque, without separate counts at each visit. Changes in these medians may reflect changes in who returned.

Strength starts on recovery day 1 or 2 and lean mass on day 3. We align both to day 3 and use the published R35 and R120 visit labels to assign horizons of 32 and 117 days. This shortens the nominal strength horizon by one or two days. The two measurements are paired only at the group level.
