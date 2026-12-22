# NHANES blood telomere measurements

The [tissue feedback comparison](aging_feedback_plan.md) uses the mean ratio of telomere signal to a single-copy gene signal (T/S) in leukocyte DNA. The CDC [1999–2000](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm) and [2001–2002](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/TELO_B.htm) laboratory codebooks describe the assay and recommend examination weights. For each cycle separately, we use the two-year MEC weights in the [first](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/DEMO.htm) and [second](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/DEMO_B.htm) demographic files. We never combine cycles into a single survey estimate.

Within a cycle, join each assay once by `SEQN`. Use interview age (`RIDAGEYR`) from 20 through 79, finite positive `TeloMean` and finite positive `WTMEC2YR`. Keep outliers. For each decade, divide the sum of weight times ratio by the sum of weights. The [fixture](../biotwinbench/simulators/aging_telomeres.json) contains unweighted counts and weighted means rounded to 12 decimal places.

The public XPT files downloaded on 22 December 2026 contain 3,570 and 4,269 assay rows. The [first codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm#TeloMean) lists 3,564 valid and 3 missing results. The [second](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/TELO_B.htm#TeloMean) lists 4,254 valid and 9 missing. The files have 3,567 and 4,260 valid values respectively, with those same missing counts. The reason for the difference is unclear. We used the pinned files. Each row matched exactly one demographic record. After the age and measurement filters, the cycles contribute 3,310 and 3,930 observations.

These are cross-sectional summaries. Cell composition, cohort differences and assay variability can change the means. We did not estimate design-based uncertainty or infer individual shortening rates, tissue senescence counts or treatment effects.

## Rebuild

From the checkout, with pandas available for XPT decoding (tested with 3.1.2), download the four CDC files into scratch space. The [builder](../scripts/build_aging_telomeres.py) verifies their SHA-256 digests before parsing. The package uses the saved aggregates offline.

```sh
set -eu
work=$(mktemp -d)
base=https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public
for file in DEMO TELO_A; do
  curl -fsSL "$base/1999/DataFiles/$file.xpt" -o "$work/$file.xpt"
done
for file in DEMO_B TELO_B; do
  curl -fsSL "$base/2001/DataFiles/$file.xpt" -o "$work/$file.xpt"
done
python3 scripts/build_aging_telomeres.py "$work" > "$work/summary.json"
cmp "$work/summary.json" biotwinbench/simulators/aging_telomeres.json
```

## Sensitivity to survey composition

After seeing the main result we checked whether any one masked survey unit determined it. Following the [CDC description of masked units](https://wwwn.cdc.gov/nchs/nhanes/tutorials/varianceestimation.aspx), identify units with `SDMVPSU` within `SDMVSTRA` within cycle. Omit one unit at a time and multiply the other weights in that stratum by m/(m−1) for m units. Recompute the means, refit and score both directions. The [output](../evals/aging_telomere_sensitivity.json) reports extrema and descriptive counts using an absolute tie tolerance of 10⁻¹². These are overlapping perturbations of the same two surveys. We make no design-based interval or significance claim.

With the same inputs in the directory used above, run `python -m scripts.check_aging_telomeres "$work"`.
