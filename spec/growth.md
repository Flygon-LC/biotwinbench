# Childhood stature reference

**The US population reference and comparison data were developed by CDC/NCHS. The original sources are free at CDC.gov. Their use and the links here imply no endorsement by CDC, ATSDR, HHS or the US government.** The [CDC reuse policy](https://www.cdc.gov/other/agencymaterials.html) covers public-domain agency materials. The survey report also explicitly places its contents in the public domain on its copyright page. The packaged extracts preserve the published median values. Interpolations and comparisons are BioTwinBench calculations.

## What the simulator reports

[reference_growth](../biotwinbench/simulators/growth.py) returns the median standing height in centimeters from the [2000 CDC stature-for-age chart](https://www.cdc.gov/growthcharts/cdc-data-files.htm). Use the chart categories `male` or `female` and an age from 2 through 20 years, inclusive. The implementation multiplies age in years by 12, then interpolates linearly between adjacent tabulated months. The first and last intervals are half a month long. Outside the published range the function raises an error.

This is a population reference only. A sequence of cross-sectional medians does not describe the growth of a particular person. The curve has no inputs for genotype, parental stature, health or environment.

## Independent survey comparison

The chart draws on [historical US reference surveys](https://www.cdc.gov/growth-chart-training/hcp/overview/features-and-data.html) from 1963–1994. We compare its frozen curve with weighted medians from a later survey, [Fryar et al., NCHS Series 3, No. 46 (2021), Table 7, printed page 11](https://www.cdc.gov/nchs/data/series/sr_03/sr03-046-508.pdf#page=18). The function that returns reference heights never reads the later survey. No survey cell is used to fit or adjust the curve.

NHANES 2015–2018 groups ages by completed years at examination. For each age from 2 through 19, we approximate the group by its midpoint, for example 12.5 years for the 12-year group. We subtract the survey median from the interpolated chart value. Bias is the mean signed difference, MAE the mean absolute difference and RMSE the square root of the mean squared difference. Each age and sex cell receives equal weight. All metrics use centimeters.

| Group | Cells | Bias | MAE | RMSE | Largest absolute difference |
|---|---:|---:|---:|---:|---:|
| Male | 18 | −0.499 | 1.079 | 1.441 | 3.579 |
| Female | 18 | 0.138 | 1.062 | 1.325 | 3.264 |
| Combined | 36 | −0.180 | 1.070 | 1.385 | 3.579 |

The largest discrepancy occurs in the male 13-year group. The age distribution within each group is unknown here, so the midpoint approximation can contribute to discrepancies, as can sampling variation and differences between survey periods. The 36 cells are aggregate estimates. The comparison does not validate age-specific growth rates, the other stages of the simulation or individual outcomes.

## Reproduction

Run from the repository root or an installed wheel. Runtime uses only the Python standard library and the two packaged tables.

```sh
python3 -c 'import json; from biotwinbench.simulators.growth import validation_report; print(json.dumps(validation_report(), indent=2))'
```

To reconstruct the tables, preserve the printed decimal strings. Use ASCII CSV with LF endings including a final newline.

* Download the [CDC source CSV](https://www.cdc.gov/growthcharts/data/zscore/statage.csv), SHA-256 `45130d2a9d7c50c54a47e7ba626b66c61d4554bc2d901198cedd9419a53f7251`. Pivot `P50` by `Agemos` and `Sex` (1 male, 2 female), retaining the 218 ages in ascending order. The [chart extract](../biotwinbench/challenge/data/childhood_stature.csv) has header `age_months,male,female` and SHA-256 `26ed1fbdef6340a887d341556aebd749a8b0bf0dc6f7df3b209e384871beea05`.
* Download the [NCHS PDF](https://www.cdc.gov/nchs/data/series/sr_03/sr03-046-508.pdf), SHA-256 `936396720de7ce66b69e392a3b964d552f3170fc241f91fc9e93efb74c447b2d`. Extract the 50th percentile in centimeters for both sexes from Table 7. Check the values against Table 8 in inches, allowing up to 0.18 cm for rounding after multiplying by 2.54. The [survey extract](../biotwinbench/challenge/data/childhood_stature_holdout.csv) has header `age_years,male,female` and SHA-256 `7be7dee0d629ffca4c6ae328748ccfdcbc2ce3af1a4b53a3f6ffcd107c7fc624`.
