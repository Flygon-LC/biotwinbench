# Can a lung RNA panel predict lung function in a different study?

**The six-gene panel failed the transfer check.** Adding bulk lung expression to age and sex raised prediction error by 2.22 percentage points in one direction and lowered it by 1.01 in the other. Both uncertainty ranges include zero. In each direction the panel's held-out R² was negative, so even the mean of the observed test outcomes would have had lower squared error. That mean serves only as the R² reference.

Each observation pairs gene expression with the same person's forced expiratory volume in one second (FEV1), expressed as a percentage of the study's predicted reference value. The table gives root mean squared error (RMSE) in percentage points, then R² in parentheses. Lower error is better. The last column subtracts age and sex RMSE from panel RMSE.

| Fit → test | Test n | Training mean | Age and sex | Age, sex and RNA | Difference and paired 95% range |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSE47460 → GSE76925 | 151 | 35.05 (−0.098) | 34.76 (−0.080) | 36.98 (−0.222) | +2.22 [−0.02, +4.51] |
| GSE76925 → GSE47460 | 92 | 32.33 (−0.117) | 32.07 (−0.099) | 31.06 (−0.031) | −1.01 [−2.01, +0.02] |

For the 69 GSE47460 participants with both measurements, the same predictions reduced RMSE by 0.36 points before a bronchodilator and 0.26 after it. Both paired ranges include zero. We kept the fit and expression standardization fixed when restricting to those participants. See the [aggregate results](../evals/lung_transfer.json) for all metrics.

## What the two series measure

- [GSE47460](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE47460) contains whole lung tissue from the Lung Tissue Research Consortium (LTRC). We used the Agilent GPL6480 matrix only. Excluding 61 interstitial lung disease samples left 75 chronic obstructive pulmonary disease (COPD) cases and 17 controls. Controls had surgery to investigate a nodule. We used the reported pre-bronchodilator measure as primary. The submitters used cyclic loess normalization and selected probes by signal intensity.
- [GSE76925](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE76925) contains 111 severe COPD cases and 40 controls, all former smokers. The [original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5347019/) selected groups using spirometry. We used the supplied `fev1.pp` field. Its matrix label does not specify bronchodilator timing. The Illumina GPL10558 data were log2 transformed and quantile normalized.

These are distinct public series. Temple University appears both in the [wider LTRC recruitment list](https://ncpi-data.org/studies/phs001662) and in the [second study's centers](https://pmc.ncbi.nlm.nih.gov/articles/PMC5347019/). No shared participant key establishes whether any individuals overlap. Within each series we kept the first column per LTRC tissue label or study ID. All eligible columns had unique labels and complete inputs.

The two case mixes differ substantially. As a descriptive check after scoring, mean FEV1 percent predicted among COPD cases was 46.75 in GSE47460 and 26.51 in GSE76925. Means across all eligible samples were 56.10 and 45.63. Age and sex can already enter the spirometric reference equations. Smoking fields differ between series, so they were excluded from both predictors. Disease severity, tissue composition, surgery selection and array differences can affect transfer.

## Analysis fixed before scoring

We inspected public metadata for feasibility and recorded the design locally before comparing prediction errors. There was no public preregistration or private holdout. The comparison required a positive panel R² and an upper paired error-difference percentile below zero **in both directions**.

1. Include adults with age, recorded sex, measured FEV1 percent predicted and finite markers. Use only age and a female indicator for the baseline. Add CDKN2A, CDKN1A, LMNB1, SERPINE1, IL6 and GDF15 together for the panel. Diagnosis is used for eligibility and descriptive counts only.
2. Match exact gene symbols in the GEO platform annotations. All six were present on both arrays. Average all available processed probes for each gene within a sample. Only Illumina CDKN1A had two. CDKN2A and CDKN1A are gene-level proxies associated with p16 and p21. These measurements cannot identify isoforms, protein levels or counts of senescent cells.
3. Center and divide age and sex by their training population standard deviations in both sets, using training means. Standardize each expression feature separately within each eligible series to accommodate platform shifts. This requires the unlabeled test batch and can remove real between-study differences. It does not support prediction from a single new specimen.
4. Fit each model by minimizing mean squared error plus 0.1 times the sum of squared slopes. The unpenalized intercept is the training outcome mean. Keep the outcome in its original units without clipping or test recalibration. Reverse the roles and refit without tuning.
5. For each test set draw 2,000 bootstrap samples of its original size with replacement, using seed 42 and identical indices for the two models. Report the interpolated 2.5th and 97.5th percentiles of paired RMSE differences. These ranges condition on fitted parameters and batch normalization. They omit training variation, site clustering and variation across new studies.

This is a cross-sectional check of one statistical readout. It earns no leaderboard points and cannot establish how lung function changes over time or whether a cellular mechanism causes decline.

## Reproduce

Save the compressed [Agilent matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE47nnn/GSE47460/matrix/GSE47460-GPL6480_series_matrix.txt.gz), [Agilent annotation](https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6480/annot/GPL6480.annot.gz), [Illumina matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE76nnn/GSE76925/matrix/GSE76925_series_matrix.txt.gz) and [Illumina annotation](https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz) in one directory, retaining the original names. The [standard-library builder](../scripts/build_lung_transfer.py) verifies their SHA-256 digests against the downloaded copies. Run from the checkout with Python 3.11 or newer.

```sh
python3 -B scripts/build_lung_transfer.py /path/to/geo | cmp - evals/lung_transfer.json
python3 -B -m unittest discover -s tests -p test_lung_transfer.py
```

Only aggregate results and platform probe names are archived. Keep the source files outside the checkout.
