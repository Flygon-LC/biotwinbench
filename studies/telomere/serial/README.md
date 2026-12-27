# Which links help predict a later visit?

[Open the offline experiment](demo.html) and switch from **Organ** to **With T/S**. Adding the four proposed links reduced telomere error by 0.10% and increased joint error by 0.06%. Both changes were within resampling uncertainty. **The links missed the prediction standard.** This exploratory work leaves the competition unchanged.

The useful result is methodological. Three summary tables per population suffice to fit and test any of the 268,435,456 undirected graphs on these eight measurements under a symmetric linear rule. Seven additional averages in the test population let you check the telomere outcome separately. We verified five planned graphs and 500 random graphs by fitting directly to observations. The largest difference in squared error was below 0.000000001. This is a check of the calculation. It does not establish that any of those links reflects physiology.

## Held-out region

[Rosero-Bixby et al.](https://doi.org/10.1371/journal.pone.0223766) published the [CRELES data](https://doi.org/10.1371/journal.pone.0223766.s001). We used the first two visits 18–30 months apart, restricted to complete returnees. Training used 534 participants outside Nicoya. Testing used 133 in Nicoya. The regions are disjoint. This geographic split was used in [earlier research](../longitudinal/ADULTS.md) and the measurements were public. We fixed the [regional comparison](REGION.md) locally before these scores. This is a retrospective check, with no independent registration or new recruitment.

We predicted changes in log blood telomere T/S, log CRP, log HbA1c, log creatinine, BMI, grip and both blood pressures. We removed linear fits to baseline demographics, timing, pressure medication and laboratory covariates from both starting levels and changes. All fits, scaling and penalty selection used only training participants. The joint error averages the eight squared errors equally in units of training baseline residual variance. Smaller is better.

| Model | Joint error | Telomere error |
|---|---:|---:|
| Own measurement | 0.645745 | 0.965863 |
| Add pressure pair | 0.645574 | 0.965863 |
| Organ graph | 0.643370 | 0.965863 |
| Add proposed T/S links | 0.643778 | 0.964879 |
| Every pair | 0.642046 | 0.960741 |
| Directional linear | 0.642048 | 0.978792 |
| Directional quadratic | 0.691314 | 1.173462 |

The organ graph connects pressure, blood chemistry, BMI and grip. The additional T/S neighbors were CRP, HbA1c, creatinine and grip. We separately tuned ridge penalties in five training folds, redoing preprocessing in each fold. All five symmetric presets selected 0.01. Directional linear and quadratic controls selected 0.1 and 1. Custom graphs in the demo use 0.01. Exploring the test set cannot identify a new winner.

* Each of the 35 four-neighbor choices got the same training and tuning procedure. Our choice placed 27th on T/S and 31st overall. It failed the planned 2% gain against all four refitted comparisons and the specificity check.
* Compared with dropping the proposed T/S links, the 95% intervals for relative error reduction covered −3.02% to +1.85% for T/S and −0.99% to +0.37% jointly. These percentile ranges use 500 resamples of both populations, refitting at the selected penalties. Holding fits fixed and resampling only the test population 5,000 times gave −0.27% to +0.48% and −0.17% to +0.04%. Neither accounts for regional clustering, penalty selection or prior exploration.
* The pressure link alone reduced average pressure error by 0.11% against separate models. Its refitted interval also included zero. [Full results](region.json) include all endpoint errors, controls, and single-person omission ranges.

T/S is a relative measurement affected by specimen handling. Laboratory corrections cannot guarantee removal of assay effects. Survival and return to clinic select who is observed. These analyses do not estimate causal aging, telomerase activity, polymerase errors, or cancer risk.

## How to replay a graph from tables

Let X be the standardized residual baseline, D the residual change on the same scale, and Y = X + D. For each region the [tables](tables.json) give R = E[XXᵀ], Q = E[YYᵀ] and S = E[DDᵀ]. Use noncentral moments to count regional shifts. Training and test use the same calibration and all three tables within each region must use the same people.

The tables determine Z = (Q − R − S)/2, the symmetric part of E[DXᵀ]. Predict D by AX. With symmetric A, its inner product with the missing antisymmetric part vanishes. Joint error is

    (trace(S) + trace(A R Aᵀ) − 2 sum(A * Z)) / 8

Here * means entrywise multiplication. Fit by minimizing the numerator plus 0.01 times the sum of squared entries of A. Include all diagonal terms and one free coefficient per active pair, counted twice in the penalty. [Python implementation](../../../biotwinbench/simulators/telomere_serial.py) and [browser implementation](layout.html) solve these equations independently. All fits in the browser use training data only.

Individual outcome error needs a direction. For row a predicting T/S change, use S₀₀ + a R aᵀ − 2 a c where c = E[X D₀]. The first entry is Z₀₀. The other seven are published as `other_start_ts_change` in the test summaries. These averages never enter fitting. The three tables alone cannot score arbitrary directional models, bootstrap people or recover individual predictions. Calculating the tables still requires local access to aligned, consistently processed measurements. Aggregation is not a formal privacy guarantee.

## What led to this check

[Lin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4764743/) report 39 women measured twice over 18 months. We examined age-adjusted log T/S in B, CD8+CD28−, CD8+CD28+ and CD4+ cells, excluding the mixed PBMC sample. The earlier [missing-measurement test](../tissues/README.md) used observed changes from other cells. The new comparison uses baseline readings alone as predictors. Population centering at each visit discards average change. Calibration uses these same people, so it can only describe fit.

The [local plan](PLAN.md) uses the correlations at baseline, later and for uncorrected changes from Tables 2, 3 and S6. For each cell type take a = corr(X,D) from the unadjusted column in S4 and b = corr(X,Y) from S5. The derivation assumes a common age adjustment, the same sample, S4 standardized coefficients equivalent to correlations, and the cell order from the main tables for inconsistent CD28 labels. If those assumptions fail, withdraw these estimates. For baseline SD one, let q = √((1 − b²)/(1 − a²)). Later SD is k = 1/(b − a q) and change SD is k q. Scale the two corresponding correlation matrices by the outer products of these SDs before calculating Z.

* [Results](results.json) use a total weight of 0.168531 from a prior GTEx analysis of different tissues. Moving each T cell toward the other two increased error by 2.51% against a fitted own-history control. Refitting own slopes gave a 3.41% reduction. Sharing among all four yielded 6.12%. An alternative triple including B cells yielded 6.81%. The T-cell specificity test failed.
* [Sensitivity checks](sensitivity.json) allow ±0.0005 for Tables 2 and 3 and ±0.005 for the other correlations. The refitted T group lost to all-cell sharing by 0.15% to 6.01% under these rounding bounds. Doubling the tolerances allows a reversal. These bounds address rounding alone.
* The same tables permit several different directional associations. Setting the missing directions equal gives an impossible joint matrix at the printed values. Three feasible alternatives give identical pooled loss but substantially different errors for individual cell types. The 5,000 Gaussian draws per alternative illustrate sampling variability under assumptions. No participant bootstrap was possible for Lin.
* A hypothetical model with baseline measurement error of variance 0.15, independent true change and no biological transmission gives gains of 1.03% and 2.82% for T and all-cell sharing. It matches baseline and change marginals only. No claim is made that this is the actual error level. A post-score check combining corrected Table 4 with an assumed additive adjustment and treating adjusted S4 coefficients as correlations required a covariance of −0.587 with absolute bound 0.479 at the printed values. This flags incompatible assumptions or precision. We used only uncorrected changes for the main estimate.
* In [Nettle et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8245883/), [20 people](https://zenodo.org/records/3929510) had two telomere assays at two visits. Direct and reconstructed joint error agreed across 5,000 paired resamples. The refitted pooling rule increased error by 4.25%. Different assays cannot replicate a cell-type comparison.

## Verify locally

Run from the replay root in a fresh Python environment with NumPy and pandas. The first two commands that use `--download` fetch four public files in total. Keep source files local. The browser requires no installation.

```sh
python -m unittest tests.test_telo_serial
python -m studies.telomere.serial.evaluate ./data --download --check
python -m studies.telomere.serial.sensitivity ./data --check
python -m studies.telomere.serial.region ./data --download --check
python -m studies.telomere.serial.tables ./data --check
python -m studies.telomere.serial.crosscheck ./data --check
python -m studies.telomere.serial.demo --check
```

The next discriminating test would freeze the graph and calibration before obtaining follow-up tables from another cohort with the same measures. Request the seven directed averages for T/S and paired uncertainty computed at the source. Reusing these regional outcomes to tune links would make the result harder to interpret.
