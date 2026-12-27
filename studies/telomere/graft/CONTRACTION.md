# Can a rule trained on the smaller report beat the best constant subtraction?

[Explorer](demo.html) · [Calculations](contraction.py) · [Results](contraction.json)

This is an exploratory follow-up. We saw both reports and their results before asking this question. Both concern BMT CTN 1202. **These reports do not establish independent replication.** All errors below concern blood telomere measurements in kilobases. The original [plan](PLAN.md) and its failed model-superiority test stand.

## Prediction

Write D for a donor's pre-transplant reading, Y for a recipient's three-month reading and G for D − Y. From the Southern blot measurements in [Lai et al., Table 2 and Results](https://doi.org/10.3389/fimmu.2022.966301), use a donor center of 7.4, a mean gap of 0.52 and a gap-on-donor slope k = 0.41 × 0.34 / 0.80 = 0.17425. We took the magnitude of the reported change correlation and chose the sign for more shortening with larger starting readings. The overlap argument uses only its magnitude. Fix these printed numbers in the predictor.

    forecast = D − 0.52 − 0.17425 (D − 7.4)

This is a linear empirical adjustment. Donor length appears on both sides of a regression of G on D. Noisy measurements can induce that correlation. Lai et al. reported an attenuated, nonsignificant association after correction for regression to the mean. The model makes no claim that longer telomeres shorten faster biologically.

In the [expanded report](https://doi.org/10.1016/j.ebiom.2025.105641), we reconstructed these errors from the Results, Figure 1 description and Supplemental Table S2.

| Three-month forecast | RMSE, 370 pairs |
|---|---:|
| Copy donor | 0.570 |
| Original subtraction of 0.60 | 0.390 |
| Subtract the target sample's own average gap | 0.358 |
| Starting-value adjustment from 75 pairs | 0.327 |
| Fit slope and intercept on all 370 answers | 0.319 |

The adjusted rule reduces squared error by an estimated 16.2% relative to the best constant subtraction on all 370. The fitted line is the in-sample optimum among affine donor rules. We cannot quantify its out-of-sample edge from these summaries. There is no patient-level bootstrap for these early reports.

## How much could shared pairs explain?

Suppose every shared pair has **identical assay readings** in both reports. Even after removing any such overlap from the 370, the adjusted rule still beats every constant subtraction, including one fitted on the remaining outcomes. The worst-case guarantee is only **0.095%** lower mean squared error, rounded down. The 16.2% point estimate does not have that guarantee. With different assay readings for shared people, this argument does not apply.

Here is a reproducible certificate. Treat all reported SDs as sample SDs, r as a Pearson correlation, and allow half the last printed unit of rounding. Assume summaries use the populations indicated below. The bound is conditional arithmetic within the reports, not sampling uncertainty.

1. Use the 370 pairs' recipient SD v = 0.70, gap SD t = 0.358 and donor–recipient correlation r = 0.89. Put d = √(t² − (1 − r²)v²). By the variance identity for D − Y, the paired donor SD u equals rv ± d. Across the rounding ranges d exceeds 0.14164, so the smaller root is below 0.490.
2. Table S2 reports SD 0.79 and mean 7.37 for donors. If these use all 384 donors, dropping 14 cannot produce such a small SD. Donors range from 5.5 to 10, so each is within 3.135 of the overall mean allowing rounding. Removing 14 points and recentering costs at most 14 × 3.135² × 384 / 370 of the centered sum of squares. Thus u² ≥ (383 × 0.785² − 14 × 3.135² × 384 / 370) / 369. If those summaries refer to the paired cases alone, the smaller root is also excluded. We use the positive root, hence Cov(D,G) = ud.
3. Write x = D − 7.4, z = G − 0.52. Compare any constant subtraction of 0.52 + c. Its prediction error is p = z − c and ours is q = z − kx. The full sum of p² − q² has centered part 369(2kud − k²u²). This increases in d and rv over the allowed rectangle because d − ku stays positive. For a lower bound take d = 0.14164 and rv = 0.885 × 0.695. For the mean part use mean Y = 6.92 and mean G = 0.444, implying both x and z have negative means with magnitudes in [0.0305, 0.042] and [0.0755, 0.0765]. A lower bound is 370(2k × 0.0305 × 0.0755 − k² × 0.042² − 2 × 0.0765 |c| + c²).
4. To bound what deleting shared pairs can remove, take w = 3.5. For every row, p² − q² ≤ ((w + 1)p − (w − 1)q)² / (4w). The difference is another square, ((w − 1)p − (w + 1)q)² / (4w). The upper bound is nonnegative, so the loss advantage on any overlap is bounded by the sum of those upper bounds over **all 75** source rows. The numerator is (a x + 2 z − b c)², with a = (w − 1)k and b = w + 1. Its variance is at most (a × 0.85)² + 4 × 0.345² + 4a × 0.85 × 0.345 × 0.415. Its absolute mean before squaring is at most a × 0.05 + 0.01 + b|c|. Multiply variance by 74 and squared mean by 75, then divide their sum by 4w. The proof weight was selected after examining bounds. It never changes a forecast.
5. Subtract that upper bound from the full lower bound. Minimizing the remaining quadratic over |c| leaves over 0.045 squared kb in total. The best constant rule's total squared error on the remainder cannot exceed 369 × 0.3585², since even keeping the full fitted constant and deleting rows cannot increase that sum. The two errors have identical denominators. The code uses rational arithmetic for the inequality.

## Failure case

In the separate [Khan et al. follow-up](https://haematologica.org/article/view/14602), paired Flow-FISH readings were both taken decades after donation. Deliberately transferring the early equation across this change of assay and time gives 0.623 kb for total lymphocytes. The fitted donor regression scores 0.563. Against the original 0.60 subtraction the estimated gain is only 3.5% with a fixed-prediction pair bootstrap range of −56.6% to +37.5%. Removing the four [flagged pairs](README.md) reverses its sign. This is a stress test of paired reconstruction, not a decades-ahead forecast.

No result here identifies a biological mechanism, a clinical benefit, or a way to avoid cancer risk.
