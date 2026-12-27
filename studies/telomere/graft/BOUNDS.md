# How much could age alone explain?

These are empirical bounds under explicit assumptions. They concern the 75-pair sample and the precision of printed data. They are not population uncertainty intervals. We developed the plot checks after seeing the outcomes and tried several tolerances. The fixed rule and the original controls are specified [here](PLAN.md).

## Error from paired summaries

Write D for donor length, Y for the recipient's measurement three months later and g for a fixed downward displacement in kb. If the reported sample mean and SD of D − Y are m and s, the squared error of D − g is

    MSE = (1 − 1/n) s² + (m − g)².

For a regression with an intercept fitted to that very sample, the in-sample error on Y is (1 − 1/n) SD(Y)² (1 − R²). For a single predictor, R² is the squared correlation. We use the magnitudes from Figures 1 and 3, recipient SDs in Table 2 and the more precise paired summaries in the Results of [Lai et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9574912/). We assume sample SDs. Using population SDs instead increases the fixed-rule Southern blot RMSE upper endpoint from 0.3531 to 0.3554. The two assays use different scales and methods.

[early.py](early.py) varies each value by half a unit of its printed precision. Display bounds deliberately include combinations that may be mutually impossible. The 0.60 prediction itself stays fixed. [Gadalla et al.](https://doi.org/10.1016/j.ebiom.2025.105641) report 444 ± 358 bp in the Results. We use that precision for the 370 paired cases, consistent with the coarser 440 ± 360 in their supplemental Table S2.

## How well could any decreasing age curve fit?

The following argument uses no assumption of a linear age effect. It allows a different fitted value at every age, so long as telomere length never increases with age. We consider donor age alone or recipient age alone.

1. In the original 2559 × 2268 JPEG of Lai Figure 1, take the top center and top right panels separately. The 5–10 kb span is about 422 pixels. Use 86 pixels per kb to err toward smaller separations. [bounds.py](bounds.py) locates dense orange regions with 9 × 9 and 5 × 5 windows, enforcing at least 26 pixels of separation. Assume each selected center represents a distinct reading within a disk of radius t pixels. The plotted radius is about 10 pixels. We use t = 6, 9, 11 and 12. We assign zero error to every unselected point and divide by the full 75.
2. Suppose i is definitely younger than j and has shorter telomeres. If the centers differ horizontally and vertically by more than 2t, even the most favorable reading leaves a positive length difference d = (vertical distance − 2t)/86. With prediction error e = prediction − observation, monotonicity forces eᵢ − eⱼ ≥ d. This handles pixel ambiguity in both axes.
3. Stack the constraints as A e ≥ d. For any nonnegative weights w, Cauchy–Schwarz gives squared error sum at least (wᵀd)² / ‖Aᵀw‖² whenever the denominator is positive. Repeated use of one point does not count it as multiple participants. We improve the bound by 60 coordinate sweeps on the weights. Even a suboptimal feasible set certifies a lower bound.
4. For the deletion check, zero the weights of all constraints incident to each point in turn and keep the weakest bound. This allows one false mark. It does not cover an incorrectly calibrated axis, a different sample in the plot, systematic jitter or multiple false detections. See [bounds.json](bounds.json). At 12 px the one-deletion result is inconclusive for donor age. At 6 px it still favors the fixed rule.

## A straight line with both ages

The paper gives correlations of length with each age but gives the age–age correlation separately by relatedness. We bound the pooled value t without matching dots between figures. This requires the same 75 pairs throughout. See [ages.py](ages.py) and [ages.json](ages.json).

* [Supplementary Figure S2](https://pmc-oa-opendata.s3.amazonaws.com/PMC9574912.1/DataSheet_1.docx) gives recipient age vertically. We use dense red and blue centers for the two groups. Assume correct group membership, distinct points and ±3 years of vertical uncertainty. All other recipient ages may range freely within 2–75 years, slightly beyond the reported 3–74.
* For each group of size n, enclose its possible mean in bins. Lower-bound the centered sum of squares for each bin using each mark's minimum possible distance to the mean. For missing marks, their centered values must cancel the sum for the visible marks. Add the squared minimum magnitude of this sum divided by the number missing. The triangle inequality and Cauchy–Schwarz justify these relaxations.
* Write U and V for the within-group recipient age sums of squares for unrelated and related pairs. Write B for the between-group sum of squares, 45 × 30 / 75 times the squared mean difference. Both within-group age correlations are positive. Thus t ≥ −√(B/(B + U + V)). For the upper bound, expand the pooled covariance into its three orthogonal components. Cauchy–Schwarz over donor-side norms gives t² ≤ (B + 0.065² U + 0.835² V)/(B + U + V). We use upper B and lower U,V for each bin combination. Because V can increase this ratio when it is below 0.835², also take the maximum with 0.835². The same logic covers U. Bins are 0.1 years, widened by a full step on each side. A second check removes any single mark and uses 0.25-year bins.
* For outcome correlations a and b, the two-predictor R² is (a² + b² − 2tab)/(1 − t²). Its maximum on the enclosing box occurs at a corner by separate convexity. Use signs from the plotted trend lines and 0.005 rounding tolerance. No joint nonlinear age model or additional covariates are covered.

## Potential overlap

For the 370 paired cases, removing k unknown rows can decrease the retained mean difference by at most s√(k/(370 − k)). This follows by bounding the between-group variance by the total variance. A sample SD upper-bounds its population-denominator counterpart. MSE saved relative to copying the donor is 2g times the retained mean minus g².

For the post-score recalibration from the 75 pairs, allow g in [0.515, 0.525] and take the worse endpoint at 0.525. Allow m as low as 0.4435 and s as high as 0.3585. After any 75 exclusions the retained mean must still be at least 0.262737 kb, barely above 0.525/2. At 76 exclusions the argument no longer works. Neither the original 0.60 rule nor the coarser supplemental summaries alone give this guarantee. This conditional calculation only addresses possible duplicated cases between reports. It cannot create an external trial or remove publication and selection biases.
