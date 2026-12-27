# Holding out whole pairs when the charts are separate

[Results](README.md) · [Study extension](PRESS.md) · [Computation](../../../biotwinbench/simulators/telomere_relay.py) · [Numerical checks](../../../tests/test_telo_relay.py)

[Boettcher et al.](https://www.blutspendezurich.ch/fileadmin/downloads/Wissenschaft/Publikationen/2020/2020_BoettcherWilkSinger_et_al_Blood_2020.pdf) give ages in Figure 2B and paired relative length measurements in Figure 6A. We use the two age histograms and the length pairs separately. No participant linkage is needed. We assume that the panels refer to the same 42 donors and 42 recipients, ages are in completed or nearest integer years as drawn, and the donor and recipient measurements for a pair are correctly connected. A permutation within each age histogram covers any missing link, even one that would be biologically implausible.

## What the model sees

For each pair, remove both observations. Refit a shared age regression on the other 82 measurements. For the adjusted model, first subtract a fixed multiple of the training mean from donor readings and add it to recipient readings, then refit. Reverse the adjustment on the two predictions. Neither fit uses the held-out outcomes. The relative half-gap is k = 0.52 / (7.40 + 6.88). The first test uses a straight line with an intercept. Stress tests allow an extra column, either the positive part of age minus 60 or age squared. All fits are ordinary least squares. Both members count equally in the loss.

The unknown assignment changes the answer. We bound the improvement from below simultaneously over all possible answers. We can use moments of the full outcomes to certify a score, just as in ordinary evaluation. No such moments are supplied to the prediction rule.

## Deleted residuals

Let N = 84. Let y be the readings, h the vector of donor (+1) and recipient (−1) labels and H the full-sample least-squares projection. Put M = I − H and m = Mh. Use inner products divided by N and the associated root mean square norm. In a formula with block subscript i, use the usual two-entry vector and ordinary matrix multiplication.

Write Kᵢ = (I₂ − Hᵢᵢ)⁻¹ for the two rows of a candidate pair. For a linear fit with residual e = My, the deleted prediction error on that pair is Kᵢeᵢ. This follows by writing the deleted normal equations as the full equations minus the contribution of the two rows. We check invertibility for every possible pairing. Define a = k mean(y), and tᵢ = mean(y outside i) / mean(y). With the correction, the error becomes Kᵢ(eᵢ − a tᵢ mᵢ). Centering gives ‖My‖ ≤ σ, the population SD of the observed y values.

Let K be block diagonal with blocks Kᵢ and T be block diagonal with blocks tᵢ I₂. The exact decrease in mean squared error is

    Δ = 2a ⟨y, M T K² m⟩ − a² ‖T K m‖².

The treatment of tᵢ as a multiplier of the whole residualized role vector **within fold i** is essential. Each training fit has its own multiplier.

## A bound that uses each age exactly once

The quantity g = 2⟨y,h⟩ is the difference between the two means. Put δ = (T K² − I)m. Then

    M T K² m − h = Mδ − Hh.

The terms on the right are orthogonal and both have zero mean. For any v in the column space of the design, ‖Mδ‖ ≤ ‖δ − v‖. We use the projection of the average δ for each age over all possible partners, evaluated at t = 1. This is only an algebraic aid. It does not depend on knowing a partner. Another valid choice is zero, with a wider bound.

For each possible donor age j and recipient age l, calculate their two-row K and m. The full fitted age design depends only on the multiset of ages. The resulting two-entry squared error of δ − v is convex in t. Evaluate it at the two endpoints of the known range of the 42 training-mean ratios and take the larger. This creates a square matrix of conservative costs. Maximize their sum over all one-to-one age pairings using linear assignment. Divide by N to give U. No assignment need be saved. Independently maximize the cost ‖Kᵢ mᵢ‖₂² and multiply the resulting mean by max(t)² to give V. Allowing different worst cases can only widen the bound. Set

    ε = sqrt(‖Hh‖² + U)
    L = max over possible pairs of the largest eigenvalue of Kᵢ squared.

Cauchy–Schwarz on the centered y vector gives

    Δ ≥ a (g − 2σε − aV)
    MSE of the unadjusted age model ≤ L σ².

Divide a positive lower bound by that upper bound. A negative lower bound proves nothing about the direction. The assignment step tightens an earlier valid calculation that used either all row maxima or all column maxima with v = 0. That gave 1.82% for the linear fit. Neither calculation changes a prediction.

| Age basis | Lower bound on absolute MSE saved, T/S squared | Guaranteed percentage saved, rounded down |
|---|---:|---:|
| Linear | 0.00255 approximately | 2.32% |
| Linear with a bend at 60 | 0.000731 approximately | 0.21% |
| Quadratic | −0.000268 approximately | Undetermined |

For the line, ε ≈ 0.11118, V ≈ 1.08639 and L ≈ 1.44102. This is numerical evaluation of an inequality, with floating-point arithmetic and chart reading assumptions. It is not an estimate of sampling uncertainty.

## Stress tests

* Remove any length pair, any one donor age and any one recipient age. Enclose the possible training ratios over the remaining samples, then take componentwise worst ε, V and L over the age deletions. Apply the common bound to each length deletion. The linear reduction remains at least 1.67%. This is a nested deletion check, with 40 training pairs in each prediction.
* Allow every plotted length to move independently by up to 0.001 T/S. The SD can increase by at most that amount by the triangle inequality after centering. Allow the gap to fall by 0.002 and widen both the training and pooled means before taking ratios. The gain bound is concave in a so take the worse endpoint. The linear absolute floor stays above 0.00245 T/S squared. This covers modest digitization error, not laboratory uncertainty.
* A constant downward shift of the donor readings with the opposite shift in the recipients preserves all paired means. For a reduction of the group gap between zero and its current size, SD cannot increase. The linear certificate remains positive if the group gap shrinks by less than 0.1078 T/S under this specific distortion. An arbitrary differential batch effect need not obey this model.
* At the observed means, with linear age and the same scale convention, every positive half-shift fraction below 0.1894 has a positive floor. The particular coefficient does not identify a mechanism. A locally fitted group offset can do better.

## A separate check for an arbitrary decreasing age curve

For a pooled least-squares age fit f with intercept, centered to mean zero, put t = ‖f‖/σ. The fit is a projection onto a cone, so its MSE is σ²(1−t²). Project h onto the nonincreasing age cone by pooling adjacent violations and let q be the norm of that projection. Then ⟨h,f⟩ ≤ q‖f‖. The maximum group gap modeled this way is 2σq. Treating donors as preceding recipients in every age tie maximizes the possible contrast by the rearrangement inequality. With independent ±1-year uncertainty, order each donor at the youngest end and each recipient at the oldest end, again favoring donors in ties.

For a common correction magnitude a fitted on the pooled scale, the fractional MSE gain is bounded below by (B − Ct)/(1−t²), with B = a(g−a)/σ² and C = 2aq/σ. When B > C the minimum is (B + sqrt(B²−C²))/2. Refitting the age curve after correction can only improve the pooled fit. This calculation is in-sample.

At the printed ages the ceiling on the age gap is 0.1174 T/S, or 0.1484 rounded up with favorable ties, below the observed 0.1949. At ±1 year the ceiling widens to 0.2154 and the sign is unresolved. The pooled bound with favorable ties is also inconclusive in 40 of the 42 conservative single-pair deletion checks. This sensitivity is different from the linear held-out test above.

## Why we cannot claim a person-specific match after age adjustment

The raw pair correlation is 0.743. To remove it by adjusting for one variable, the two correlations with that variable must have product 0.743, so the product of their squared correlations must reach 0.552. The age panels alone do not exclude this. As a mathematical stress case, arrange donor ages in reverse order of the sum of the two standardized lengths. This would yield partial correlation about −0.20. Under a random assignment the expected product of the two age correlations is 0.743 / 41, leaving the average partial-correlation numerator positive. Both signs are therefore possible given just those panels. These hypothetical assignments ignore additional strata. Neither is an estimate of actual ages.
