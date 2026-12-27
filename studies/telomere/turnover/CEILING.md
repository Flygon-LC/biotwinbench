# Can a published correlation rule out a useful model?

This is a post-score diagnostic. We had already seen the Baltimore paper,
the figure and earlier TeloBench results on the two-assay study. The
five percent margin comes from the original measurement plan. This
calculation cannot reverse any study decision.

## The bound

Suppose a paper gives the ordinary sample R² for a straight line with
intercept on the same complete pairs we want to score. Can we use one
measurement to estimate another? Score by leave-one-person-out RMSE,
relative to predicting the mean of the remaining people. Consider all of
the following models.

* Any fixed slope with its intercept refitted inside every fold.
* A new ordinary least squares fit on every training fold.
* Any common blend of the two. This includes simple ridge regression on
  the training-standardized input with unpenalized intercept and fixed
  penalty λ on summed loss. With training population SD, the OLS weight
  is (n−1)/(n−1+λ).

For every such model the percentage reduction in RMSE is at most

```text
100 × (1 − √(1 − R²)).
```

Therefore a 5% reduction requires R² of at least 0.0975. No individual
data or sample size is needed to evaluate the bound. The intercept and
ordinary least squares fits must use the same people as the reported
coefficient. It is a finite-sample ceiling, with no guarantee about a new
population. We make no novelty claim for this application of regression
identities.

### Proof

For the algebra only, center x and y on all n people. Write q = n/(n−1),
hᵢ = xᵢ² / Σxⱼ² and r for the full-sample least squares residual.
The leave-one-out mean errors are qy. With a fixed slope b and a
refitted intercept the errors are q(y − bx). For ordinary least squares,
the diagonal of the full hat matrix is 1/n + hᵢ. The deletion identity
gives leave-one-out errors q rᵢ/(1 − q hᵢ).

Let e denote the blended leave-one-out errors divided by q and a the
common weight on refitted least squares. Since r is orthogonal to x,

```text
r · e = (1 − a) ‖r‖² + a Σ rᵢ² / (1 − q hᵢ) ≥ ‖r‖².
```

Cauchy–Schwarz gives ‖e‖ ≥ ‖r‖. Divide by ‖y‖ and use the definition
of R². Assume positive variance in both x and y and full rank after
every deletion. The proof does not require normality. It does require
the stated scoring setup. It does not cover different splits, covariates,
nonlinear functions, a different blend in each fold or other denominators.

## Source and check

[Lin et al., Figure 1C](https://pmc.ncbi.nlm.nih.gov/articles/PMC5421624/#F1)
report four R² values for rates of change over approximately five years in
the Baltimore Longitudinal Study of Aging. We transcribe the labels and
values directly from the [published figure](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/28d4/5421624/56e5e73fd944/nihms813806f1.jpg).
The reader verifies the image hash, not the transcription. The result
is conditional on ordinary pairwise R² with one observation per person.
The regression description does not settle that assumption. We use
panel C only. The prose and some panel A labels differ. Never infer
pairwise counts from the 216-person enrollment.

We also check the formula against direct fits on both visits and the
changes in [Nettle et al.](https://doi.org/10.5281/zenodo.3929510).
Twenty men had both Southern blot and qPCR measurements. Evaluate both
directions, in raw and log coordinates. The assays measure the same
material on different scales. This is a computational check, not a new
replication of a cell-type effect. Report all cases and the best possible
common blend of zero slope and refitted OLS chosen after seeing all errors,
an intentionally optimistic comparison.
