# Nonlinear comparison for ten-year mortality

This is a retrospective sensitivity analysis. We chose the following design before
running these tree fits. Earlier work in these surveys informed the design.

Use the same eligible participants and unweighted ten-year Brier error as the
main comparison. Train in 1999–2000 only. Evaluate the frozen fits separately in
2001–02 and 2003–04. Refit each set of inputs from scratch.

| Name | Inputs |
|---|---|
| routine | The 17 original predictors in the survival analysis |
| cystatin | Routine plus cystatin C |
| cardiac | Routine plus NT-proBNP and troponin T |
| joint | Routine plus all three markers |
| joint_ts | Joint plus blood telomere T/S, tested only in 2001–02 |

Fit a direct binary outcome using logistic gradient boosting. Learn up to 32
bins per feature in the fitting rows only. Use order statistics at 1/32 through
31/32 of the sample, rounding indices down with zero-based indexing. Remove
duplicate cutoffs and the minimum. Send values at a cutoff to the upper bin.
Start from the training event fraction, clipped to [0.000001, 0.999999].

At each step grow a tree up to three splits deep with at least 35 observations
per leaf. For the sum G of observed minus predicted events and the sum H of
Bernoulli variances, score a node by G²/(H+3). Maximize the sum of the two
child scores minus the parent score. Require gain above 1e-10. Break ties in
column then cutoff order. Add 0.05 × G/(H+3) to the log odds in each leaf.

Select 30, 60 or 120 trees separately for each input set by pooled out-of-fold
Brier error on training participants, preferring fewer trees on ties. Use the
same groups as the earlier survival analysis. Assign a permutation of the
sorted unique (stratum, sampling unit) keys modulo five using NumPy's default
generator with seed 905. Refit on all training rows. No tuning, binning or
recalibration uses later outcomes or later predictor distributions.

Compare cystatin, cardiac and joint against routine, joint against each smaller
added block, and joint_ts against joint. Report the comparator's Brier error
minus the larger model's error, also as a percentage of comparator error.
Positive values favor the added inputs.

Use 2,000 paired replicates per test survey with predictions fixed, drawing
from a single NumPy generator seeded 36681, in chronological order. In each
stratum with n distinct sampling units draw n−1 units with replacement and
scale their counts by n/(n−1). Leave singleton strata fixed. Resample the same
units for all models in a comparison, computing the participant mean using
the replicate's total weight. Take 2.5th and 97.5th percentiles separately for
differences and percentage reductions. The intervals omit fitting uncertainty
and multiple comparison adjustments. They describe these test samples and
cannot establish a biological mechanism or population-level clinical utility.
