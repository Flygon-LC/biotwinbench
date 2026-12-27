# After the first scores

The shared-change model missed the primary conditions and lost to a free slope.
The family forecast improved on average and reversed under deletion. The stress
panel admitted both positive and negative gains. The following are exploratory
diagnostics. They cannot change those decisions.

1. Compare the error of copying the other change against zero over wider chart
   tolerances. Use an independent ratio optimization as a cross-check. Calculate
   the smallest horizontal tolerance at which copying can lose.
2. The surgery study's Fig. 4 reports **absolute** changes by BMI loss. Despite
   the separate labels, sorted change values are within 0.006 kb of Fig. 2.
   Conditionally treat both as depicting the same values, allowing 0.01 and
   0.02 kb discrepancies. Require paired changes to be in the same weight-loss
   group. Keep all feasible patterns, without assuming a shared ordering.
   Refit linear models for the two group means with baseline BMI and its square,
   with and without the additional change measurement. Estimate the best
   assignment-independent floor on the fraction of variance in one cell change
   associated with the other after adjusting for these controls. Calculate
   how large a shared measurement shift would need to be to explain the entire
   remaining positive covariance if the two true signals were unrelated.
   This measures sensitivity under assumed independent additive noise, with
   no empirical limit on that noise.
3. Check the two CD14 charts subject also to the overlapping subset in Fig. 5,
   and if supported, Fig. 6. The primary bounds continue to use all assignments.
4. For the small family forecast compare a regression of change on the starting
   value with a regression on both starting values. Report sensitivity to ridge
   strength, including the mean-change limit. Compute exact conditional family
   resampling alongside the Monte Carlo intervals. Do not select a new winner.
