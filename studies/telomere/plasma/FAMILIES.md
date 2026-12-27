# The first new table, without family identifiers

[Sande et al.](https://doi.org/10.1172/JCI181659) report 166 people in 146
families. Their Figure 1 workbook has 70 patient rows with a single age field and
two cell measurements, four missing granulocyte readings. The table has no family
key. This addendum follows BOUNDS and precedes the first scores in this sample.
Only use the paired workbook rows. Never attempt reidentification or a cross-study
join. The cohort was selected in part for short lymphocyte readings. Treat studies
as distinct publications, not guaranteed disjoint individuals or future data.

Run the BOUNDS comparison holding out one person. Its intervals assume independent
people. As an additional specificity check, pair adjacent ages as in BELGIUM and
use the prespecified equal-preparation, half-weight rule, *before* subtracting any
mean error. A global constant cancels within a pair. Require 70% favorable exchanges
and a fair-swap tail below .01 for the same pairing diagnostic, with dependence
and non-identical ages as limitations. Report the local age fits and local ridge
with the measurement and calibrated slopes learned elsewhere. No claim that the
fixed rule is superior without beating the statistical controls using the same input.

## Can missing family membership reverse the conclusion?

Even if every excess member of the full cohort is in this subset, there are at most
20 people in excess of one per family. Check the largest calibrated squared error
across every partition with that constraint, holding out whole families. Let r be
errors centered over the entire table. Each block of size k has its own residual
sum s. Calibration outside the block gives errors r + s/(n−k) inside it. The extra
sum of squares over the centered sum is (2/(n−k) + k/(n−k)²) times s², added over
blocks. This formula uses centering for an identity, never for fitting.

For maximum error the blocks can be contiguous in sorted r. At a maximizing
assignment, order blocks by the derivative of their quadratic at the assigned sum.
An inversion can be swapped to raise the linearization, which by convexity also
raises the objective. Tied derivatives allow ordering by swapping at no loss.
Dynamic programming over sorted prefixes and excess members gives a sharp upper
bound on each rule's loss. Compare the largest of the four bounds, and separately
the equal mixture, to the test-fitted age-only minimum in BOUNDS. The minimum is
fixed across partitions. This extra check concerns finite-sample error, not population
uncertainty. The original gates remain in force.
