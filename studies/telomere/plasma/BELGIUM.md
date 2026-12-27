# Can the cell link travel to another lab?

Added after finding a new public reference, before scoring the plasma, reference or
child comparisons. [Mahieu et al.](https://doi.org/10.7554/eLife.111391) published
491 age and cell-length triplets. Study background, headers, counts and the prior
Aubert work are known. No estimates of test error were used. This is retrospective.

1. Repeat the all-age SHIFT comparison transporting each Aubert fit to Belgium,
   using the same age basis and omitting sex everywhere because it is unavailable
   in this test. Hold the reference models fixed on the new site. Use 4,000
   two-population refits, point scores and single test deletions. In addition to
   each regression already specified, compare against age-only local fits using
   the other Belgian donors, a broken line at 1 and 18 plus a flexible age spline
   (linear knots at 1, 5, 12, 18, 30, 45, 60, 75 years, ridge 1). Compare the
   same flexible local model with granulocytes added. Local fits are separate
   point stress checks and have access to the new site.
2. To destroy personal matching without mixing generations, sort on age stably
   and pair successive neighbors. Leave the last donor out of this check if odd.
   Score differences in lymphocyte length within pairs. Compare the shared-shift
   prediction with its own age-only fit. Compute the exact one-sided random-swap
   tail for the number of pairs where correct pairing has lower total squared
   error than exchange. Exclude ties. Require at least 70% correct among non-ties
   and a tail below 0.01. Report performance for ages below 18, 18 to under 60,
   and 60+ as descriptive checks.
3. Distinguish benefit of the linked **measurement** from benefit of the proposed
   **equation**. Require 5% lower raw and centered RMSE than external age with
   positive lower bounds, positive deletion gains, 5% lower raw error than both
   local age-only fits and the pairing checks to support the measurement. Require
   the same margins on all external same-input controls and 5% lower raw error
   than the local linked comparator to favor the equation. Require both training
   preparations to agree. They share an evaluation sample.
4. Stress the measurement finding with unknown additive error on both held-site
   readings, independently up to d kb in either direction for each individual.
   Hold age and source fits fixed. Find the largest common radius guaranteeing
   lower raw squared error than the frozen age-only rule for every admissible
   perturbation. This is a deterministic sensitivity radius. No assumption about
   actual assay accuracy, joint error, sample independence or population coverage.
   Neither the molecular mechanism nor change over time can be inferred here.
