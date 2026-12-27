# Can one calibration number transfer a cell link?

This extension follows the first scoring run. The Belgian result showed strong
within-age matching and a large lab offset. In the small DC group, getting the
average closer hid poor individual results. Belgium and DC are now exploratory.
The new test is [Lawal et al.](https://doi.org/10.3324/haematol.2025.288522).
Its published findings, paired structure and column descriptions are known.
The following choices precede scoring in this study. There is no external registration.

## Prediction and design

* Use the latest recorded measurement per person in the RUNX1 study, sensitivity
  using the earliest. Keep family prefixes together. The article reports 23 families.
  Audit this versus the table. If unresolved, also hold out shared variants as
  larger blocks and disclose the limitation. Exclude no family for unusual values.
* Start with the age trajectories learned in SHIFT on each full Aubert preparation.
  Include sex where available. Subtract the mean signed prediction error learned
  **only from other blocks at the new site**. This needs a local calibration sample.
  With the cell link enabled, use the shared departure model. For the matched
  control disable that input and refit the offset. Also give each free-slope
  reference regression its own offset. Include a direct copy, an offset-only copy
  and locally refitted age and sex ridge models with and without granulocytes.
  Use the SHIFT age basis for local ridge, population SD and penalty 1. As a
  flexible control add knots at 5, 12, 30, 45, 60 and 75 years. No choice between
  references by performance. No overlap between this test and the source papers
  is known. Within each block every person has equal weight.
* Primary comparison in the new study uses RMSE in kb and the same errors after
  centering. Resample the reference and target independently 4,000 times, sampling
  target blocks with replacement, keeping copies together in refits. Check deleting
  any one block and refitting calibration. For specificity reassign granulocyte
  **residuals** around their frozen age and sex path within blocks 4,999 times
  plus the original matching. Report losses among all people and among relatives
  with a possible exchange. This is a stress test, not a conditional randomization
  guarantee. Also report the raw comparison without local calibration.
* Require at least 5% RMSE gain with positive lower paired 95% limit on both metrics
  against every age-only control, positive gains on deletion, and at most 5% equally
  good or better reassignments to count a robust measurement result. Require the
  same gain and stability tests against all comparators using granulocyte readings
  to prefer the shared-shift **equation**. Require both reference fits. Keep the
  earlier decisions and all failed contrasts. Family and variant analyses are
  overlapping checks. A cell count, DNA copying accuracy or rate of aging cannot
  be deduced from this blood measurement.
