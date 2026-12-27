# Can we detect a link at all?

Post hoc diagnostic prompted by the failed paired tests. Written after observing the paired scores and checking gene availability, before fitting or scoring these within-tumor comparisons. Do not reinterpret an outcome as a second primary test. All previous tumor sets are reused. The 240 tumor arrays from GSE36376 are new for this comparison. Use them without non-tumor tissue. No paired assignment is needed.

Keep the same source and sites. Mask POLE and POLD1 individually in tumor, retain the other polymerase. Fit separate ridge models at penalty 0.1, using the same site ranks and source standardization. The core model includes the four original tumor modules and the other polymerase. A stronger refit includes individual proliferation genes instead of their average plus MCM3 through MCM7, CDC45 and GINS1 through GINS4. Compare two additions separately and jointly to the stronger model.

* The six shelterin RNAs.
* Five polymerase partner RNAs (POLE2, POLE3, POLD2, POLD3, POLD4). POLE4 is absent in the discovery annotation.

Require both additions to face each other as a control. Check held-out error against leaving out each group in turn. Estimate uncertainty with 1,000 paired participant resamples refitting the source. For each block, use 500 random replacements matched within the source on abundance, dispersion and correlation with the mean proliferation rank, then 500 permutations reassigning just that block to other test tumors. Recheck at penalties 0.01 and 1. For any suggested improvement require the lower 95% bound above zero in the fresh cohort and at least two other cohorts, benefit at both alternative penalties and both tail estimates at most 0.05 in the fresh cohort. Examine the separate gene directions. A within-sample positive could reflect transcriptional co-regulation or assay artifacts. It would not show fidelity, chromosome protection, survival, or intervention benefit.
