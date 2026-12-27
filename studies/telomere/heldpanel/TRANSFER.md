# Can both signals travel from cell lines to tumors?

A separate local plan after the panel test passed, before scoring the two external datasets below. We know both papers and their broad patterns. The first table is public and sorted by biology. Its first two examples, the marginal distributions and the class balance have been visible. These are exploratory retrospective transfers.

## Liposarcoma with measured activity

Use Table 1 in [the 2013 study](https://doi.org/10.1158/1541-7786.MCR-13-0013). Of 32 tumors, omit the six with uninformative TRAP. Do not infer them from RNA or the composite classification. C-circles above the reported detection floor count as present. Retain only whether an activity assay was positive and the ordering of relative telomere length. In the 943 primary lines map positive or low positive activity to one. Repeat with low positive activity treated as negative. Never use the telomere maintenance category. Fit new models on the source to match accessible measurements. This cannot validate the original continuous coefficients.

## SDHB-deficient tumors with RNA as a proxy

From [Flynn et al.](https://doi.org/10.1038/s41467-025-57595-y) take only measured C-circle results (including low) and log2 tumor vs blood telomere content. Merge by tumor ID with TERT expression in Figure 4c. Use Wu Figure 4E for TERT RNA in the eligible source lines, joining by exact name. RNA abundance is a different measurement from enzymatic activity. Check the proxy in the source with outer category folds. Count each patient equally in the destination by using the lexicographically first eligible tumor per patient. As a sensitivity use all eligible tumors and resample patients intact. On the 77 patients with content and labels, also replay the exact frozen matched-normal map from the earlier childhood cancer study, without RNA, normalization or refitting.

## Shared rules

In each two-input transfer use within-batch midrank fractions (rank minus one half, divided by sample count) separately for content and any continuous RNA measure. This uses unlabeled test measurements as a batch. Retain a binary activity call as binary. Fit on the cell lines only. Refit each single and both using the original fixed slope penalty of one. For the proxy's internal check, rank each training and held group separately. No outcome-based alignment. For each destination report AUC, Brier, mean predicted and observed positivity, and log loss. Include the source prevalence and the unattainable best constant for the destination. Resample whole tumors (patients for Flynn) 4000 times for paired fixed-prediction differences. Skip and count single-class draws for discrimination. Score all comparisons, even where clinical frequencies differ. No threshold optimization.

Only call added value replicated for a given pair of inputs if both Brier gains exceed 5%, both lower paired bounds exceed zero, and both AUC differences are positive there. Keep the proxy separate from direct measurements. A change of tissue, case mix or assay can break calibration. This tests simultaneous prediction only.
