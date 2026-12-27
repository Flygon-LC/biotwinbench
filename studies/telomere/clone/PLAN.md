# Does a faster mutation clock predict which blood cell group has shorter telomeres?

Local retrospective comparison before fitting these group contrasts. We have read the published correlations and used the CML and lymphocyte data before for individual colony tests. We checked group names, counts, panel geometry, positive values and ages, but have not calculated the Uryu contrasts. No independent timestamp. Unranked.

Compare groups within the same person's sample. Estimand is log geometric mean telomere length for the first group minus the second. Rate contrast is the analogous log difference in mutation counts. Within a person and visit, dividing counts by age cancels. Hypothesis is a common negative conversion from excess log burden to log telomere length, as might occur if more cell divisions both add substitutions and erode the ends. The available metrics are proxies. No direct division counts, enzyme activity, polymerase error measurements, participant identification or causal inference.

## Two main sources and a challenge

1. Uryu et al. Figure 5c and 5d. Use all plotted clades and the comparison group within each panel. Reconstruct log group means from marker centers on separately calibrated axes. Match by panel and group position, verifying counts and labels. Never pair individual points between plots. Use the reported clock-like substitution rate (SBS1 and SBS5 per year). Count the two visits shown for the same donor as one sampling unit. Label controls distinguish the reference group, lettered clades and the reported gene groups, without using alleles.
2. Machado et al. Compare cell types from the same donor and tissue. Use reported adjusted substitution totals, grouping by Cell.type2.
3. Kamizela et al. Compare cases with and without the CML marker within donor and exact sampling age, using adjusted total substitutions. Only four people have three or more colonies on both sides. Treat this as a transfer challenge.

Require three colonies per group, two groups per panel. Equal people, equal panels per person, equal unordered pairs per panel. The unit of resampling is the person. These are cross-sectional contrasts, even when a person contributes at two ages.

## Comparisons

Use all eligible pairs. Fit the common slope by least squares through zero constrained nonpositive on one main source. Apply unchanged to the other main source. Use the mean of the two source slopes on CML. Compare with equal lengths. Then put the transported slope in as a fixed offset to each of two locally refitted controls. First use the group differences in log colony count and, where available, mean log sequencing depth. Second also add group label indicators and quadratic technical terms (difference of squared log count, plus difference of squared log depth and cross product when measured). Keep an additional model with a locally learned free mutation coefficient. Refit fully with and without the fixed offset.

Use ridge through zero on differences, scaling each column by training root mean square. Select penalty from 0.01, 0.1, 1, 10 and infinity by leaving one person out inside each training set. Never use target outcomes for training. Test by leaving each person out. Secondary comparison of the sign of the prediction and error against the free local coefficient. All forecasts pertain to a group difference, never a single individual outcome.

## Checks

Require at least 2% MSE reduction over zero, the refitted technical comparison and the refitted label comparison in both main studies, paired 95% lower limits above zero and positive gain dropping any one person from the fixed scores. Use exact enumeration of whole-person bootstrap multiplicities for the target. Report separate training-slope sensitivity dropping one source person at a time, refitting the target calibration. Require that all these point gains remain positive. Check that a gain persists with group medians, replacing means before training. For specificity, shuffle the scalar rates among groups within each panel, holding test calibration fixed. Require fewer than 2.5% of 9999 draws to equal or beat the assigned rates against the strongest control. Shuffling can also disrupt cell identity. Check the separate CML challenge without claiming a precise interval or allowing it to rescue a failed main test. A more useful predictor than a locally refitted rate needs a separate positive interval against that model.
