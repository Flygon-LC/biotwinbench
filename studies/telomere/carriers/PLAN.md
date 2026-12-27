# When do common and rare telomere associations travel together?

Local retrospective plan, 26 December 2026. We have read the papers, including reported conclusions, the table headings, control counts, availability and short cells. We previously studied other associations in the All of Us table. Neither full cross-cohort score nor model comparison was computed before writing this. This is not a private holdout or external registration.

## Prediction

Use Niewisch et al., Appendix Table C, counts out of 138 DiscovEHR and 203 UK Biobank carriers of heterozygous deleterious germline TERT variants, with 160,680 and 457,261 respective controls. Forecast each crude proportion given its local control count and the corresponding carrier and control counts in the other study. Predict each direction separately. No participant records, causal effects, lifetime risks or age-adjusted claims. Only use the third table in the appendix. The target is a recorded diagnosis in this study, not an incident clinical outcome.

Use the crosswalk below. The first column is the zero-based Table C data row. Last column gives All of Us phecodes. Collapse approximations using inverse variance weighted log odds associations without assuming the result has an independent standard error. Use EUR PGS and EUR residual telomere associations in Nakao et al. Table 4 to match sample definitions. Use complete mapped rows. Do not fill a missing code from another endpoint. Exclude aggregate pulmonary disease, cytopenia and solid tumors, diagnosis codes with no adequate match and MDS nested in hematologic malignancy. Report overlaps, approximations and loss of endpoints.

~~~text
2 lung fibrosis 502
3 liver liver 571
5 blood aplastic 284
7 head mouth 145 149.1 149.2 149.3
8 digestive upperGI 150 151 159.2
9 digestive colon 153.2
10 digestive rectum 153.3
11 liver hepatobiliary 155 157 159.3 159.4
13 lung respiratory 165
14 bone connective 170.2
15 bone bone 170.1
16 skin melanoma 172.11
19 female breast 174
20 female gynecologic 180.1 182 184
21 male male 185 187
22 urinary urinary 189
23 head eye 190
24 head nervous 191
25 endocrine endocrine 193 194
27 skin skin 172.21 172.22
28 blood hematologic 201 202 204 200
31 bone osteonecrosis 733.4
32 bone fractures 800 801 802 803 804 805 807 819
33 blood immune 279.1
~~~

## Comparisons

Start at local control log odds, using half an event and half a nonevent as smoothing in each population. Keep a no-change control. Include a fixed direct transfer of the smoothed log odds ratio in the other study. Refit binomial models on other organ groups in the destination cohort, leaving each whole group out. Include a constant offset adjustment alone. Fit a case mix model with intercept plus destination and source control log odds, solid cancer indicator (rows 7–27), an indicator for common telomere syndrome manifestations (fibrosis, liver, aplastic anemia), and head/neck or hematologic malignancy indicator. These are strong controls informed by the clinical paper. Add source log odds ratio alone, or both negative All of Us coefficients alone, or all three terms. Include each All of Us term separately on top of the source model. Include a flexible comparator with squared log odds terms for the source association and both control rates plus source association times solid cancer indicator, with and without both All of Us terms. Coefficients can have either sign. In each training split standardize nonconstant features and choose ridge penalty from 0.1, 1, 10, 100, 1000 by inner organ holdout using total deviance. Intercept is unpenalized. No test counts enter features or fitting for their own group.

A paired forecast of primary interest is whether the two population telomere associations add information to rare-variant transport. Compare full to source model, flexible full to flexible source, and full to case mix, population-only, fixed direct transfer and local control rates. Separately ask whether rare-variant transport adds to case mix alone. Require at least 5% lower total binomial deviance, positive paired 95% ranges and gains after deleting each organ from scoring in BOTH directions against each required comparator. Require a one-sided shuffle P below 0.05 in each direction for both the full versus source comparison (permute both All of Us terms together) and the separate source versus case mix comparison (permute the source association). Use 999 random permutations within solid cancer versus other diagnoses, with refitting using observed outer penalties held fixed for computational economy. Compare randomized gain to the observed gain under those same penalties. This is a descriptive specificity check. Uncertainty is a paired resampling of organ groups 10,000 times with predictions fixed, not independent sampling of individuals. Both cohorts share endpoints and the same research team. Sensitivity checks include refitting without lung outcomes, absolute percentage point error and omitting the three syndrome manifestations. Preserve failures. The exercise does not test any intervention.
