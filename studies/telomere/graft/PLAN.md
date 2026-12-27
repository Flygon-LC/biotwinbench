# Does blood telomere length follow the donor?

Retrospective test drafted December 25, 2026. We saw the published studies, paired means, supplementary tables, plots and source discrepancies before specifying this analysis. This plan precedes scoring and is local, with no independent registration. This is an observational research diagnostic, with no clinical application.

## State rule and early check

Use a simple displacement model in kilobases. Start at the measured donor level and subtract the mean 0.60 kb donor–recipient difference reported for 46 allogeneic recipients in the 2000 paper DOI 10.1038/sj.bmt.1702144. No refitting of this rule. Assume no subsequent widening of the mean gap. Compare with carrying the donor measurement unchanged and with a free regression.

Compute the expected empirical error from BMT CTN 1202 summaries. At three months use Lai et al. (75 pairs, Southern blot) with their reported mean difference in preference to subtracting rounded means. Bound against best-fit linear predictions using either person's age and donor length separately. Stress the displayed SDs and correlations by half their last digit, without assuming independent errors. Use TeSLA as an assay sensitivity. In Gadalla et al. (370 paired readings) use mean and SD of the paired difference directly and compare with the best constant subtraction. These reports can overlap and count as one source. They are the time-ordered check. No individual predictions are claimed from summary moments.

## Long-term check

Khan et al., DOI 10.3324/haematol.2026.301485, Table 1 and supplemental Table 2. These are simultaneous paired readings 7–46 years later. Use absolute Flow-FISH lengths from the recipient-age row and the donor's own row. Ignore classifications. No disease, treatment, genotype or outcome variables. Use Table 1 age at sample and sex for both, elapsed years, and published normal medians for age. Do not infer transplant-time readings. No claim of long-horizon forecasting. The transplants predate the BMT CTN cohort.

Primary target is total lymphocytes. Secondary target is the equally weighted mean squared error over four subsets (naive T, memory T, B, NK). Suppress all paired records from reports. Hold out a complete pair and refit including scaling and penalty selection. Tune ridge per endpoint on training only by inner leave-one-pair-out at 0.001 through 1000 in decade steps on mean squared loss. Fit both linear and quadratic models. Compare the fixed displacement to

* the training mean, unchanged donor length, linear regression on matched length and a training-only fitted constant gap,
* a refitted baseline with ages, sexes, elapsed years, age at transplant for donor and recipient and both normal medians for the target,
* baseline plus the matching donor reading, and baseline plus all five donor readings.

Check specificity by substituting each of the five other donors closest in age to the true donor (ties by printed order) at prediction time in the fixed rule, averaging squared errors. Check a shared-state alternative for the four subtypes. Use total donor lymphocytes plus the difference between the donor's normal subtype and normal total medians, minus the same 0.60 kb. Also refit baseline plus donor total alone and ask whether adding the matched subtype helps.

Summarize paired error reductions with 10,000 fixed-prediction pair bootstrap resamples, worst deletion, bias and RMSE. Repeat after excluding discrepancies and using alternate recipient rows. Check split across earlier vs later elapsed years using median and keep ties together. Retain negative comparisons. A convincing total donor signal requires at least 10% MSE reduction with positive paired lower bounds for both fixed and refitted matched rules against both demographic families and fixed over age-neighbor substitution. Require direction in each time group and after exclusions. Cell specificity requires positive lower bounds for matched over the shared-state alternatives, including both refits. Model superiority additionally requires positive lower bounds over matched regression, refitted gap and both all-input refits. Same person is never in both sides of a pair split by design of printed pair IDs. We cannot rule out shared families or repeated donors across IDs.

## Source safeguards

The supplemental total gap and SD do not match the narrative. Flag differences between Table 1 ages and supplemental ages, disagreement between the two prints of a recipient's absolute readings, or disagreement between donor normal medians and those in the repeated donor-age row. Also flag the donor whose total in Figure 1 differs from their printed donor row by about 1 kb (position 28 of 30 in Figure 1). Keep the supplied table intact. Verify identities and row counts. Retain no identifiers in public outputs. Compare only at the aggregate level and make discrepancies prominent even if results look strong.
