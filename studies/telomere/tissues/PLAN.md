# Can two accessible tissues help estimate a third?

Local plan, 2026-12-25. Written after reading the GTEx study, checking the table schema, positivity, tissue counts and pairing coverage, before fitting or scoring these models. This is retrospective analysis of public data with known positive cross-tissue associations. There is no external registration or blind collection.

## Split and target

Use eGTEx TQImean in natural log units and GTEx v8 public age band, sex and Hardy death category (unknown separate). Keep all samples from one donor on one side. Test if the first byte of SHA256 of UTF-8 "telo-pair-1/" plus the public participant ID is below 128. Use the other donors for fitting. Use no test readings for normalization or fitting. Use one blood and one skin sample, preferring lower leg to suprapubic, and predict each available target among transverse colon, pancreas, lung, esophageal mucosa and stomach. Reject input and target on the same assay container, including either skin site. Use identical eligible people per target for all models. This tests the reconstruction of a missing measurement, with its tissue and assay container known.

## Models

Fit a common nuisance model on the eight tissues from training donors only. Use tissue-specific intercept, linear age band, sex, death categories and a shared regularized container offset (penalty 10). Express residuals in training tissue SD units. Treat a mean of one or two accessible residuals as the donor state. For each target borrow the slope mapping this state to standardized internal residuals from the other four tissues only. Give each training donor equal mass across those pairs. Use the same procedure for each single input. Only this slope is transferred. Target-specific nuisance calibration uses training observations of that target.

Compare with the nuisance fit alone and with separate refits for each target using blood, skin or both. Use ridge and select penalty by five inner donor folds (recompute all nuisance parameters inside each fold). Include a second two-input control allowing squares and interaction. Compare a refit on the other measured channels with the same features available in each comparison. Measure usefulness of adding a second tissue separately from usefulness of the shared model form.

## Score and decision

For each method, compute mean squared log error within each target divided by the corresponding nuisance MSE. Average these ratios across five targets before computing relative reductions. Resample whole test donors 5,000 times with replacement, preserving all co-measurements and recomputing denominators. Report paired percentile 95% ranges conditional on fitted models. Also give unscaled errors and individual tissue results. No inference on the rank of small differences.

Call the pair useful here only if it lowers mean normalized MSE by at least 5% versus nuisance and the lower bounds are positive against nuisance, both transferred single-source models and both target-specific single-source controls. Require a positive point gain over nuisance in at least four tissues. Only report a shared-model advantage if lower bounds also exceed zero against both direct two-input controls. This is a conjunction, with exploratory tissue breakdowns. These thresholds do not establish mechanism, future aging, cancer risk or generalization to another cohort.

Stress tests, reported regardless of sign, repeat without any container correction, restrict to three distinct containers, and omit one tissue at a time. As a specificity check replace each blood and skin residual with a different test donor's within the same source tissue and container, averaging over possible replacements, and report on the matched subset. Never use a hidden tissue to predict another in the test group. Preserve null results and the official benchmark.
