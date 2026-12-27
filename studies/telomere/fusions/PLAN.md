# A physical junction, a biochemical assay and a blood sample

Retrospective, unranked. This local plan precedes our scores, after reading the papers, checking joins, class counts, columns and missingness. It is neither a public registration nor a blind test. The published association is known. We used related Lee samples in earlier repeat analyses. No pooling of those results with this check.

## Primary test

Use the 95 unique tumors shared by the published fusion table, Figure 2C and the C-circle reply table. Predict the binary C-circle assay in the other tissue in both directions. Treat these directions as two requirements, never as independent replicates. No target calibration. Use standardized logistic ridge with unpenalized intercept, penalty 1 on the summed loss, training-only median imputation. Refit each comparison from scratch.

* Content plus context includes log2 tumor/normal telomere content, purity, ploidy, log coverage, chromosome 9 endogenous signal, ATRX/DAXX truncating and other alterations, and presence of telomerase-associated alterations.
* Strong control adds nine singleton repeat distances, telomere insertions and breakpoints. Exclude learned ALT labels and probabilities.
* Full adds inward and outward fusion rates. Compare with total alone added to the strong control, and report the two rates alone. Use log(1 + 100 rate) for directional and total rates, log(1 + count) for counts.
* Require lower Brier loss in both directions against both refitted controls, positive lower paired 95% bounds vs strong control, no AUC loss and improvement over 95% of paired swaps of the two added columns together between adjacent test tumors in strong-control risk order. Also show a training-and-test resampling check. Do not promote an ablation after a primary failure.

## Does it travel into blood?

Use every PCAWG tumor with a matched whole-blood sample. Predict blood log(1 + 100 total rate) in five held-out donor folds balanced by histology. Baseline ridge with intercept, histology, age, sex, log coverage and chromosome 9 in both specimens, tumor purity, ploidy, telomere content and mutation indicators. Add tumor total and directional rates. Compare squared errors. As specificity checks, exchange the tumor fusion block within held-out histology in nearby baseline-risk pairs and repeat prediction for blood chromosome 9 with that predictor removed. Check matched tissue instead of blood separately. In the eight newly sequenced glioblastomas assess rank correlation with blood and serum by exact permutation, including the chromosome 9 comparator. These are supporting diagnostics. No inference of tumor DNA fraction or clinical accuracy.

## Could the source explain apparent separation?

Use the six whole-blood sources from the paper's training comparison. Retain zero rates. Check the rank of the project design with and without the source-group indicator. Leave out one project per group in every combination. Fit logistic ridge with equal total weight per training project, comparing coverage and chromosome 9 alone, fusion rates alone and both together. Score balanced Brier and AUC on each held-out pair. This is a stress test of summary features, not a reconstruction of the original classifier. No new cancer diagnoses. Keep the benchmark rankings frozen.

Use seed 4401, paired percentile bootstrap (at least 2,000 draws for fixed predictions), and at least 1,999 exchanges. Report conditional intervals as such. Score once, keep failures. No inference about activating telomerase, polymerase fidelity, longer life or intervention safety.
