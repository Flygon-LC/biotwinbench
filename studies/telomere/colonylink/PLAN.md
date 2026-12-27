# Can a particular class of substitutions predict relative telomere length?

Exploratory local plan, 25 December 2026. Written after reading published associations including the pooled correlation in Uryu et al. Supplementary Fig. 6, checking the distributions, sample counts, column labels, mutation totals and QC, before computing prediction errors or within-person associations. No independent registration. This is a research diagnostic, separate from the frozen leaderboard.

## A new prediction target

Given two colonies from the same person and sampling context, estimate their difference in log telomere length. A shared replication history might leave both more C to T substitutions at CpG sites and shorter telomeres. These counts have multiple sources. Neither a division rate nor DNA polymerase fidelity was directly measured. Telomerecat estimates and mutation calls come from the same sequencing data. This test cannot establish causality, aging rate, disease risk, or an intervention effect.

* Kamizela et al. (2025), [public per-sample statistics](https://github.com/nangalialab/CML/blob/099112553558356593f025a453319ab8f36775dc/data/per_sample_statistics.n834.csv). Use Length, Seq.X, nsub_adj and nsub_ctcpg_adj. Group by person, sampling age, sequencing run and the paper's BCR::ABL1 status (365 positive). Other calls are not used for prediction.
* Machado et al. (2022), [public summaries](https://github.com/machadoheather/lymphocyte_somatic_mutation/tree/97ca0dcb0b75ab36324d95438e608a0c3ae60dde). Use Telomere, meandp and Nmut_adj_as. Scale the adjusted total by the fraction of C to T at CpG among calls represented in the signature matrix. Its six mutation classes match the C and T reference calls in the public variant archive. That is only about half of all substitutions. Preserve this limitation. Check against the original unscaled matrix counts. Group by donor, tissue and Cell.type2.
* These studies have separate published sources. No identity linkage across datasets. Earlier benchmark checks used related blood data. Do not count the prior Mitchell result as independent replication of Machado.

Keep groups with at least three colonies, and keep every positive length including outliers. Work in natural logs for positive counts, coverage and lengths. Demean each variable within a group. This is a computational shortcut for the average squared error over all distinct pairs in that group, using multiplier 2n/(n−1) on the second moment. Only differences are scored. No target reading is an input. Average groups equally per person and people equally per study. No information from another study is used in training.

## Comparisons

Compare predicting no difference, sequencing coverage, coverage plus total substitutions, and coverage plus total plus the CpG count. Fit a sign-constrained model in which a larger CpG count at fixed total cannot imply longer telomeres. Compare to an unrestricted regression with the same three inputs. Add a flexible control with pairwise products and squares of the original log measurements before differencing, both with and without the CpG input. Use ridge with training second moments for scales and choose the penalty per model by leave-one-person-out loss on the training people only. Evaluate in both directions across studies. Also repeat the entire fitting process within each study, holding out one person at a time.

Use 10,000 whole-person paired bootstrap draws of fixed predictions, wins and worst deletion. Also report the gain when each source person in turn is removed and the fit and tuning repeated. The signal check requires at least 5% reduction in squared error over the total model with a positive 95% lower bound in both directions, gains after deleting any one training or test person, and positive gains against the flexible two-input model and in the within-study tests. A distinct model advantage also requires a positive lower bound versus each same-input control in both directions.

## Specificity and failure cases

1. Keep training fixed. Compare prediction with 999 permutations of the held-out CpG residuals around their training linear projection on depth and total, within each test group. Require lower loss than at least 95% in each direction. This measures match sensitivity. Residual exchangeability is not assumed for formal inference.
2. In Machado separately replace CpG with each of the other 23 groups defined by substitution and next base, always summing over the preceding base. Add 0.5 count per class and 12 to the denominator for all 24 in this comparison to handle zeros. Require a top-three rank for the focal class on within-study held-person loss, using unrestricted linear fits.
3. Check clipping lengths to 1–15 kb, using raw counts in Machado, restricting to colonies whose total matches the deposited substitution list, and dropping the cell-state grouping while retaining tissue, time and run. Also compare centering only by person. A gain that appears only after pooling cell states, times or batches fails the main test. Flag any reversal in the clipped or raw-count comparison.

Earlier observations motivated this test. Small donor counts, different sequencing and sample selection, technical confounding, shared clonal ancestry, and publication selection all constrain inference. Retain unfavorable results. No person-level exports.
