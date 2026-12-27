# Earlier growth and later telomere measurements

Local prospective analysis rules for retrospective data, 2026-12-25. Written before fitting or scoring. The publication and its direction of association were available, file coverage, visit timing, identifiers and ranges were checked, and the data were already public. There is no external registration.

## Primary question

Does adding length-, weight- and head-circumference-for-age at year one reduce error for the change in log blood T/S by year two? Fit on earlier measurements only, including the first T/S. The study is WASH Benefits Bangladesh, OSF 9snat. The independent units for splitting and uncertainty are the trial randomization blocks. This tests development, with no extrapolation to adult aging.

Use the entire common complete sample with positive T/S at both visits, all three size z scores at both visits, year-one age and month, sex, arm, block, cluster and compound identifiers, maternal age and height. Verify both year-one measurements precede both year-two measurements. The forecast starts when both early readings are available. Exclude every record in a compound occurring more than once in the eligible set to remove ambiguous repeats. No target-visit ages, intermediate growth, later covariates, household IDs, lab IDs or coordinates as inputs. No social or violence survey variables.

The reference repeats the first value. Local ridge uses baseline age, sine and cosine of calendar month, sex, assigned arm and the outcome's own year-one reading. The stronger control adds maternal age and height. Fit linked versions with all three child growth channels. For the stronger control and its linked model also test nonlinear ridge using main effects, squares and interactions, fitting all transformations on training data. Refits have their own penalties. Tune by training blocks, using five inner folds and minimum mean squared error. Forecast signed changes. In each family also compare to predicting the mean change from training.

## Secondary questions

1. Reverse direction. For each growth outcome, does year-one T/S help predict change beyond a model knowing all three growth scores, maternal variables and baseline covariates? Average the three relative MSE reductions with equal weight.
2. Are growth measures themselves predictive across channels, compared with refits using only the matching measure plus maternal and baseline covariates? Give separate figures for each channel. This is a positive-control question, distinct from evidence about telomeres.

## Analysis

Five outer folds at the block level, deterministic SHA-256 sorting with salt wash-growth-1/ and round robin. Refit everything, including transformations and inner selection, in each outer training set. Primary comparison is paired relative reduction in pooled MSE, using 5,000 bootstrap resamples of entire blocks and recomputing the ratios, conditional on fitted forecasts. Also report mean absolute error, all five fold estimates, sensitivity to omitting a block, and performance by trial arm. Assess specificity by replacing year-one growth vectors with others within each held-out cluster, integrating over all replacements on the swappable subset. Reverse the swap for T/S on the reverse task.

Call the forward link encouraging within this study only if MSE falls by at least 2% against both maternal linear and nonlinear controls with paired lower bounds above zero, it improves both arms, and the correctly matched predictions beat within-cluster swaps. Keep the same standard for the reverse composite. Report negative results. These tests are conditional on repeat visits and one cohort. They cannot distinguish true shortening from assay noise, test interventions or identify mechanism. They change no ranks.
