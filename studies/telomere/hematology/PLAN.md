# Can a blood-cell difference survive a change in sample preparation?

Local analysis plan. We have read the papers, digitized the six Dutch slopes, inspected column ranges, missingness and counts, and used published summary values in earlier work. No new individual predictions have been scored yet. The underlying age associations are known. No third-party preregistration or blind test.

## Primary study

Use the [Lifelines Deep publication](https://doi.org/10.1038/s42003-022-03521-7), Figure 1b. Treat each line as the mean drift of one telomere state in adults, measured in kb per year. This is a population gradient. Ask whether this vector of rates plus residual covariance can recover calendar age in another population better than one common signal. Calendar age is recorded separately from telomere measurements. Neither aging speed nor survival is observed.

Use [Aubert et al. Table S1](https://doi.org/10.1371/journal.pgen.1002696), the 391 fresh and 445 frozen records on separate sheets. Each serves in turn as training and unseen test sheet. Do not combine them as independent studies. Use ages 18 to 81.4, the Dutch range, and complete bulk lymphocyte (L), naïve-enriched T (N), memory-enriched T (M) and B-cell (B) readings. These are assay gates and can mix cells. The panels overlap because L includes subpopulations. Exclude granulocytes (published shift with storage) and CD57 positive cells (missing in many samples) from the primary comparison. Report numbers excluded.

Condition age and measurements on sex using training sex-specific means. Estimate the residual covariance after subtracting the external age slope times centered age, with 5% shrinkage toward the diagonal. Combine this with training age variance for the linear minimum squared error readout. Training estimates all offsets. Apply the mapping unchanged across sheets, without centering on the test sheet or clipping ages.

Compare on exactly the same people, using years RMSE and percent reduction in squared error.
* Against sex alone, a refitted regression with L, the same rate model with L alone, and a full refit on the average reading. Compare the full linear refit (individual channels) against L too.
* Against a simulator with a single shared rate, the arithmetic mean of the selected external slopes. Enumerate all 24 rate assignments to check whether the identity of the cell type matters.
* Against ridge using all four inputs (training standardization, fixed 0.01 penalty in mean loss), least squares, a boosted tree (100 depth-two stages, minimum leaf 12, rate 0.04, seed 149) and a fitted age-rate model. Also compare NMB alone and L plus one subset at a time using ridge. Run a sensitivity leaving out each of L, N, M, B from the main model, extending to granulocytes, and to all six in complete cases. Refit appropriate L-only and full ridge controls for each extension.
* Report 95% paired intervals for percent gains from 2,000 independent resamples of each sheet with linear refits, and fixed-prediction resampling for trees. Report bias, age-stratified errors, and 999 shuffles of the three added variables together within test sex and L quartile. The shuffle is a diagnostic and can break correlations within a bin.
* To call the extra measurements useful, require lower bounds above zero relative to both L controls in both directions and at least 975 shuffles beaten each time. To credit the external rate structure, also require a positive lower bound over shared rates and best placement among the 24 assignments in both directions. To credit the simulator over statistical models, additionally require positive lower bounds against full ridge, least squares, fitted rates and trees in each direction. No multiplicity adjustment. Report failures explicitly.

## External test without refitting adult rates

Use only fresh-sheet or frozen-sheet cross-sectional rates, fitted separately with an intercept over the adult range, to forecast the *reported Dutch age slopes* in these four cell types. Compare the channel-specific prediction with assigning the same fitted mean slope to every channel. Report four-component errors and the assignment rank. These are four published lines without individual data, not four independent trials. Because we already read the figure, this is descriptive only. No Dutch participant data or retrospective individual risk estimates.
