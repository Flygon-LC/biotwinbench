# Secondary stress test, separate measurement scale

Local plan after viewing the marginal axes, assignment counts and the text,
before fitting between cell types. Figures 3 and 4 of
[Biegler et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4479406/)
plot 22 CD14+ and 22 CD14− fluorescence measurements. The plotted mean
changes are negative on both charts. The paper gives similar magnitudes
with positive signs. Do not repair the signs or treat these charts as
verified participant data. Use the plotted convention throughout.

Compare leave-one-out predictions of the plotted CD14− **change** from its
baseline alone and after adding the baseline CD14+ measure. Fit both ridge
regressions with unpenalized intercept, training population SDs and penalty 1
on summed loss. Also check repeat last value, refitted mean change and the
reverse direction. No follow-up measurement can be a predictor. Score using
Fig. 3 outcomes. Include all ways to align the Fig. 4 panels using their
shared vertical coordinate, then each with Fig. 3 on plotted changes,
within two coarser pixels on each shared axis. Repeat at one pixel.
This approximate alignment itself depends on outcomes. No inference
of unique pairs. Use every assignment in the score range. Check the
same-interval link separately on Fig. 4, and Fig. 5 as an overlapping subset.
A descriptive screen needs a 5% lower RMSE in every alignment against
all simpler forecasts. These bounds cover the specified matches only.
No positive result on this exploratory panel can pass the main tests.
