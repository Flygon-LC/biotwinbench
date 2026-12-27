# Can earlier length distributions forecast which ends accumulate short readings?

Local plan before computing short-tail forecasts. The Schmidt et al. paper and published overall increase in reads below 1 kb were already known. Previous BioTwinBench analyses used the same series for means, medians, ranks and mapping. We inspected the source file headers and read counts. These are different endpoints on previously used data. No independent timestamp or prospective blinding. No official points.

## Forecast

In the IMR90 derivative series, use stages 66.2, 68.7, 71.4 and 85 only to predict stages 96 and 106.1. The clock is cumulative population doublings. Give each autosomal end equal weight and use the same 39 ends as the previous time test, omitting p on 13, 14, 15, 21 and 22. Predict the fraction of mapped telomere readings strictly below 1,000 bp. Score squared error of fractions averaged over the two horizons. Recheck at 500 and 2,000 bp. Count chromosomes as clusters and never treat reads as people. All six stages come from one cell-line series.

A transport model forecasts a fraction at threshold c by moving the cutoff in the current end's empirical distribution by v times the future gap. This couples the mass just above the cutoff to the future short fraction. Estimate one shared speed per cutoff by minimizing squared error on all six forward pairs of training stages with speeds 0 to 120 bp per doubling in steps of two. Break ties toward zero. For each test chromosome exclude both of its ends when fitting this parameter. A held-out end supplies its own baseline distribution at stage 85. No later measurements, including other chromosomes, are available for fitting.

## Controls

* Repeat the last fraction, continue its four-stage trend, add a shared fitted trend, and shift the distribution by the average loss rate estimated by linear regression of other ends' early means on time.
* Fit ridge controls to changes from each early pair with columns scaled by elapsed time. Include intercept rate, duration, initial short fraction, log count, mean and SD. Compare with adding fractions in four adjacent bands, from c to c+0.25, 0.5, 1 and 2 kb. Include a quadratic expansion of the extended fit. Tune penalties by holding out entire chromosomes within training. Clip predictions to [0,1]. Give each early pair and end equal weight.
* For specificity, preserve the initial fraction and scramble the predicted influx between ends. Test p/q swaps within eligible chromosomes. Record direction at both horizons, paired chromosome resampling intervals and chromosome exclusions. Repeat with the first three stages only, forecasting all three later stages, as a timing check.

Require a gain of at least 5% versus each refitted control, positive 95% lower bounds, positive gains at each horizon, and a one-sided shuffle fraction below 0.05 for a convincing result in this series. Even a pass cannot establish transport of individual molecules, division fidelity, telomerase effects, human aging or cancer. Seek independent replication before generalizing.
