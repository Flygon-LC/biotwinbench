# Could a different rate rescue this model?

Retrospective stress test after observing RELAY.md. Hold predictions of additional growth fixed. Even with access to all later assay readings, how low could the mean squared error go by changing the conversion from growth to assay change? This estimates a ceiling on possible performance, never a candidate for the leaderboard.

For each of the four panels in the main relay analysis and the original metadata sensitivities, compare the minimum against each direct linear control (five inputs, matched penalty and full inputs), time, initial speed times horizon, and zero. Compute these minima separately for the original growth curve, the nested locally trained growth forecast, and actual growth. The last is a same-visit diagnostic only. Allow a different constant rate in each panel. Also allow both forecast sources together, with independent coefficients. Calculate exactly, using rational arithmetic on the stored binary numbers and hierarchical weights.

1. A nonpositive proportional rate for each individual growth input.
2. Any linear coefficient for each input, plus an unrestricted common intercept. Allowing even implausible coefficients strengthens an impossibility conclusion.
3. For the two forecasts together, any two coefficients plus a free intercept. This includes every fixed blend using a common proportional rate.

Repeat after refitting without each destination donor. Report when a bound exceeds a fixed comparator, and how often after omissions. A floor below the comparator gives no evidence that the corresponding model can be learned. The conclusions concern this set of forecasts and timings only. A new growth rule, a nonlinear assay model, or a donor-specific calibration can lie outside the bound.
