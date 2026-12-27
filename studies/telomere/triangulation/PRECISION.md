# Sensitivity to rounding

Exploratory after the local refits. The full local linear fit beat an oracle allowed to fit any nondecreasing qPCR conversion to the answers, but lost to the oracle that could also use age. Could the qPCR result be explained by ties at displayed precision?

First allow all ties to be broken in favor of the comparator. Then let each published T/S move independently in a closed interval of radius d. Compare the smallest possible squared error of any order-preserving qPCR conversion to the unchanged local all-input ridge score. Increase d from 0 in steps just past every potential change in ordering constraints. Report the infimum d at which the comparator could do at least as well, with bracketing errors. Keep TRF outcomes as printed. This is adversarial sensitivity, not a noise estimate. No biological interpretation for the threshold.
