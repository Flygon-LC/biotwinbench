# Specificity check after viewing both horizons

Recent changes in the generic cycling panel helped at 5–9 passages. This is a post-selection check on the same observations. Retain both horizons and all earlier results.

Add the change in measured doubling rate between the same two RNA visits per passage. Compare no RNA, cycling, and cycling plus that growth change with identical refits. Repeat both cycling comparisons with 99 sets of five other transcripts outside all five named panels. For each outer training split, match each cycling transcript to its 200 nearest alternatives in mean and standard deviation of log abundance over training RNA samples, scaled by the across-gene standard deviations. Draw without duplication within each panel with NumPy seed 251226. Count how many random panels have equal or lower line-balanced MSE. This is a descriptive comparison with matched genes, not a significance test. Other genes may also track cycling.
