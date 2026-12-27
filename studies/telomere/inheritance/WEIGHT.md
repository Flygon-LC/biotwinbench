# How sensitive is the result to the size of the adjustment?

Post-scoring sensitivity check on the same three families. The hard rule failed the all-family check. A half-weight rule narrowly improved the aggregate, so we looked for a change that preserves some information. No new test data. Leave the original comparison untouched.

Interpolate between the slope estimated on the other two families and a slope estimated separately for pairs in which both carry the variant and for all other pairs. Zero gives the ordinary regression and one the separate fits. For controls repeat using parental sex or only the parent's status. Report every weight from zero to one through the exact quadratic error change in each held-out family. Derive the intersection where all three improve. Show the midpoint and the endpoints without selecting a best weight.

Compare the same continuum between the original external rank slope and the hard rule. Check whether any adjustment in this class can beat pooled linear regression in each family, even with hindsight. Give the most optimistic error bound within the class for each family. The held-out outcomes inform the bounds, so these are not estimates of future performance.

Report both the original family weights and the effect of giving each parent-child pair equal weight during training. Repeat without any one sibling in family 3 at a time in both training and scoring. Include a comparison that uses only children carrying the familial variant in all families, leaving two siblings in family 3. Count any numerically tiny changes below 1e-10 in MSE as ties. Treat the resulting pattern as an exploratory hypothesis regardless of its sign.
