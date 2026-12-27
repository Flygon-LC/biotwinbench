# Which cells share a fluctuation?

Post-scoring identification check motivated by the three contrast correlations. N and K both select CD45RA+ in the training paper and potentially overlap. The alternative M and B do not. Conditioning on all four measurements would not make those gates equivalent between papers.

For four cells fit four private variance terms plus one common fluctuation affecting only N and K. Use unweighted least squares on the six variances of differences. Nonnegative fitted components permit a shared random effect interpretation. Reassign this effect to M and B without changing any pairwise variance. Verify whether the two models yield identical weights and predict the same clinical errors. Contrast with a full covariance and with inverse variance. Test the fit of this restriction, without claiming evidence for either mechanism on four cells.

A fifth reading outside this group could remove the algebraic ambiguity if the private fluctuations are independent of it. In the two healthy adult sheets with complete granulocyte readings G, calculate

    A = cov(N−M,K−G)
    B = cov(M−N,Bcell−G)

A pure N–K factor implies positive A and zero B. A pure M–B factor implies zero A and positive B. Verify A+B = cov(N−M,K−Bcell). Repeat after removing separate linear age and sex trends per cell within each sheet. Use 5,000 resamples within sheet with refitting, percentile intervals. Check in the same way with K and N exchanged and Bcell and M exchanged. Demand positive lower bounds for the same factor in both sheets and both orientations and adjusted and raw analyses before highlighting it. A null for the alternative is not evidence of absence. G might have its own links, especially with B cells, so any location is relative to G. These data have appeared in previous work and the transplant table has no G. This is a falsification check only.
