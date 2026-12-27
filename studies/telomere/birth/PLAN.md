# Can two birth tissues improve prediction at age four?

Exploratory analysis after reading Martens et al. and checking marker counts and pooled correlations from their Figure 2. No claim of blinding, new data or priority. This local plan precedes the subset calculations and comparison of forecasts. No leaderboard change.

Use standardized cord X, placenta P at birth and leukocyte T/S Y at age four. Assume a = corr(X,P) and b = corr(P,Y) are the reported Pearson values 0.56 and 0.60 on the same 242 children, rounded to nearest 0.01. Never assign the 273-child c = corr(X,Y) to the 242. First derive a partial correlation floor without c. Then bound c from **any** 242 marks in panel A, allowing 0.05 page units per coordinate and stress at 0.5. No matching across panels. Report conditional bounds, a rounding sensitivity, a shared-error sensitivity and a separate sampling diagnostic.

Primary transfer uses the archived cross-tissue GTEx slope k = 0.168531, unchanged. Predict X + k(P − aX) using only birth summaries. Score by Pearson association against the best positive linear function of X, insensitive to intercept and slope, and also compare to P, equal averaging and the jointly refitted optimum. Include an unlinked input control. This is a test of a fixed direction on a new cohort, conditional on summary assumptions. It does not test absolute calibration.

Secondary checks use standardized MSE, including (1) cX + k(P − aX) versus the oracle cX and (2) dX + k(P − aX), d the raw two-visit T/S correlation in WASH Bangladesh's 535 paired children, versus both dX and cX. A target standard deviation is needed for these comparisons. Preserve losses. Report cohort selection, same-plate effects, and the lack of external replication.
