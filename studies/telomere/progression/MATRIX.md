# RNA normalization detail

Before fitting the bridge in people we found 67 negative values out of 11,069 entries on the batch-adjusted TERT row. Requiring an entirely nonnegative row removed TERT itself. Floor negative adjusted values at zero before log1p for every RNA row in this file. Remove symbols that repeat in the header column and discard candidates with missing data in the fitting fold. Impute missing test readings by the training median for that gene. This affects expression controls and placebo matching only. The actual telomerase proxies are the original published scores.
