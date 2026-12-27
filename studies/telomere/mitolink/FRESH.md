# One held-out test in a new fibroblast study

This protocol follows all the exploratory studies in this folder. The four publications are ineligible for confirmation. Fit nothing to new outcomes. The primary candidate is the equal-weight average of the two relative-growth regressions. Use an independent study with a comparable relative telomere assay, two early observations per culture and one prespecified later date. Use all eligible cultures. Record any exclusions and missing follow-up separately. Do not silently exclude post-freeze losses. One forecast per culture, multiple cultures per donor allowed. Establish the full early batch before the earliest forecast time. Time is indexed by culture age in days. At least three independent donors are required to run the paired checks. This software minimum is not a sample size justification.

Keep a local CSV named early.csv using exactly this header. Use random study-local codes, no names, clinical records or real-world dates.

```
donor,series,gap,elapsed,first,second,doublings
a,a1,8,20,1.2,1.1,2.1
b,b1,7,20,1.0,1.05,1.9
c,c1,8,20,1.4,1.2,2.3
```

These rows are invented. Gap is days from the first reading to the second, elapsed is the scheduled number of days after the second, and doublings is net population growth between the first two readings. Both assay values and the early growth must be positive. The batch normalizer uses the geometric mean of early speeds with equal donor weighting. Supply new outcomes later in a separate CSV with headers `series,later` and one positive reading for each frozen series.

Run from the kit root. Keep all data in a private directory outside it. No network or raw public dataset is needed after dependency installation.

```sh
python -m studies.telomere.mitolink.fresh freeze /private/early.csv
python -m studies.telomere.mitolink.fresh score /private/early.csv --later /private/later.csv --digest COPY_PRINTED_DIGEST_HERE
```

Save the printed digest and the kit's SHA256SUMS with an independent timestamp before the future readings become available. The digest commits to all early inputs, forecast rules and fitted coefficients. The scoring command reconstructs predictions offline and rejects any changed commitment before opening outcomes. The commitment alone cannot prove timing or conceal low-entropy data. Keep it private. Share only permitted aggregates.

Score log changes from visit two, average within donor and then across donors. Compare against the separately fitted linear and quadratic histories, elapsed time, no change and the same model given typical growth for every culture. The last is a specificity check. Require lower mean absolute and squared error, a positive lower 95% paired donor percentile endpoint (5,000 draws, forecasts fixed) and lower squared error after dropping each donor for every comparison. Report all failures. Plan sample size externally. Treat a pass as a signal for independent replication. No clinical or causal interpretation.
