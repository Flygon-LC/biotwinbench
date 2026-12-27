# Can a repeated segment predict the size of the gap?

Retrospective local plan. We read the published result and notebook and checked label counts, annotated positions, file availability and contig coverage. Work here has already used the source reads for other TeloBench analyses. We have not run this label comparison. No independent timestamp or blind evaluation. No competition scores. All tests use public measured quantities only.

## Claim and alternative

[Dubocanin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) report 50 arrays with internal duplications in the nonstandard repeat pattern. Their Fig. 4 calculation uses the same nanopore data (ONT) as their annotation. Their notebook compares pooled labelled reads from one haplotype to all remaining reads of the sample. Reproduce the notebook statistic and separately compare within the same haplotype. Quantify changes under equal weighting of chromosome ends, paired chromosome ends and a second technology. A read may stop before the end. We predict observed span from the reported boundary, not true telomere length, mechanism, aging or treatment response.

Use the authors' published table excluding rows flagged ancestral as in the notebook. Fifty labelled copies in 31 samples, 38 haplotypes and 49 distinct sample-end pairs remain. For the matched analysis exclude the one double-labelled pair. A missing label does not establish absence. We lack the full set of reviewed negatives. Limit to unique autosomal contig assignments for both copies. Haplotype order has no parental meaning here. A label can be easier to see on a long end.

## Main test

At each discordant end predict the difference in median observed bp on PacBio HiFi between the labelled copy and its partner. Require at least three unique molecules per copy per technology with 2 kb of flank and 1 kb of telomeric sequence. Count a read at most once, excluding repeated identifiers within and across assays. Use the independent platform only to determine eligibility and score the target. Each sample counts equally, ends equally within a sample. Keep test samples out of training. No identifying fields or sequences in outputs.

Proposed fixed extra span d is the distance from first block start to second block start. It represents one extra unit including the spacer, if both copies otherwise had equal lengths. Test this numerical hypothesis against zero and a refitted average signed difference across other samples. Also add d as a fixed offset to two separate refitted baselines.

1. Technical comparison with intercept and paired differences in log ONT counts, log median ONT flank span and log median ONT whole-read length.
2. Same inputs plus the actual ONT median span difference and assembly span difference. This tests incremental information even if the first platform is known. Both can already reflect duplication.

Use ridge with mean squared error loss, training-standardized predictors, free intercept and penalty from 0.01, 0.1, 1, 10 and the intercept-only fit, tuned by holding out samples inside the training set. Hold out one whole sample at a time for prediction, including all of its labelled ends. Retune each fit with and without the added offset. Also check the same models with a free slope for d. Because the intercept is included, the fixed offset has to explain more than the existence of the label.

Compare via squared error reduction with 10,000 sample bootstrap draws, paired over fixed predictions. Report absolute error and observed direction. Require 1% gain with a positive lower 95% percentile limit over the refitted intercept (d with refitted intercept) and both fitted regressions (d with each refitted regression), positive point gains excluding chromosome 19, with five instead of three reads per copy, and after excluding training samples sharing the test sample's chromosomes. Also require positive lower limits over zero for d alone and for the average observed gap. Keep a group visible when power falls. No strong replication claim without a new independent study.

## Detection and controls

Report how many pairs have at least three ONT molecules per copy reaching the end of the second block. Repeat on these pairs, on the subset where both ONT medians reach that boundary, and requiring three molecules on both platforms per copy to reach it. The last check conditions on the outcome. These filters address opportunity to see the label only partially and can select away a real effect. If fewer than eight samples remain, just report descriptive results. Report the gap after subtracting d and after subtracting only the first block width. Repeat the full matched summary with assembly span as a noisy third proxy, given possible use of both read sets in assembly. Compare the ONT sign to the HiFi sign. Never treat platforms, sensitivity checks or individual molecules as independent groups of people.
