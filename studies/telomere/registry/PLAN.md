# Can a blood marker predict later registry events across laboratories?

Retrospective and unranked. After reading all counts and published conclusions, before computing our scores. This is a local specification. The authors already reported associations. No private records or patient-level predictions.

## Endpoint and denominator

Use Zhang et al. ERJ 2023, Figures 2 and 3, Tables 1 and 2. Read the unweighted printed n and events in the two-year transplant-free survival analysis of fibrotic hypersensitivity pneumonitis and unclassifiable interstitial lung disease. Exclude CTD-ILD, which is outside both figures. Predict the event flag as counted. A non-event includes potentially incomplete observation. There are no event dates or times at risk here. These counts cannot establish complete two-year risk. Do not interpret assigned exposure as known at baseline. It reflects later initiation, can be affected by survival and is only for constraints and diagnostics.

## Model and controls

Learn a separate probability of a recorded event for each of the two age-adjusted blood leukocyte telomere length groups, split at the study's 10th percentile of normal. Use (events + 0.5)/(n + 1), no test calibration. Fit on discovery and score replication, then reverse as sensitivity. Score Brier loss per person, respecting the unequal cell sizes. Check log loss too. Separately refit a training constant and a two-diagnosis model using exactly the same rule. Check the best constant and best diagnosis-specific fit even given the test outcomes. Also refit all four diagnosis and marker cells vs diagnosis alone, including an indicator for the two diagnoses in both fits. No weighting or choosing among completions.

Enumerate every compatible nonnegative integer table across lab, diagnosis, marker, exposure and outcome that agrees with the three reported margins. Boundaries are sharp relative to these counts alone. For each exposure, fix the three joint cells for the first lab and first diagnosis (short total, short events, remaining events). The reported margins determine all others. Combine the two exposures by summation for prediction. Count all completions and distinct collapsed tables. Check whether true matching improves on swapping marker labels within diagnosis in the destination, using an exact one-sided upper tail for the number of recorded events in the short group. Require validity for every feasible table.

Require lower Brier loss against training constant and refitted diagnosis for all tables, improvement for the combined fit over diagnosis for all tables, worst conditional tail below .05, and a positive lower 95% bound vs training constant, in both directions. Report failures. The oracle checks are deliberately harder diagnostics. Resample observed marker × event counts by independent multinomials with 20,000 refits, seed 4501. No available information on dependence by center. Calculate the smallest adversarial number of additional test events among recorded non-events needed to erase the advantage over the training constant. Also count cross-marker reassignments that erase it with all margins fixed except marker by event. These are tipping counts, not estimates of missingness.

## Limitations and challenges

Check the observed-rate difference of exposure differences in discovery and replication versus the adjusted hazards discussed by the authors. No claim that they must agree. Compare the additive and interacting probability fits using separate exposure effects. Treat exposure as a retrospective grouping only. This is a check against making stronger claims from a significant interaction in a different model.

Use independent published counts from Newton et al., Tables 1 and 3, to check whether the two baseline predictions beat their training constant on the broader IPF composite endpoint, pooled over arms within PANTHER and within the eligible ACE placebo subset. Report separately by trial. Changed disease, eligibility, time window and outcome. No pooling or interpretation as a replication of the primary endpoint. No medication advice.

An aggregate signal cannot show added value over individual age, lung function or imaging, support a causal mechanism, or forecast aging itself. Treat any pass as limited to aggregate prediction with those comparators.
