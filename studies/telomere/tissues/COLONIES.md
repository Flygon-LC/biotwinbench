# Does the original molecular link transfer to human blood colonies?

Exploratory plan after inspecting public study design, table schema, missingness, group counts and positivity, before scoring the colony data. Keep the original crypt study and rankings frozen. This is a different measurement question from GTEx.

Use Mitchell et al. 2022, public Summary_cut.csv from commit 23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb. Exclude all rows with repeated PDID across the file, missing or nonpositive telomere estimates. For each sample subtract the mean of **other** log measurements within donor, sampling time, sample type, cell type and platform. Use log adjusted substitution and indel counts and log telomere estimate. These are concurrent proxies. No genotype, telomerase activity or drug effect is inferred.

1. Apply the original fixed crypt ridge slopes (POLE development moments, penalty 0.1 times diagonal) to predict each hidden telomere or indel contrast. Compare to a zero contrast. A change of tissue, assay, scale of variation and inherited background may break transfer.
2. Refit the same form leaving whole donors out with centered log read depth as the technical control. Compare telomere prediction with both mutation burdens versus depth alone. For indels compare substitution count plus depth with and without the telomere estimate. Check dependence on depth by omitting it and check adjusted counts against log(1 + raw counts). Count each donor equally in fit and error. Resample the held-out donor errors together, 5,000 draws, conditioning on these fits. Report donor wins. With at most seven donors even a positive comparison needs replication.

Nothing is added to the leaderboard. Do not interpret a correct mutation count as predicting future mutations or a direct assay of polymerase fidelity.
