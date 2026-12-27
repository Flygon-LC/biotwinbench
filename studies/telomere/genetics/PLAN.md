# Does distance from the chromosome end tell us when to trust a telomere assay?

Local analysis plan, 26 December 2026. Retrospective and unranked. Written before extracting US effects for scoring. Public studies, methods, the UK example rows, the reported enrichment of assay disagreement within 2 Mb, and US file headers, example non-target rows and some frequencies were visible. The published study already compared some UK variants to US results. No claim of blind or prospective discovery.

## Primary test

Use the 177 UK TelSeq sentinels from 2024 Supplementary Table 5. Keep autosomes, one per locus (lowest UK TelSeq P, then position), exact GRCh38 coordinate and unordered allele pair, no proxy, strand flip or indel recoding. Require paired UK qPCR and US All of Us (AoU) sequencing associations in the EUR files at Zenodo 16689623, finite estimates and positive standard errors. Align to UK A1 by the last UID allele, verified against frequencies and source tables. Drop allele-frequency disagreement over 0.1 from UK ST5 for either match. Do not filter on US effect or significance.

Simulate an assay observation using a shared length association and an assay difference. The average UK effect is the shared component. Within 2 Mb (ST5 distance <2), restore the UK sequencing deviation from the mean to account for end-specific sequence effects. Elsewhere keep the average. Calibrate one slope through zero on all other chromosomes. These are marginal regression coefficients, not telomere lengths or rates.

Compare on identical variants to refitted UK sequencing alone, PCR alone, the average, both measurements with unconstrained weights, and a four-parameter fit allowing the two weights to change at the 2 Mb boundary. Also a ridge fit with both assays, their end interactions, log distance interactions and assay disagreement magnitude interactions. Select penalty from 0.001, 0.01, 0.1, 1, 10 by inner chromosome holdout on training only. No intercept in any fit to preserve invariance to allele coding. Use inverse US variance weighted least squares. Report mean squared error in reported US standard error units and raw RMSE. Show uncalibrated transfer separately. US calibration on other chromosomes shares people, so only the uncalibrated predictions are UK only.

A pass requires at least 5% lower primary error than each comparator refit, paired 95% ranges above zero, improvement after omitting every single chromosome, and a one-sided randomized location test below 0.05 (4,999 shuffles within UK sequencing absolute z quartiles, comparing the calibrated rule with its shuffled versions). Use 10,000 chromosome bootstrap draws on paired held-out losses without retraining. Report near and far contributions. Check 1 and 5 Mb boundaries, remove the TERT and RTEL1 regions, and compare signed agreement. Secondary checks cannot rescue a failed primary.

## Stress tests

Repeat on the 192 UK PC1 sentinels using a sequencing proxy of 2 sqrt(0.77) PC1 minus UK PCR based on the reported PCA variance. Different transforms and samples make this approximate. Report exact overlap with primary and results without those loci. Also test the fixed mixing rule on UK non-discovery sequencing summaries in ST5 (AFR, AMR, ASJ, EAS, SAS) at primary variants, with available finite estimates and positive SE. This is a same-study check. Never count it as another US replication.

Distance could capture technical bias or tagging, and a better observation model would not establish a maintenance mechanism, personal prediction, telomerase activation, cancer prevention or lifespan extension. Preserve failures and report any deviations.
