# TeloBench · When does a telomere association travel?

[Interactive comparison](demo.html) · [Distance plan](PLAN.md) · [Follow-up plan](DISCORDANCE.md) · [Offline replay](#replay)

**The sequencing associations pointed the same way at 116 of 117 matched sites. The exception accounted for 55% of the distance model’s weighted error.** We used one published UK sequencing association per region and compared it with a corresponding US estimate. The exceptional marker, rs112312375 on chromosome 17, lies near DOC2B. Proximity alone does not implicate that gene.

**The exception was useful as a warning, but the full replication check remains incomplete.** The distance model failed, and a second rule for extreme assay disagreements cut measured error in two follow-up groups without clearing our uncertainty standard.

## Did the exception repeat?

In the UK sequencing data the association was large. UK qPCR gave a much smaller estimate. We saw the US EUR result first, then predicted the two other US estimates would be closer to UK qPCR. All entries are per A allele on the study-specific transformed scale. The study authors define EUR, AFR and AMR as genetic ancestry groups.

| rs112312375 near DOC2B | Estimate | Approximate 95% range |
|---|---:|---:|
| UK sequencing | −0.0922 | −0.0999 to −0.0845 |
| UK qPCR | −0.0087 | −0.0168 to −0.0007 |
| US EUR, already seen | +0.0032 | −0.0121 to +0.0185 |
| US AFR, follow-up | +0.0252 | +0.0024 to +0.0481 |
| US AMR, follow-up | −0.0448 | −0.0788 to −0.0108 |

Both point estimates landed closer to the PCR value. AMR was close to the midpoint of the UK estimates (−0.0505), and the follow-up groups had **opposite signs**. Their descriptive pooled estimate of +0.0035 (−0.0155 to +0.0224) conceals this difference. We cannot infer a universal null or a measurement artifact. Intervals are marginal normal approximations using the reported standard errors, without selection or multiple-testing adjustment.

TERT kept the expected sign in both groups. HBB was closer to zero than to UK PCR in both. TERC and STN1 kept the expected sign in AFR, but the AMR file lacked exact matches for both. The plan required all three positive comparisons in both groups. We left those cells blank and kept the pass flag false. No nearby variant was substituted.

## How unusual was this variant?

**Exploratory check after scoring.** Among the same 98 sites present in all three groups, rs112312375 had the largest UK–US sequencing discrepancy for EUR and AFR and the fourth largest for AMR. These ranks were unchanged after calibrating the UK scale using other chromosomes. Direction agreed at 97, 86 and 93 of 98 sites respectively. [Matched-site check](context.json)

For this ranking we took the absolute difference of UK and US estimates divided by the root sum of squares of their standard errors. When calibrating we rescaled the UK standard error by the same factor as the UK estimate. This descriptive ranking ignores calibration uncertainty, discovery selection and correlations. It cannot identify the mechanism. It does not substitute for the missing controls.

## Could the simulator catch this before scoring?

The warning rule downweighted two unusually discordant regions to zero, then recalibrated on other chromosomes. The first row helped set the rule and is exploratory. Gains are percentage reductions in standardized squared error. The ranges use the chromosome bootstrap below.

| Group | Matched | Error with warnings | Gain over PC1 (95% range) | Gain over joint fit (95% range) | Matched shuffle P |
|---|---:|---:|---:|---:|---:|
| EUR | 140 | 2.103 | 25.5% (−0.05 to 42.9) | 46.7% (0.62 to 65.4) | 0.0006 |
| AFR | 141 | 2.259 | 6.1% (−0.53 to 14.8) | 14.4% (0.08 to 30.4) | 0.0052 |
| AMR | 117 | 1.736 | 2.6% (−6.04 to 12.3) | 7.8% (−1.32 to 17.2) | 0.0312 |

The two flagged regions beat most pairs selected randomly from the same UK discovery-strength quartiles. The shuffle asks whether those particular warnings helped on this panel. The bootstrap asks how stable the gain was when chromosomes were resampled. Both follow-up ranges against PC1 allow a loss. With HBB and DOC2B removed, the warning and PC1 models coincide by construction. This screen therefore cannot demonstrate a general advantage beyond those examples. [Full second analysis](discordance.json)

## Where the distance model failed

The simulator’s new observation model separates the mean of two UK associations from the difference between them. The UK study had reported that sites where the two assays disagreed often lay close to chromosome ends. We predicted that US sequencing would more closely follow UK sequencing at those sites. Within 2 Mb we used the UK sequencing effect. Elsewhere we used the average of sequencing and qPCR. The threshold uses the UK authors’ distance column, including zeros.

The target was the US All of Us EUR sequencing coefficient for each variant. A slope learned on other chromosomes adjusts for different measurement scales. For each method we divide the prediction error by the published US standard error, square and average. Smaller is better. The model's 3.42 is an error, not an accuracy percentage.

| Refitted method | Error | Raw RMSE |
|---|---:|---:|
| Distance rule | 3.418 | 0.01333 |
| UK sequencing | 3.444 | 0.01284 |
| UK qPCR | 1.846 | 0.00849 |
| Assay average | 2.201 | 0.00983 |
| Joint regression | 2.415 | 0.01038 |
| Separate regression weights near each end and elsewhere | 6.505 | 0.01875 |
| Flexible ridge regression | 8.503 | 0.02451 |

* Relative to qPCR the rule increased weighted error by 85%. The chromosome bootstrap runs from a 35% reduction to a 362% increase. Even the direction is uncertain. Ten end sites had mean error 25.70 versus 1.34 across 107 interior sites.
* Shuffling the near-end labels within discovery strength quartiles did at least as well 84.58% of the time, including the observed assignment. The 1 and 5 Mb variants scored 3.39 and 3.44. The primary test failed.
* With no US calibration, UK sequencing alone scored 3.77, qPCR 5.92 and the distance rule 4.50. The raw sign count concerns the sequence-to-sequence comparison. Both assays were strong on direction. The variants were selected for significant UK associations, so these fractions cannot be generalized to arbitrary variants.
* **After seeing the result**, we refitted everything without rs112312375. The rule scored 1.47 versus 1.83 for qPCR. Its estimated 19% reduction spans a 15% increase to a 44% reduction. Removing the largest error after scoring cannot establish improvement. [Influence analysis](influence.json)
* Repeating with the combined UK measure, PC1, gave 140 matches including 105 shared regions. The distance rule scored 3.76 versus 2.82 for the average. Same-study UK sequencing checks varied across groups. [All stress tests and held-chromosome deletions](results.json)

## What the two checks measure

**Distance.** We started with 177 UK sequencing signals, kept 169 autosomal ones and selected 167 distinct regions by smallest UK P value. Forty-nine lacked an exact pair and one insertion/deletion was ambiguous. [Matching note](MATCH.md). No US association threshold was applied. The US file’s accompanying readme describes the UID as effect allele first. The deposited values instead agree with the last allele as the effect allele at all 76 matched autosomal US EUR examples in Supplementary Table 7. The other four published keys refer to X. All 109 UK qPCR orientation checks passed. We used exact allele strings and coordinates, with no inferred strand complements.

**Disagreement.** Our second analysis used the UK PC1 list. For the screen we approximated sequencing as twice the square root of 0.77 times PC1 less the UK qPCR estimate. This uses the reported explained variance and assumes equally weighted standardized assays. Different transforms and samples limit the approximation. We forecast zero if the absolute difference between the proxy and qPCR exceeded eight times the root sum of squares of PC1 and PCR standard errors. Otherwise we retained PC1. Correlated assays make this a heuristic. The threshold and examples were selected after the EUR failure. The screen uses a nearby PC1 indel at the DOC2B region. The single-variant check separately uses the directly measured UK sequencing sentinel rs112312375. These are two analyses of the same region.

**Controls and uncertainty.** All fitted models use weighted least squares through zero except the robust comparator, which uses Huber loss on standardized residuals. The flexible fit includes both assays, their interactions with the end indicator, log(1 + distance), and absolute assay difference. We normalize each weighted training column by its length and choose ridge strength in an inner chromosome split. The follow-up compares to all these controls plus the distance rule, PC1 and Huber. All calibration uses US outcomes from other chromosomes, so it shares people with the test. We resampled chromosomes 10,000 times with fixed predictions. This describes sensitivity to the regions included, excluding uncertainty in refitting or participant sampling. Deletion refits are also archived. Neither plan was externally registered. The second plan followed EUR inspection. The source papers and their findings were public.

**Interpretation.** The three US groups are the authors’ genetic ancestry strata from a single study with a shared analysis pipeline. Population structure, correlated nearby variants, measurement artifacts, discovery selection and analytical choices could all affect transfer. The two countries have different cohorts. We cannot check individual overlap from summaries. The outcomes are associations with transformed blood measurements. They do not measure telomere shortening over time, prove a gene mechanism, predict health for an individual or test the safety of any intervention. No leaderboard points change.

## Replay

Run from the repository root or use the extracted research bundle. Python 3.14, NumPy 2.5.4, SciPy 1.18.1 and openpyxl 3.1.5 were used here.

~~~sh
python -m unittest tests.test_telo_genetics
python -m studies.telomere.genetics.replay
python -m studies.telomere.genetics.replay ~/.cache/telobench-genetics --download
~~~

The second command uses the pinned summary subset offline. The third optionally checks all six original files (about 2.1 GB), verifies allele orientation checks against the publications and rebuilds the summary. Omit the download flag to reuse an existing source cache. In the bundle, the root replay.py is also a shortcut.

## Source credits

* [Burren et al., 2024](https://doi.org/10.1038/s41588-024-01884-7), [Supplementary Table 5](https://pmc-oa-opendata.s3.amazonaws.com/PMC11387196.1/41588_2024_1884_MOESM4_ESM.xlsx), © The Author(s) 2024. UK sequencing, PC1, index annotations and UK ancestry comparisons.
* [Nakao et al., 2026, Zenodo release 16689623](https://doi.org/10.5281/zenodo.16689623). UK qPCR and US sequencing, GRCh38. The summary file selects relevant rows and retains only frequency, effect and standard error per UID in these files. Both the Zenodo data and Burren source are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their terms continue to apply. No participant records are included.
* [Nakao et al., 2026, Nature Genetics](https://doi.org/10.1038/s41588-026-02567-1), [Supplementary Table 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC13083252.1/41588_2026_2567_MOESM5_ESM.xlsx) for orientation audit only. No table rows from this source are bundled. The paper already discussed HBB as a suspected qPCR artifact and reported a lack of significant replication in the US. The HBB check is a known comparison.
