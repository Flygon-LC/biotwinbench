# Do the same cancers stand out?

[Offline demo](demo.html) · [Local plan](PLAN.md) · [All comparisons](results.json) · [Additional checks](stress.json) · [Statistical model](../../../biotwinbench/simulators/telomere_population.py)

**The planned British comparison failed. A secondary comparison between two Korean studies and a Japanese study found strong agreement across 11 cancer types.** The question is whether the strength of a published association with genetically predicted leukocyte telomere length travels between populations. Each prediction is one published estimate for a cancer type. There are just 11 targets in the main positive comparison.

The data in this comparison come from one paper. The three outcome cohorts are distinct, but the genetic reference and analysis are shared. We read the articles and knew several major findings before writing the [analysis plan](PLAN.md). This is retrospective work with no independent registration, blind evaluation, new participants or leaderboard points.

## How the transfer works

* [Gao et al., 2020, Table 2](https://doi.org/10.3389/fgene.2020.583106) uses UK Biobank self-reported cancers and a standardized genetic score for shorter telomeres. We reverse the sign of the log odds ratios so higher estimates consistently mean a more positive association with genetically predicted longer telomeres.
* [Lee et al., 2025, Tables 1 and 3](https://doi.org/10.1158/1055-9965.EPI-24-1168) estimate odds ratios per standard deviation of genetically predicted longer telomeres. The Korean Cancer Prevention Study II (KCPS-II), Korean Genome and Epidemiology Study (KoGES) and BioBank Japan (BBJ) use shared genetic associations with telomere length from the Singapore Chinese Health Study. This common input could reproduce shared biases. We use only published site summaries.
* The UK genetic score and the Asian estimates have different scales. We compare the ranks directly using Spearman correlation with midranks. For a numerical comparison we hide each destination site, fit a regression from source to destination on the remaining sites and predict the missing log odds ratio. Separate controls use the mean of remaining sites, or log case count and an indicator for breast, ovarian, cervical and prostate cancers. Refitting with the source estimate added measures its incremental contribution. Each refit estimates its own scales and intercept. The normalized ridge penalty is 0.1. See [the archive](results.json) for sensitivity at 0.01 and 1, shrinkage, alternative mappings and reverse directions.
* The fully external numerical prediction uses only Korean estimates. At each shared site take the inverse-variance weighted mean of the two Korean log odds ratios. Apply it unchanged to Japan. For approximate standard errors, divide each log interval width by 3.92. This pooling rule treats errors as independent for weighting. It cannot account for unreported covariance.

## Original comparisons

Each number in the last two columns is 100 × (1 − forecast MSE / comparison MSE). Positive values favor including the source. The regressions in these columns use other cancer types in the destination. The uncalibrated test below uses no destination fit.

| Source → destination | Types | Rank correlation | Exact upper tail | vs mean | Added to adjusted fit |
|---|---:|---:|---:|---:|---:|
| UK → KCPS-II | 11 | 0.602 | 0.02686 | +9.9% | −2.7% |
| UK → KoGES | 11 | 0.776 | 0.00335 | +53.1% | +35.4% |
| UK → Japan | 9 | 0.385 | 0.15227 | +12.6% | +3.7% |
| KCPS-II → KoGES | 14 | 0.898 | 0.00002 | +70.3% | +73.6% |
| KCPS-II → Japan | 11 | 0.861 | 0.00059 | +66.4% | +67.0% |
| KoGES → Japan | 11 | 0.852 | 0.00075 | +67.3% | +70.5% |
| Pooled Korea → Japan | 11 | 0.855 | 0.00073 | +77.2% | +79.7% |

The two UK to Korea tests were primary. Neither passed all criteria. KCPS-II missed the 0.025 tail requirement and lost to the adjusted regression. Under independent error perturbations, the central 95% ranges for rank correlation included zero in both primary tests and in UK to Japan. The Korean comparisons passed the numerical thresholds within the shared analysis. Tests reuse sites, instruments and populations. These rows cannot be counted as independent replications.

## How demanding is the comparison?

The pooled Korean forecast correctly placed all 11 Japanese point estimates on the higher or lower side of an odds ratio of 1. Several intervals include 1. Larynx had the largest absolute prediction error.

* **No fit on Japan.** Direct prediction lowered mean squared log error 82.9% against the best possible single constant, the mean of the 11 Japanese log odds ratios chosen in hindsight. It lowered error 83.0% against the Korean mean, 86.5% against zero and 90.1% against the local case-count and site-category regression refitted for each held-out type. The strongest comparison here is cancer-specific transfer against a common effect. These numbers say nothing about an individual's probability of cancer.
* **Remove major contributors.** Removing thyroid and lung, the two highest Japanese estimates, left 57.1% lower error versus the new best constant. Across all 66 deletions of one or two cancer types, the smallest reduction was 49.4%. Precision weighting the destination gave 86.5% for the full set.
* **Swap identities.** Of 39,916,800 assignments of Japanese estimates to the Korean labels, 4,168 matched or improved on the observed squared error. For rank agreement the count was 29,135. These counts include the original assignment. Shared controls, correlated cancer types and heterogeneity in precision undermine exchangeability. Treat these counts as descriptive. We used a subset recursion for the rank statistic and paired partial sums for squared error.
* **Change estimators.** Across 16 combinations of reported inverse-variance weighting, MR-Egger, weighted median and weighted mode, reductions against a hindsight constant ranged from 30.7% to 82.9%. These reuse the same outcomes. The extra checks followed scoring and are recorded in [STRESS.md](STRESS.md).
* **Move the inputs within plausible error.** With 10,000 independent normal perturbations of all three studies using their published uncertainty, the middle 95% of changes in error versus a constant ranged from −37.2% to +84.6%. With a common shock explaining half the perturbation variance across studies at each site, the range was −6.2% to +90.0%. These are sensitivity scenarios. They add noise to already noisy estimates and cannot provide confidence intervals for the latent effects. The size of the gain is uncertain.

## Checks on interpretation and data quality

[Samavat et al.](https://doi.org/10.1002/ijc.33211) measured leukocyte telomere length directly in Singapore and reported a prospective pancreatic cancer hazard ratio of 1.26 [1.04, 1.53] per SD. The genetically predicted Korean and Japanese odds ratios were 0.66 and 0.61. We deliberately selected this discordant example after seeing the results. A hazard ratio and an odds ratio describe different quantities. This comparison changes the exposure, population and study design too. Singapore also supplied the genetic reference in Lee et al.

The KoGES colorectal upper limit in Table 1 is malformed. We [reflected its lower bound on the log scale](ERRATUM.md). Omitting colorectal entirely gave a pooled Korea to Japan rank correlation of 0.867. In Table 2, the KoGES MR-Egger lung point estimate falls outside its reported interval. We excluded lung from both Korean sources for that estimator only, leaving 10 sites in those four comparisons. We ignored reported p values. The chart approximates the Japanese intervals by symmetric limits on the log scale using the printed widths.

Residual confounding, genetics acting through other pathways, selection, heterogeneous outcome definitions and shared measurement errors remain plausible. No telomerase activity, copying fidelity, longitudinal shortening or individual cancer risk is inferred. These data cannot tell us the effect or safety of changing telomerase activity. A stronger future check would use independent genetic estimates for telomere length and independently ascertained incident cancers, with the overlap and outcome definitions fixed before seeing any estimates.

## Replay

The standalone ZIP includes code and aggregate analysis outputs. The script retrieves three checksum-pinned public articles from the NIH archive. The original papers retain their own terms. No biobank credentials, participant records or paid services are used. In the extracted root run

```sh
python -m pip install 'numpy>=1.26'
python replay.py --populations-only --download
python replay.py --populations-only
python -m unittest tests.test_telo_population
```

In a source checkout the equivalent commands are

```sh
data="$HOME/.cache/biotwinbench/telo-replay"
python -m studies.telomere.populations.evaluate "$data" --download --check
python -m studies.telomere.populations.stress "$data" --download --check
python -m studies.telomere.populations.demo --check
```
