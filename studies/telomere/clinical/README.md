# TeloBench · tumor markers and later outcomes

[Open the interactive study](demo.html)

**Telomere content helped predict a separate C-circle assay on the same tumor. The improvement did not carry over to five-year mortality.** This is a retrospective test of what the measurements add to a statistical model of neuroblastoma, a childhood cancer. It is unranked and for research only.

## What transferred?

We trained on 133 diagnostic tumors in the [US study by Koneru and colleagues](https://pubmed.ncbi.nlm.nih.gov/32291317/) and tested in the [Hartlieb study](https://doi.org/10.1038/s41467-021-21247-8). These investigators had already reported the biological associations. We tested prediction across studies with different measurement methods. The diagnostic test group was enriched by molecular subtype, so its frequencies cannot represent all tumors.

Brier error is the average squared difference between the probability forecast and the observed zero or one. Lower is better. A positive percentage is the reduction relative to a comparison model fitted from scratch. The ranges below use 2,000 paired bootstrap draws, resampling both the training and test batches, rebuilding ranks and refitting both models each time. The ranges describe uncertainty within the selected studies. They cannot account for shifts to new labs or for all the questions tried.

| Test | Known test outcomes | Comparison | With markers | Error reduction | 95% range |
|---|---:|---:|---:|---:|---:|
| C-circles at diagnosis | 117 | 0.1433 | 0.1083 | +24.5% | +8.8 to +41.0% |
| C-circles at relapse | 39 | 0.2906 | 0.2557 | +12.0% | +0.4 to +26.5% |
| Death by five years | 98 | 0.2152 | 0.2188 | −1.7% | −14.1 to +7.1% |

The comparison used age group, sex, stage 4, risk classification, MYCN amplification, ATRX alteration and an indicator for missing ATRX information. The C-circle model added telomere content rank and squared rank. The later outcome model also included the actual C-circle test. Clinical risk categories and genetic coding differ across studies. We used each study's risk classification. The [plan](PLAN.md) records the coding and all decision rules.

* **Specificity.** C-circles are a marker of alternative lengthening of telomeres. We predicted the separate laboratory call. Using Hartlieb's composite classification would be circular because it also uses telomere content. At diagnosis the gain was 20.3% [7.5, 35.2] with all pairwise clinical feature products in both fits. Against a model using only the content rank and its square, including clinical and genetic information lowered error by 30.8% [5.6, 50.9]. Across 9,999 within-group shuffles of the content measurements, none scored as well. This checks dependence on correct matching within MYCN, ATRX and risk strata. It cannot identify a mechanism.
* **A tough comparison.** Applying the published log2 ratio cutoff of 1 by itself gave 0.1111 at diagnosis, very close to 0.1083, and 0.2308 at relapse, better than the combined model. The threshold comes from the test publication and makes a hard call. In the reverse diagnostic transfer, improvement over clinical and genetic information alone was 9.3% [−35.0, 40.8]. In a [post-scoring check](cutoff.json) we subtracted model error from cutoff error across 2,000 paired two-batch refits (seed 736). At diagnosis the difference in Brier units was +0.0029 [−0.0702, 0.0654]. At relapse it was −0.0249 [−0.1661, 0.0987]. After excluding marked pairs at relapse it was +0.0088 [−0.1490, 0.1527]. None resolves a winner.
* **Ranking and calibration diverged.** At relapse the combined model's AUC was 0.897. It predicted 18.8% positive on average versus 48.7% observed. Giving every sample a 50% probability scored 0.2500 and ranking content alone scored 0.2449. Treat the 12% relative reduction cautiously. Resampling test errors only with fixed fits gave a range of −0.8% to +23.4%. The same-lab comparison removes six explicitly linked diagnostic records from training. A sensitivity analysis omits marked pairs from testing. See the [relapse plan](RELAPSE.md) and [results and full refits](relapse.json).
* **Failed correction.** Centering on the median of MYCN-amplified tumors increased error versus ranking by about 21% at diagnosis and 12% at relapse. See [rationale](ANCHOR.md) and [all centering controls](anchor.json).
* **Time order.** US training had 115 known five-year outcomes. The main test excludes people censored before the horizon. Inverse censoring weighting also gave a loss. Neither three- nor five-year death or first-event comparisons met the stated criteria. We retained the reverse, tuning, high-risk, interaction and assay subset results in [results.json](results.json).

## What happens as a case evolves?

We updated a model of people known alive after year three with whether and when a first event had already occurred. We predicted death by five years and excluded unknown outcomes. No event after year three enters the predictors. This update measures observed disease history under care. These selected survivors differ from the group at diagnosis.

| Training → test | People tested | Gain from event history | Further gain from tumor measurements |
|---|---:|---:|---:|
| SEQC → validation | 150 | +26.6% | +0.6% |
| SEQC → US | 74 | +24.9% | +1.5% |
| US → Hartlieb | 64 | −12.4% | −14.8% |
| Hartlieb → US | 74 | +7.7% | +0.7% |

All four ranges for the extra markers span zero. The SEQC models used TERT RNA. The other two used content and C-circles. The [update plan](LANDMARK.md) and [full results](landmark.json) include earlier times, interaction controls, shuffles and resampling. The reverse fit had 1,988 usable resamples out of 2,000. We skipped training draws in which every outcome was the same.

## How specific was TERT RNA?

[SEQC](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE62564) and [its other release](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE49711) describe the same 498 tumors. After checking both sources and excluding missing MYCN, we kept 246 training and 247 validation cases. Their recorded endpoint was death from disease. The US table records vital status. We used the RNA rank of one transcript (NM_198253) in SEQC and gene-level TERT expression in the US. Neither directly measures enzyme activity.

The gain on known five-year outcomes was 2.2% in SEQC validation and 5.3% in the US. Both two-batch refit ranges span zero. Counting only test variability made the US result look stronger. In SEQC, 17 of 250 transcripts matched on expression median and spread did at least as well. After adjustment for five proliferation-related genes, TERT added 0.7% [−0.07, 1.48] with fixed predictions. See [RNA plan](RNA.md), [RNA scores](rna.json) and [refit ranges](relapse.json).

## A second test with both readings

[Meeser and colleagues](https://doi.org/10.1186/s13578-022-00896-2) published clinical and sequencing tables for 68 primary tumors. 64 had both readings and 63 had known five-year status. Training on US tumors, we examined a fixed rule that scores high when either content or TERT RNA ranks high. The estimated error reduction was −0.2% [−11.9, 10.1] versus clinical information. TERT RNA alone looked more promising, reducing error by 7.9% [−5.0, 20.1]. Allowing separate linear coefficients for both readings scored almost identically to TERT alone. No gain from combining the two was established. This comparison used only clinical predictors common to the two tables, omitting risk group and ATRX. See [two-marker plan](ROUTES.md) and [scores](routes.json).

**The studies overlap.** Meeser Table S3 identifies 42 RNA measurements as GSE49711. Only 21 of the other [22 from GSE211653](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211653) had known outcomes. There the estimated TERT gain was 5.7% [−16.1, 24.7] using full batch ranks and 1.9% [−23.3, 22.1] with the separate batch. These [post-scoring checks](OVERLAP.md) use only reported study accessions. See [all subgroups](overlap.json). We cannot certify distinct participants across publications. Do not pool these estimates or count them as independent replications.

## Interpretation and replay

The model has a measurement component and an update for earlier clinical events. It cannot simulate telomerase activation, proofreading accuracy, cancer incidence in healthy people, aging or the effect of a treatment. No treatment recommendations follow. A test of the original aging hypothesis would need repeated measures of telomere maintenance and copying errors in the same people **before** later health outcomes, with an independent validation population.

Seven plans are locally recorded with SHA-256 checks. The cutoff comparison was added after scoring. They have no outside timestamp. Later analyses followed earlier results. No family-wide significance claim is warranted. The assay inputs use within-batch midranks because US qPCR and European sequencing ratios have different scales. The method needs a comparison batch at prediction time. Fits standardize features on training subjects and leave the intercept unpenalized. Unless otherwise specified, fixed-model ranges resample 10,000 paired test errors. Full refit ranges hold the ridge penalty fixed. The AUC scorer counts probabilities within 1e-12 as ties after a solver cross-check found floating-point differences between identical clinical profiles. This corrected nine secondary AUC values without changing errors or decisions.

From the repository root in a clean Python 3.14 environment, run

```sh
python -m pip install numpy==2.5.4 openpyxl==3.1.5 scipy==1.18.1
python -m unittest tests.test_telo_clinical
python studies/telomere/clinical/replay.py ~/.cache/telobench-tumors --download --audit
```

In the standalone archive, run `python replay.py ~/.cache/telobench-tumors --download --audit` from its root. The optional SciPy audit shares table extraction, reconstructs designs and checks 20 fits in both directions using a separate optimizer. Omit `--download` for offline replay after caching. Use `--quick` for the first two tables and the demo consistency check. The full run checks all eight source files (about 41 MiB), all eight aggregate results and the offline demo. The demo alone needs no inputs. Replay checks the exact saved rounded results, so numerical library changes can require inspection.

Use a private local cache. Source terms apply. Keep records out of the repository, external AI services and shared archives. We thank the participants and families, Children's Oncology Group, TARGET, the German neuroblastoma studies, INFORM and SEQC. Source links and checksums cover [Koneru Table S1](https://doi.org/10.1158/0008-5472.22424629.v1), Hartlieb Supplementary Data 2 and 3, SEQC metadata and expression, and Meeser Tables S1 and S3. See [sources.py](sources.py), [relapse.py](relapse.py), [rna.py](rna.py) and [routes.py](routes.py).
