# Does a chromosome map help forecast a later biopsy?

[Interactive comparison](demo.html) · [First plan](PLAN.md) · [Shared rule](SHARED.md) · [Stress tests](AUDIT.md)

The original five-gene prediction failed. A follow-up model that learned a common rule across thousands of genes made **slightly better forecasts of relative RNA levels** in a wider telomere panel. The broad genome comparison missed its own two-study standard. The panel was defined before fitting the shared model, after seeing the first five-gene result. This is an exploratory finding in public retrospective data. All official scores remain frozen.

## How much did the map add?

The task is to predict which tumors will have higher or lower expression of each gene at the next biopsy. Every model can see the gene’s own starting value. The strongest comparison also sees thousands of other genes, learns which move together and calibrates how much to trust each forecast. We add two readings computed entirely from the first biopsy, the average across other genes on the same chromosome arm and the average across its closest 20 other genes on that arm. Both models refit their weights. The simulator learns how much of that spatial pattern tends to persist. It does not observe DNA copy number.

| Outside study | Pairs | Genes | Refitted control MSE | With map | Relative error reduction | Expanded control check |
|---|---:|---:|---:|---:|---:|---:|
| [GSE153470](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153470), two weeks | 81 | 99 | 0.7989 | 0.7941 | 0.60% [0.24, 0.94] | 0.51% [0.18, 1.22] |
| [Z1031B](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87411), two to four weeks | 109 | 97 | 0.7707 | 0.7648 | 0.76% [0.20, 1.30] | 0.74% [0.10, 1.68] |

The differences are small. For scale, predicting from the starting level alone with a fitted intercept and slope gave errors of 0.8111 and 0.7796. The wider model improved on both. Ranges are conditional 95% bootstrap intervals. They do not account for choosing a research direction after earlier experiments or testing several panels.

**How specific is it?** None of 99 shuffled location maps matched the correct one in either study. With the expanded model, omitting any one arm of scored genes left a gain of 0.40–0.64% and 0.61–0.82% respectively. We also drew 999 panels of other genes with the same number on each arm. In GSE153470, 163 had at least as much gain. In Z1031B, none did. These are descriptive ranks. Chromosomal structure appears useful beyond this gene set, and differences in assay quality or coexpression could also explain the panel distinction.

**What this leaves open.** The model can exploit stable differences between tumors, cell mixture, tissue sampling and measurement noise. It might simply average away some noise in the initial biopsy. The untreated group also improved. This comparison cannot separate treatment response from other changes, show that someone benefits from treatment, establish a telomere mechanism, or measure telomere length, telomerase activity, DNA copying errors, cancer risk or human aging.

## Failure cases and other studies

1. The [first comparison](results.json) predicted ATRX, ACD, DAXX, BLM and BRCA1 separately with a shared regularization grid. Giving same-arm and nearby genes extra weight lowered squared error by 1.20% in GSE153470 and raised it by 0.30% in Z1031B. Both intervals crossed zero. Two secondary tests also failed to show consistent gains. POLE and POLD1 together gave −1.32% and +1.83%. TERT and FANCM were unavailable in the training series. We trained their separate forecast in GSE153470 and got −0.37% on Z1031B and +0.77% on the small two-week GSE59515 group.
2. In the [shared forecast](shared.json), the primary comparison across remaining genes gave +0.36% [0.14, 0.54] in GSE153470 and +0.06% [−0.38, 0.49] in Z1031B. Revisiting just the original five with the shared rule also gave inconclusive results.
3. The wider telomere panel gave positive estimates at two weeks in three Edinburgh series. At about three months, two of the three ranges included zero. Participants may overlap between series or visits. We do not pool them. The letters refer to the demo.

| Additional cohort | Paired at early / late | Early gain | Late gain |
|---|---:|---:|---:|
| A · [GSE59515](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE59515) | 25 / 25 | 0.61% | 0.07% |
| B · [GSE20181](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20181) | 58 / 56 | 1.05% | 0.76% |
| C · [GSE55374](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE55374) | 10 / 13 | 1.16% | 0.26% |
| Untreated · [GSE105777](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE105777) | 56 / — | 0.92% | — |

An additional [before and after systemic therapy series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE32072) had 21 treated pairs and gave +1.25% [0.34, 2.18] against the shared refit. A simpler genome ridge model scored 0.9675 against 0.9677 with the map. Even the positive comparison here does not establish the best absolute forecast.

We excluded both groups in [GSE31161](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE31161). Matching by treatment group and the numeric label in the title gave little evidence of reliable pairing. Only 2 of 127 TT2 and 0 of 33 TT3 putative pairs passed the nearest-profile check. Blank follow-ups cannot match. This is a check on the proposed pairing rule, not a finding about the source study. We kept no scores and did not use the similarity check to reassign identities. We also avoided adding GSE5462 given overlap concerns with GSE20181, GSE28844 for lack of a verified common key and GSE130788 because some profiles are already expressed relative to baseline.

## How the simulator makes a forecast

* **Sources.** Use public processed GEO matrices and platform annotations, each pinned by SHA-256 in [sources.py](sources.py) or [shared.py](shared.py). Fit only on the 157 treated pairs in GSE105777. The separate TERT/FANCM comparison uses 81 pairs. Pair only within each series and arm using source labels. GSE153470 describes 112 women and supplies 81 expression pairs. Z1031B contains 109 pairs. Individual gene counts can be lower when probes are missing. No cross-study subject linkage was attempted. The independent studies use different array platforms. The data cannot prove participant disjointness.
* **Target.** Within each group and visit, standardize the available ranks of each probe, average within single-symbol annotations, then standardize the resulting gene ranks again. Use baseline probe coverage of at least 80%, no constant probes, and zero for unavailable other inputs after standardization. Exclude missing own outcomes and baseline readings. Only baseline availability determines the 8,077 shared input genes. The later batch defines relative outcome ranks and eligibility for scoring. This is a batch forecast conditional on published normalization, which may itself use multiple visits. It cannot forecast absolute expression for a single new patient.
* **First model.** In five training folds tune ridge weights on the genome, the 50 strongest baseline correlates, the same arm and a 10 Mb window using the grid in the first plan. Always include the starting level and an intercept without penalty. The comparison can tune the first two weights again. No outside outcomes tune this model.
* **Shared model.** Build out-of-fold forecasts for all training genes, including the nine originally considered where available. The starting level, own linear forecast, genome ridge, genome ridge with a free starting-level effect, and signed averages of the strongest 10 and 100 baseline correlations enter a shared linear fit. Both ridge forecasts use the mean genome kernel with unit ridge. Train the map version with the two additional spatial terms. Use GPL10558 chromosome arms and annotated gene starts. Resolve distance ties by symbol order. Refit first-stage forecasts on all 157 development pairs before transfer. Each gene’s location averages exclude the gene itself. Never give a held-out patient’s later reads to either model as inputs.
* **Panel definition.** Exclude the nine previously examined genes from broad and telomere scores. Seven were in the shared vocabulary. Count a gene as telomere-related if the biological process field of its GPL10558 annotation contains “telomer”, case insensitive. This legacy annotation is broad and incomplete. Require 80% complete pairs for a scored gene. Use equal weight for eligible genes. Error reduction in percent is 100 × (1 − mapped MSE / comparison MSE). Negative values mean worse forecasts.
* **Uncertainty.** The first study uses 2,000 test draws and 500 joint refits. The shared model uses 2,000 test draws and 500 refits of the combination on resampled development people and fresh test resamples. The latter are shown above. People carry all their measurements together, with fixed ranks and eligibility. The shared model holds per-person gene weights and first-stage forecasts fixed. The [expanded stress test](audit.json) retrains the combination just on the telomere panel and adds positive and negative top-20 correlation summaries and the squared starting level to both sides. It regenerates the external first-stage forecasts on each of 500 training resamples, retaining the original out-of-fold inputs for fitting combination weights. The four MSE entries are the subgroup control, subgroup with map, expanded control and expanded with map. The separate computation verifies the original shared telomere losses to within 0.0000001.
* **Scope.** The [shared plan](SHARED.md) was written after the initial results. The [audit plan](AUDIT.md) came after seeing the breast subgroup results. Both are local records. There was no blinded adjudication. The retrospective estimates condition on being sampled twice.

## Replay

**Quick check without any downloads.** From the archive or repository root run `python studies/telomere/interval/replay.py`. It uses only the Python standard library. Three aggregate 10 × 10 matrices contain the average pairwise products of nine features and the observed outcome. The script fits both final models on training moments, then calculates squared errors on the two outside panels. This checks the last step independently of the scientific Python code. Recreating baseline features or intervals requires the full replay.

The demo lets you mix the forecasts. With weight 0 you get the refitted comparison. With weight 1 you get the fitted chromosome model. A negative weight reverses the adjustment. These alternatives came after scoring and are illustrations only.

Use Python 3.14 from the repository or extracted archive root. The demo opens offline. Rebuilding the numerical results requires about 450 MB of public downloads. Keep the cache outside version control.

```sh
python -m pip install -r studies/telomere/interval/requirements.txt
export OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
cache=$(mktemp -d)
python -m unittest tests.test_telo_interval
python -m studies.telomere.interval.evaluate "$cache" --download
python -m studies.telomere.interval.shared "$cache" --download
python -m studies.telomere.interval.audit "$cache"
python -m studies.telomere.interval.moments "$cache"
python -m studies.telomere.interval.view
```

Reuse the same cache and omit both download flags to work offline. The replay rejects altered source bytes or plans. The reported forecasts use only public, processed tables. The archive includes code and aggregate results only. See [the simulator module](../../../biotwinbench/simulators/telomere_interval.py) for the shared implementation.
