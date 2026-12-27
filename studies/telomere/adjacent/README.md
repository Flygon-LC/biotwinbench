# Can neighboring tissue fill the gap?

[Interactive demo](demo.html) · [Original plan](PLAN.md) · [Later sequencing checks](SEQUENCING.md) · [Within-tumor test](WITHIN.md)

**The link did not hold up across studies.** A model trained on liver cancer samples from China did better in one RNA sequencing cohort when given six additional readings from the same person's neighboring tissue. Two more sequencing studies disagreed. In Singapore we also checked who died or had a recurrence earlier. Neither forecast improved reliably.

This is an unranked research extension of TeloBench and PolFidelityBench. The simulator estimates conditional RNA levels and relative event risks. It does not simulate DNA synthesis or telomere elongation. The results are retrospective. No official model scores changed.

## What was measured

[Shelterin](https://pmc.ncbi.nlm.nih.gov/articles/PMC9351484/) is a complex of proteins at chromosome ends. [DNA polymerases](https://pmc.ncbi.nlm.nih.gov/articles/PMC7050493/) copy DNA. We studied RNA messages for these proteins. A high RNA reading does not measure enzyme activity, error rate or telomere length. The nearby liver can be diseased. All samples were collected from people already diagnosed with cancer, so we cannot estimate who will develop cancer.

[Hoshida and colleagues](https://pubmed.ncbi.nlm.nih.gov/18923165/) previously studied outcomes using gene expression in liver tissue next to a tumor. We ask a narrower question. Beyond other genes in both samples, do the six shelterin messages in the neighboring sample add transferable information? These RNA measurements cannot directly test the result of the [earlier direct length study](https://doi.org/10.1371/journal.pone.0166828).

## 1 · Hide one tumor measurement

Train each model on the same 213 paired samples from [GSE14520](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE14520). Leave one tumor gene out of every input and predict its relative reading. Compare a tumor-only model with two richer alternatives. The **context** model adds other RNA signals from the neighboring tissue. The **paired** model also adds nearby shelterin. Each model is fit separately. All coefficients travel unchanged to each test dataset.

Positive numbers below mean lower mean squared error. The first comparison was the primary question. Each cell compares paired against context. Brackets give 95% resampling intervals in percentage points of relative error reduction. The final column changes the comparator to tumor alone for polymerase.

| Study | Pairs | Hidden shelterin | Hidden polymerase | Polymerase vs tumor only |
|---|---:|---:|---:|---:|
| [Singapore](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE76427) | 52 | −0.03 [−10.99, 4.60] | −0.74 [−13.55, 6.81] | −13.82 |
| [TCGA LIHC](https://xenabrowser.net/datapages/?dataset=TCGA.LIHC.sampleMap%2FHiSeqV2&host=https%3A%2F%2Ftcga.xenahubs.net) | 50 | −1.88 [−13.42, 4.62] | +6.32 [−8.81, 14.64] | +8.92 |
| [GSE124535](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124535) | 35 | +1.83 [−15.52, 11.44] | +3.43 [−16.47, 15.32] | +0.03 |
| [GSE144269](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144269) | 70 | −2.37 [−13.49, 3.89] | −2.78 [−17.20, 6.26] | −25.96 |

**What made TCGA interesting?** Polymerase prediction improved for both POLE (+5.25%) and POLD1 (+8.16%). Deleting any one test person left the average gain between 4.78% and 7.55%. No panel among 500 alternative panels matched the observed improvement. Only seven of 500 reassignments of the same six nearby readings across people matched it. These tests hold the people fixed. Resampling people from both cohorts and refitting gave much wider uncertainty.

**Why we stopped short of calling it a finding.** The Singapore test went the other way. The final two rows are follow-up tests selected after seeing TCGA. In the smaller series an improvement for POLE outweighed a loss for POLD1. In the larger one the full model increased error against the tumor-only fit by 25.96% [7.82, 64.10]. No dataset met the planned criteria. [Initial results](results.json) and [follow-up results](replication.json) include all targets, deletions, penalty changes and replacement tests across the two files.

## 2 · Predict later events in Singapore

Fit on 207 people with complete clinical data in China. The context model includes age, sex, BCLC and TNM stage, six tumor RNA averages and five nearby RNA averages. The paired model adds the nearby shelterin average. Score the observed event against everyone still being followed, using mean log probability relative to equal odds. Higher is better. These numbers are in natural log units per event.

| Outcome through year five | Events / people | Clinical | Context | Paired | Paired minus context, 95% interval |
|---|---:|---:|---:|---:|---:|
| Death | 10 / 52 | 0.209 | 0.212 | 0.200 | −0.012 [−0.163, 0.118] |
| Recurrence follow-up | 20 / 50 | 0.079 | −0.061 | −0.067 | −0.006 [−0.120, 0.109] |

Adding the product of tumor and nearby shelterin averages to the paired model also reduced the point scores. Clinical stage definitions, patient selection and recurrence endpoints can differ between studies. We interpret the reported 1 flags as events and 0 as censored. We use the supplied follow-up clocks and cannot independently verify collection dates. No absolute risks, intervention effects or individual clinical recommendations follow. These are small retrospective checks.

## 3 · Remove the need for a second sample

After seeing the paired results, we tested whether shelterin RNA helped recover the polymerase readings within a tumor. We added [240 previously unused tumor arrays](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE36376) for this test only. The source fit used no new people. Compare three refits at penalty 0.1.

| Within-tumor model | New cohort mean squared error |
|---|---:|
| Simple averages and the other polymerase | 0.7460 |
| Detailed replication and proliferation inputs, polymerase partners, no shelterin | 0.9144 |
| Same detailed inputs plus shelterin | 0.8658 |

Shelterin reduced error by 5.32% [−4.96, 12.01] compared with the second row. Even though reassigning shelterin across people hurt predictions, 195 of 500 panels matched on expression, variation and proliferation association scored at least as well. The detailed model lost 16.06% to the simple control at the fixed penalty. Increasing the penalty to 1 reversed that comparison to a 5.30% gain. Neither gene group passed the [within-tumor criteria](WITHIN.md). [Every within-tumor score](within.json).

## Reproduction and limitations

With Python 3.14, from the repository root, run

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1
python -B -m unittest tests.test_telo_adjacent
python -B studies/telomere/adjacent/replay.py ~/.cache/telobench-adjacent --download
```

Inside the standalone zip, use `python -B replay.py ~/.cache/telobench-adjacent --download` instead. Omit the download flag for offline replay. Allow several minutes. The cache must be private and outside the checkout. The bundle contains code, plans, a standalone HTML demo and aggregate scores only. Public source terms apply to downloaded data. The downloader verifies SHA-256 digests. If a source changes, investigate before updating any digest.

* The [original plan](PLAN.md), [replication rules](REPLICATION.md), [additional sequencing tests](SEQUENCING.md) and [within-tumor plan](WITHIN.md) record the analysis order. They are internal notes without an external timestamp. The published data and related scientific findings were already available. We did not link records between studies and cannot exclude participant overlap.
* [Source alignment](sources.py) uses supplement ID and Affy_GSM on GPL3921, patient ID on GPL10558 and paired TCGA 01/11 sample types. Use complete single-symbol probes, median across probes per gene, no cross-platform identity guesses. GSE36376 has blank values in unrelated probes. No study gene needed an incomplete probe. [Sequencing alignment](replicate.py) verifies the supplied titles and tissue flags, retaining unique gene symbols and complete pairs. GSE124535 has constant non-tumor ALB, assigned centered rank zero. GSE144269 counts are divided by each library total.
* Each input gene is ranked within tissue and site using midranks with population standard deviation scaling. This requires a batch including the other unlabeled test inputs. It cannot predict an isolated specimen on an absolute scale. The hidden transcript is ranked separately as the outcome. The [simulator](../../../biotwinbench/simulators/telomere_adjacent.py) uses ridge regression on standardized predictors with gene-wise refits and a penalized Cox model for events. Tied events use Breslow risk sets, skipping events without another person at risk. Clinical predictors use the supplied age, binary sex, ordinal BCLC (0/A/B/C) and TNM grouped I/II/III.
* The original replacement tests match each gene to one of its 100 nearest available alternatives by source mean and standard deviation, adding proliferation correlation for the within-tumor test. The common gene universe depends on platform coverage. Panel replacements refit in China. Shuffles keep the fit and break test pairing. Tail fractions include one extra draw for the observation. These are specificity diagnostics, with no multiplicity correction.
* We used 1,000 participant bootstrap samples per comparison, preserving pairs. Each draw refits in China and reconstructs test ranks. The intervals describe sampling variation within these cohorts. They cannot quantify uncertainty across future sites. [Numerical audit](audit.py) separately reconstructs key point estimates by augmented least squares and BFGS. It shares source parsing and cannot detect a source annotation error.
