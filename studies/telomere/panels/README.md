# TeloBench · can a gene’s chromosome location improve a prediction?

[Open the offline comparison](demo.html) · [Array results](arm.json) · [Sequencing results](sequence.json) · [Original outcome test](results.json)

We hid six RNA measurements at once. We trained the simulator’s observation model on [283 neuroblastomas](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85047) and asked it to reconstruct the same six measurements in other tumor types. Giving extra weight to genes on the same chromosome arm cut mean squared error in three outside array groups. Neither adjacent lung sample group on those arrays met the same standard.

**What changed in the simulator?** Its new module can use chromosome location to assign different weights to measurements of other genes. The comparison model can see exactly the same inputs, but gives every input the same penalty. Both choose their own amount of regularization on training data. An arm is one side of a chromosome, separated from the other side by the centromere. Genes on the same arm may vary together for many reasons, including gains or losses of large chromosome segments. These expression tables cannot tell us which explanation is right.

**Scope.** This is a retrospective, unranked experiment. It estimates relative RNA levels in a group of samples at one time. The separate forecast of later outcomes failed. There are no direct measurements here of telomere length, telomerase activity, polymerase fidelity or the effect of an intervention. The study cannot establish a mechanism of human aging or a safe way to extend cell life.

**Most demanding test.** Giving the comparison model extra weight on highly correlated genes erased most of the advantage in lung tumors. [Three colorectal series without the known overlap](#colorectal-follow-up-and-overlap-check) retained gains of 1.61%, 4.74% and 3.94% against that stronger reference. We selected the tissue after seeing the initial tests. [Full comparison](colon.json)

## Location check

The six targets were ATRX (Xq), FANCM (14q), ACD (16q), DAXX (6p), BLM (15q) and BRCA1 (17q). All six are absent from every input matrix in this comparison. We used GPL570 annotation to locate the remaining 6,825 features. The six arms contributed 152, 210, 157, 220, 197 and 324 genes respectively. Within each test tissue, we ranked each probe, standardized it, averaged probes for each gene and standardized again. This requires an unlabeled batch. A hidden gene’s ranks define the scoring target only. The model cannot use that gene’s value for prediction.

Positive percentages mean lower mean squared error, calculated as 100 × (1 − model loss / comparison loss). The target unit is a standardized within-batch rank. The first 95% range resamples whole test samples in 2,000 paired draws. The second resamples training and test samples and refits in 250 draws, holding the training choices fixed. Both condition on the batch ranks. The last two columns compare with two more independently fitted controls. Each row is a separate comparison.

| Test group | Samples | Gain over all genes | Test range | Refit range | vs top 20 | vs same arm only |
|---|---:|---:|---:|---:|---:|---:|
| [Lung A](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19188) | 91 | +7.36% | +4.58 to +10.05 | +4.77 to +10.09 | +7.52% | +1.44% |
| [Lung B](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19804) | 60 | +3.14% | +0.19 to +6.27 | +0.52 to +6.75 | +7.70% | +6.22% |
| [Colon](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE17536) | 177 | +5.02% | +2.79 to +7.17 | +3.34 to +8.32 | +17.97% | +9.51% |
| Lung A, adjacent | 65 | −1.65% | −4.34 to +1.20 | −4.26 to +1.83 | +12.47% | +13.19% |
| Lung B, adjacent | 60 | −0.36% | −3.09 to +2.38 | −2.75 to +2.88 | +9.79% | +11.72% |

The new model fits a ridge regression using the all-gene sample similarity matrix plus a scaled version of the same-arm matrix. Each is the sum of feature outer products divided by feature count. Five training folds choose the penalty and arm multiplier separately per target. Zero is a permitted multiplier. The top-20 control selects genes by absolute training correlation within each fold. [Design and rules](ARM.md) · [Estimator](../../../biotwinbench/simulators/telomere_panels.py)

* **Was it just the two genes that motivated the test?** Across the other four genes the three gains were 9.79%, 3.32% and 4.10%. Individual failures included ATRX in Lung A (−1.61%) and BRCA1 in Lung B (−7.66%).
* **Does the location have to match?** Of 265 ways to assign all six arms incorrectly, 0, 2 and 0 matched or beat the correct assignment in the three tumor tests. Fixed equal weights and a fixed penalty removed the advantage from tuning on the correct labels. None matched or beat that fit. These are comparisons within a set of label assignments, not independent trials.
* **What if the sample is taken outside the tumor?** Gains over all genes disappeared in the two adjacent lung sets. The negative point estimates are uncertain. Some tissues came from the same people. We estimated no direct paired tumor versus adjacent effect and make no claim about healthy populations.
* **How far does it travel?** The three tumor tests total 328 samples. The series differ in disease and source but share one test platform. The smallest study has a lower bound close to zero. We have no independent lab replication, prospective enrollment or correction for the wider research program’s repeated hypothesis searches.

## A separate sequencing test

After the array tests, we chose [GSE81089 in Uppsala](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81089) and wrote down [the sequencing check](SEQUENCE.md). We measured performance in 199 Swedish lung tumors on a different technology. We refitted all methods in the same 283 training samples, using only the 6,732 inputs available across the tumor assays. No Swedish outcome or association was used to choose a model. Across the two phases there are 527 test tumor samples. Distinct studies do not certify independent people.

* Compared with the all-gene regression, the location model reduced primary FPKM error by **9.70%** (paired test range 7.42 to 11.86%, refit range 7.13 to 12.27%). It improved all six targets, including 12.16% on average across the four outside the original pair. It improved by 9.43% versus the top 20 and 4.58% versus the same arm alone. None of the 265 completely incorrect assignments did as well with tuned or fixed settings.
* At fixed unit penalty and equal kernel weights the gain over the corresponding fixed control was 18.01%. Among 199 alternative panels drawn from the same arms, 2 matched or beat it. Their median gain was 5.36%. The fixed comparison uses different settings for both models. The headline uses tuned models throughout. The panel comparison is descriptive, depends on these six arms and cannot establish a telomere-specific mechanism.
* Reprocessing the **same** tumors using normalized feature counts gave a 14.03% improvement over the all-gene fit. The same-arm-only model then did better than the combined model, which incurred 3.99% more error. The sequencing rule required only a positive gain over the all-gene control for the second normalization. It passed that narrower check.
* The 19 adjacent samples gave +1.62% (−3.92 to +7.45%) with FPKM and +7.53% (+1.05 to +14.68%) with normalized counts. The latter lost to both the sparse and arm-only controls. There were 6,550 usable input genes in this analysis. We have little evidence to draw a boundary between tumor and normal tissue.
* RNA table coverage uses [GENCODE 19 via UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/wgEncodeGencodeAttrsV19.txt.gz). We excluded the TC% summary row and 89 FPKM rows containing negative values before any fits. None of the six targets had a negative entry. For counts, we normalized by the sum of all gene rows per column before restricting to shared genes. The target counts can therefore contribute to the original library size. RNA abundance, normalization and copy number may all shape these results. [Chromosome-wide effects on expression have been studied before](https://pmc.ncbi.nlm.nih.gov/articles/PMC423261/). The contribution here is the held-out prediction comparison.

## A harder comparison changed our interpretation

After scoring, we gave the control access to every input and let it also upweight genes that best track the missing reading in training. Training folds chose either 20 genes or the same number as the chromosome arm, plus the penalty and weight. We then added the same-arm kernel to this stronger fit, refitting coefficients. [Post-scoring design](STRESS.md) · [Scores](stress.json)

| Group | Original location model vs richer control | Adding location to richer control (paired test range) | Other panels matching or beating the fixed gain, of 199 |
|---|---:|---:|---:|
| Lung A | +1.83% | +0.13% (−1.43 to +1.69) | 2 |
| Lung B | −0.53% | +0.17% (−1.57 to +2.16) | 39 |
| Colon | +6.35% | +1.75% (+0.47 to +3.03) | 24 |
| Lung C, sequencing | +3.59% | +1.10% (−0.26 to +2.48) | 2 |

Once the control learned which genes to emphasize, the additional benefit from chromosome location was clear only in the colon test. The six targets did not consistently outperform other panels on those arms. The 199-panel check compares a fixed unit-weight location model with a fixed all-gene model, separate from the richer control. No claim of a telomere-specific effect survives these tests.

## Colorectal follow-up and overlap check

**Count 324 tumor samples across GSE33113, GSE37892 and the microdissected part of GSE21510 in the follow-up summary.** [A prior study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3198572/) explicitly reports that GSE14333 and GSE17536 have overlapping samples. GSE17536 motivated our choice of tissue. We discovered the overlap after scoring. We kept the 290-sample result in the table and excluded that entire series from the summary. The training series is still NRC. No attempt was made to identify people. No guarantee of disjoint participants across public studies is possible here.

### Original three tests

We chose colorectal tissue because the earlier colon study was the only one with a clear incremental gain. We then froze the stronger comparison for [three more datasets](COLON.md). The same 283 neuroblastomas supply all fitting and tuning. The model had no colorectal training labels. All six RNA targets are hidden simultaneously.

| Series | Tumors | Error without → with location | Relative gain | Paired 95% test range | 95% refit range | Gain on other four |
|---|---:|---:|---:|---:|---:|---:|
| [GSE33113](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33113) | 90 | .6094 → .5995 | 1.61% | 0.15 to 3.09 | 0.19 to 4.02 | 0.68% |
| [GSE37892](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37892) | 130 | .4907 → .4674 | 4.74% | 3.18 to 6.28 | 3.09 to 6.71 | 2.92% |
| Overlap · [GSE14333](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE14333) | 290 | .6916 → .6741 | 2.53% | 1.51 to 3.51 | 1.43 to 4.17 | 2.38% |

All three groups passed the follow-up rule. The [aggregate scores](colon.json) report every target. The reference can use all genes and assign extra weight to those that best track a target in training. The full model also weights the correct chromosome arm. The earlier fit chose zero extra location weight for ACD and DAXX, so those two predictions did not change. BLM worsened by 0.57% in the 90-tumor group. BRCA1 contributed the largest relative improvement in each study. Removing any one target still left the average gain positive in each group, a check added after scoring.

None of the 265 completely incorrect arm assignments matched the real incremental score in any of the three series. The wrong labels did not get retuned. Two zero weights mean the assignments are not all distinct in their predictions. Treat this as a specificity check, not a p-value. The refit ranges use 1,000 paired resamples of training and test observations with the chosen predictor sets, penalties, ranks and weights fixed. Test-only ranges use 2,000 draws. Intervals omit the effects of selecting this tissue and model. No genetic or clinical intervention was evaluated.

The original three series contain 510 tumor samples before excluding the overlapping series. All use GPL570. The 130-sample series had 18 unavailable inputs out of 6,825, filled with centered zeros for both fits. The other two had full coverage. In GSE33113 six normal samples contained blank entries. We corrected the loader to exclude these six columns before checking for missing values, before scoring. No tumor targets were imputed.



### Check using another tissue preparation

We specified a [further check](TISSUE.md) after finding the overlap. In [GSE21510](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE21510) the same trained rule passed on **104 microdissected tumors**. Squared error fell from .5220 to .5014, a gain of **3.94%**. The 95% test range was 1.86 to 6.09% and the refit range was 2.10 to 6.43%. No incorrect arm assignment matched the result. Gain on the four targets excluding ATRX and FANCM was 3.10%. The gain remained positive after omitting any one target. All inputs were available.

[Separate descriptive checks](tissue.json) in the same series gave 4.21% (refit range 0.38 to 9.19%) in 19 homogenized tumors and 0.84% (−1.98 to +4.05%) in 25 normal tissue samples. These were neither pooled nor counted as separate replications. The RNA reconstruction signal may reflect chromosome dosage, assay or tissue composition. It does not establish a specific telomere pathway.

## How we got here

These were sequential exploratory questions. Each local plan has a pinned digest. A digest detects later changes and cannot establish priority or prospective blinding. The simpler clinical hypothesis failed first. No successful secondary test reverses it.

1. [Outcome plan](PLAN.md) and [mapping correction](MAPPING.md). We paired [SEQC sequencing](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE62564) with [SEQC arrays](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE49710) on the **same** 498 cases. In SEQC, 493 had the required clinical data and 445 had a known three-year status, including 75 deaths. In NRC these counts were 274 and 215, with 59 deaths. SEQC labels refer to disease death and NRC labels to overall survival. Exact cohort overlap cannot be excluded. Clinical data, selection, assays and event definitions can all differ.
2. [Hidden RNA plan](MASK.md). We removed the time dimension to ask whether groups of simultaneous readings helped reconstruct each other across those two cohorts. The result was uneven.
3. [Two-gene plan](PAIR.md). ATRX and FANCM were selected **after** the hidden RNA test. The more informative alternatives in that comparison suggested the chromosome hypothesis. The pair is unrelated to selecting test outcomes in the later chromosome analysis, but its role in choosing the hypothesis makes this exploratory.
4. [Chromosome plan](ARM.md) followed by the [new technology plan](SEQUENCE.md). We moved to different diseases and new test series, using the full six-target panel with unambiguous coverage. We used no earlier outcome information as a predictor.

### The outcome forecast failed

Our starting question was whether telomere-associated and replication-stress-associated RNA add to clinical information and eight cell-division markers. The two groups have overlapping functions. For context see [neuroblastoma telomere maintenance](https://pubmed.ncbi.nlm.nih.gov/32291317/) and [replication stress research](https://pubmed.ncbi.nlm.nih.gov/28673972/). The seven-gene model adds DKC1, ACD, ATRX, DAXX, BLM, FANCM and BRCA1 plus two interactions. [Complete scores](results.json) include additive, nonlinear growth, expanded, single-block and matched alternative models.

| Train → test | Growth Brier | Linked Brier | Relative gain (95% paired refit range) | Possible growth minus linked Brier with all missing labels assigned |
|---|---:|---:|---:|---:|
| SEQC sequencing → NRC | .14712 | .15443 | −4.97% (−15.49 to +1.55) | −.012620 to −.000643 |
| NRC → SEQC sequencing | .09798 | .10281 | −4.93% (−20.66 to +2.85) | −.007964 to −.000279 |

Brier score is mean squared probability error. Smaller is better. For each of the 59 or 48 unresolved test outcomes we took both possible contributions to the loss difference. Adding each minimum and each maximum gives the exact extremes for fixed forecasts across all label assignments. Neither extreme favors the seven-gene model. The uncertainty ranges can still include zero because they vary the training and test samples. People with missing baseline data are outside those bounds. Substituting the SEQC array also increased error in both directions.

NRC lacked the necessary TERT, POLD1 and POLE readings in the processed data. Within SEQC the corresponding RNA versus array rank correlations were .392, .817 and .214. In the original development and validation partition, adding an interaction between TERT and the mean of POLD1 and POLE changed error by +0.31% gain on sequencing, +0.11% on arrays and −3.34% on a platform swap. Every interval included zero. These are expression proxies for broadly acting genes.

### When we hid one reading at a time

Allowing the two blocks to predict one another reduced error by 6.24% (3.05 to 9.16) and 3.15% (−0.16 to 6.06) in opposite directions. Of 499 other panels matched for association with growth, 23 and 87 did at least as well. This failed the [two-direction check](mask.json).

We next asked whether the two best individual targets predicted each other. We trained on NRC and compared to a 17-gene model and then to a stronger model adding ten genes per target chosen from 6,136 candidates. In [105 neuroblastomas](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE73517) the apparent 34.98% gain fell to 1.66% (−2.48 to +6.00) against that stronger model. In [88 others](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16476) both comparisons were negative. The stronger comparison was also uncertain in [breast](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42568) and [kidney](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE53757) tissue. [Pair scores, alternatives and intervals](pair.json)

## Reproduce

The offline chart needs no network. The full rebuild uses Python 3.14 and the [pinned dependencies](requirements.txt). From the checkout or extracted archive root, use a new cache with space for about 600 MB. The input files are public processed study tables and annotations. Keep that cache private. Source licenses and use conditions apply separately. The archive contains only code, plans, documentation, aggregate results and the demo.

```sh
python -m pip install -r studies/telomere/panels/requirements.txt
export OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
cache=$(mktemp -d)
python -m unittest tests.test_telo_panels
python -m studies.telomere.panels.arm "$cache" --download
python -m studies.telomere.panels.sequence "$cache" --download
python -m studies.telomere.panels.audit_arm "$cache"
python -m studies.telomere.panels.evaluate "$cache" --download
python -m studies.telomere.panels.mask "$cache"
python -m studies.telomere.panels.pair "$cache" --download
python -m studies.telomere.panels.verify "$cache"
python -m studies.telomere.panels.stress "$cache"
python -m studies.telomere.panels.colon "$cache" --download
python -m studies.telomere.panels.tissue "$cache" --download
python -m studies.telomere.panels.audit_colon "$cache"
python -m studies.telomere.panels.view
```

Use the same cache without `--download` for offline reruns. Each downloader checks SHA-256 against pinned bytes. A changed upstream file stops verification. The numerical audits use the same data loaders and different solvers. They check point estimates, not independent curation or bootstrap coverage. Replays compare rounded results exactly. Different numerical libraries can perturb the last digits. No treatment, patient risk estimate, leaderboard points or version change follows from these tests.
