# Can a second signal improve a telomere forecast?

[Open the demo](demo.html) · [Length plan](PLAN.md) · [Proliferation plan](PROLIFERATION.md) · [After scoring](AUDIT.md)

[Next study and local evaluator](OUTSIDE.md) · Baltimore cohort access remains unconfirmed. Only the synthetic rehearsal has run.

**No reliable advantage in these tests.** The best predictor of a second relative length reading in 24 leukemia cases used only the first length. Replacing RNA with measured enzyme activity in a second study produced a near tie. A separate test of later proliferation selected no extra weight for the proposed telomere and copying interaction.

These are retrospective checks of the observation and prediction layer of BioTwinBench. The analyses use public cancer studies. They do not estimate normal aging rates, individual cancer risk, or the effects of changing telomerase. The datasets cannot link enzyme activity, copying errors, telomere dynamics and subsequent cancer in the same people. No official scores changed.

## Direct follow-up

[Olbertova et al., Supplementary Table 3 A–B](https://doi.org/10.1186/s12885-022-09221-z) includes paired measurements in 26 people with chronic lymphocytic leukemia selected for TP53 clonal evolution. Two lacked starting hTERT RNA. The authors had reported no clear association with length change. Their relative telomere length is a study-specific ratio of sample and control negative delta Ct values. Treat it as an assay reading. It has no conversion here to physical length. The hTERT assay measures RNA, which can differ from enzyme activity.

Each row below predicts the later reading with that person held out. Lower errors are better.

| Model | Mean squared error | Mean absolute error |
|---|---:|---:|
| Repeat first length | .012808 | .09083 |
| Average of other follow-ups | .007921 | .07569 |
| Linear fit on first length | **.004621** | **.05573** |
| Six starting variables | .009406 | .07976 |
| Six plus hTERT RNA | .010399 | .08434 |

The six are starting length, age at diagnosis, sex, prior therapy, time to first specimen and first TP53 variant allele fraction. We reselected the ridge penalty inside each training fold. Gains are 100 × (1 − model MSE / control MSE). Adding hTERT helped 13 individuals but increased overall squared error by 10.56%. The paired 95% range for gain was −22.60% to −1.04% with predictions fixed. After deleting each person and repeating all fits, gain ranged from −36.21% to +2.36%. The interval omits uncertainty from overlapping training sets. Shuffling the RNA column did at least as well 188 times in 199 attempts.

In nine complete cases the second listed month did not exceed the first. We followed the specimen labels and made no annual rate calculation. On the 15 increasing pairs gain was +8.98% (−37.19% to +43.30%), still behind length alone. Among 19 with lymphocyte doubling time, its interaction with hTERT gave +3.88% (−0.40% to +11.29%) over separate effects and +2.94% (−1.37% to +9.35%) over separate effects with curvature. Neither passed the planned checks. Doubling time cannot count actual divisions.

[Remes et al., Table 2](https://doi.org/10.1054/bjoc.1999.0970) contains 45 samples from 16 lymphoma cases. Six had diagnosis length and activity plus later mean length. We used the earliest strictly later month with mean length, averaging ties. The second signal here is measured telomerase activity. A rank model trained in leukemia used the lymphoma group's starting length mean and standard deviation for scale. This assumes that the ordering of RNA in one disease transfers to activity in another. The study cannot validate that assumption.

| Lymphoma forecast | MSE in squared kilobase pairs |
|---|---:|
| Repeat first length | .85167 |
| Transfer using first length | .72749 |
| Transfer with enzyme activity | .72690 |

Raw and tumor-fraction-adjusted activities had identical ranks. The gain was +0.08%. Of 720 assignments including the observed one, 313 did at least as well. Dropping each test person from scoring gave −1.40% to +6.46% with baseline scales fixed. Six observations are too few to establish transfer.

## A different question about proliferation

Can a starting RNA profile rank later MKI67 RNA or a Ki-67 stain? We used baseline profiles from the treated pairs in [GSE105777](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE105777) to predict second-biopsy MKI67 RNA. The 157 pairs trained the model. Two other series supply outcomes. [GSE153470](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153470) supplied 81 matched RNA pairs. [GSE87411](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87411) supplied 109 pairs from [Z1031B](https://pubmed.ncbi.nlm.nih.gov/28045625/). We used the recorded later Ki-67 percentage field, without assigning an exact date from its label. Of 98 pairs with exact numeric starting and later percentages, 84 had observed starting MKI67 RNA. The 98-person sensitivity set contains the 84 and cannot independently confirm their results.

The studies were used in earlier RNA work. Baseline ranks, observed-probe coverage and eligibility depend on the study population. Missing baseline RNA predictors receive the centered value. The reference uses 10,572 shared genes, including the tested genes, plus optional extra weights on proliferation and receptor genes. The new terms give 117 telomere genes and seven copying or repair genes extra weight and allow products between their RNA levels. Neither DNA copying mistakes nor enzyme activity were measured here.

| Mean squared error of standardized ranks | Later stain, 84 | Later RNA, 81 |
|---|---:|---:|
| Starting MKI67 RNA model | 1.264 | 1.191 |
| Proliferation panel | 1.223 | **1.128** |
| Whole profile reference | 1.185 | 1.228 |
| Add selected panels and interaction | 1.185 | 1.228 |
| Remove both panels from whole profile, exploratory | 1.201 | 1.215 |
| Force interaction weight of 0.1, exploratory | 1.189 | 1.234 |

Lower is better. Starting stain alone scored 1.006 on the 84 stain pairs. Training chose a whole-profile weight of 10 and zero for every extra term. The resulting zero gain and zero-width conditional intervals reflect identical models. They provide no estimate of a biological null effect. At fixed reference weights, 64 and 82 of 99 random panel pairs did at least as well on stain and RNA, respectively. Removing both panels had opposite effects in the two studies. Forcing a link raised rank error 0.40% and 0.54%, while reducing it 0.62% on all 98 stain pairs.

**Separate calibration using local outcomes.** Fitting a linear model of log(1 + later percentage) on log(1 + starting percentage) in the other patients, then adding the frozen whole RNA score, reduced held-out error from .694 to .660. After scoring, 2,000 paired resamples of both studies gave a gain of 4.86% (−7.50% to +15.53%). With a curved comparator it was 4.48% (−8.40% to +15.39%). Eight of 499 training-label shuffles did as well against that control. The shuffle test addresses random labeling at fixed settings. It cannot establish a precise effect. Among all 98 the linear gain was 11.63% (−4.01% to +22.48%). Repeated copies of each test person were held out together. The kernel weights stayed fixed. This check uses local calibration, and any improvement would belong to the broad profile. It cannot specifically credit telomere biology.

## Reproduce

From the project or extracted archive root with Python 3.14, use a fresh environment and private temporary directory. The source readers verify checksums before parsing. The archive contains no individual records. Terms for public source studies apply separately.

```sh
python -m pip install -r studies/telomere/checkpoint/requirements.txt
export OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
python -m unittest tests.test_telo_checkpoint
cache=$(mktemp -d)
python -m studies.telomere.checkpoint.evaluate "$cache" --download
python -m studies.telomere.checkpoint.proliferation "$cache" --download
python -m studies.telomere.checkpoint.audit "$cache"
python -m studies.telomere.checkpoint.view
```

Omit both download flags to repeat offline with a populated cache. The audit recalculates the nested fits via augmented least squares, enumerates the activity assignments, checks the chosen kernel with direct deletions and performs exploratory comparisons. [Length results](results.json), [proliferation results](proliferation.json) and [audit](audit.json) contain aggregate figures. Plans are local records of decisions, without external registration. The original studies and some measurements were known. Report all comparisons as exploratory.
