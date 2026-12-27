# When a repeat pattern occurs twice, how much longer does the end look?

[Interactive results](demo.html) · [Main plan](PLAN.md) · [After scoring](STRESS.md) · [Visibility](VISIBILITY.md) · [Transfer](TRANSFER.md)

**An association survived a change of reader. A reliable prediction advantage did not.** Among 37 matched pairs, 26 had a longer median observed span on the labelled side. Across 25 equally weighted human samples, the average difference was **988 base pairs** (95% resampling range 61 to 1,779). The distance between the two annotated starts averaged 784 bp. The unexplained difference was 204 bp (−658 to 943).

This is retrospective work on the same samples in one public project. A read can stop short of the tip. Longer stretches may make duplicated patterns easier to recognize. These data cannot establish that a duplication added a particular amount of DNA, that either copy is growing, or that telomerase or polymerase activity explains the difference. There are no aging, health or treatment outcomes. No leaderboard points.

## What the comparison changes

[Dubocanin and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) report finding 50 arrays with duplications among 2,408 reviewed arrays. We used the authors’ [Figure 4 notebook](https://github.com/StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis/blob/616eac09c5a11998a7c5d0067c71d218a645cdb3/Fig%204%20and%20S13.ipynb) and [public tables](https://s3.kopah.uw.edu/dubocd/index.html) from HPRC R2. We had seen their result and studied these data before. The plan hashes check local file integrity. They provide no independent timestamp or guarantee of blindness.

* We reproduced the notebook's 23.12% median excess (1,258.5 bp) over 38 haplotypes. It pools labelled nanopore reads for a haplotype and compares them to all other reads in the sample. Restricting the comparison reads to that haplotype gave 17.94% (1,151 bp). Giving ends equal weight before taking medians gave 21.93% (1,097.5 bp).
* We then compared the two copies of the **same chromosome end**, scoring the signed gap in median PacBio HiFi span with labels from Oxford Nanopore (ONT). The platforms share assembly boundaries. They agreed on direction 64% of the time after sample weighting.
* As in the notebook we dropped three nested ancestral rows. Of 49 sample-end pairs in the remaining 50 labels, one had both copies labelled. We required unique autosomal contigs, both copies represented on both platforms, 2 kb flank and 1 kb telomeric sequence. We removed repeated molecule IDs within and across platforms in each sample. Forty-five pairs had eligible reads and 37 had at least three per copy on each platform. The other copy lacks a label. We cannot establish it was reviewed and negative.

## Prediction check

Predict a gap of one spacing, measured from the start of the first block to the start of the second. For each regression add that fixed offset and refit the remaining error. Train on other samples, retuning each regression by holding out whole samples inside training. Weight ends equally within sample. Report the reduction in mean squared error (MSE) and root mean squared error in bp. Positive percentages favor spacing.

| Comparator | RMSE before → after | MSE reduction | Paired 95% range |
|---|---:|---:|---:|
| Equal copies | 2,632 → 2,360 | 19.60% | −6.07 to 48.68% |
| Average signed gap | 2,520 → 2,424 | 7.50% | −23.50 to 29.70% |
| ONT counts, flank and whole-read length | 2,466 → 2,323 | 11.22% | −26.35 to 30.69% |
| Above plus ONT gap and assembly gap | 2,160 → 2,120 | 3.70% | −29.01 to 22.41% |

**The rule failed the main plan.** Each interval includes a loss. In the last comparison, mean absolute error rose from 1,642 to 1,667 bp. Learning the spacing coefficient freely raised MSE by 0.12%. The strong control may already capture the effect of a duplication. It asks how much more knowing the exact spacing contributes.

All intervals here resample samples together 10,000 times at fixed predictions. They omit training variation and do not correct for multiple comparisons or shared chromosomes. A separate augmented least-squares solver checked the four technical and length-based fits. [Results](results.json) and [audit](audit.json) include the diagnostics. We corrected the chromosome exclusion to drop entire training samples sharing any evaluated chromosome. We also suppressed self-prediction in secondary platform summaries as recorded in the stress plan.

| Stress test | Samples | Pairs | Gain vs equal | Gain vs strong fit |
|---|---:|---:|---:|---:|
| Exclude training samples sharing tested chromosomes | 25 | 37 | 19.60% | −6.20% |
| Five reads per copy on each platform | 16 | 23 | 38.90% | 34.55% |
| Exclude chromosome 19 | 19 | 29 | 46.10% | 3.81% |
| Both ONT medians reach second block end | 24 | 35 | 16.12% | 8.37% |
| Three reads reach it on each copy on both platforms | 22 | 30 | 15.03% | 1.24% |

All strong-fit ranges here include zero. The last row selects on the outcome. All 37 pairs already met the three-read reach requirement on ONT alone. Omitting just one sample at a time gave gains from −3.26% to 8.47% against the strong fit, reweighting fixed predictions.

## Could a selection rule do this?

[Exploratory checks](visibility.json) reused 491 other-end comparisons within the same samples. We transferred each spacing to other chromosomes with neither copy labelled and randomized which copy was called positive. Ends can recur. Even without genuine labels, always favoring the longer ONT median produced a 605 bp mean HiFi gap and 3.39% gain over equal lengths. The real minus simulated gain was 16.21 percentage points (−8.66 to 44.64). Always favoring more ONT reads reaching the endpoint gave −14.14%, and favoring a larger fraction reaching it gave −3.95%. The demo interpolates exact expected losses under these assignments for the median rule. The groups differ in span distribution. This exercise cannot determine the actual annotation process.

Predicting individual spacings instead of a common 906 bp from the study gave 6.51% (−26.58 to 27.97%). With the answers visible, fitting an intercept and a nonnegative scale achieved at most 20.24% over zero. Of all grouped sign reversals, 1.36% by sample and 4.59% by chromosome did as well as the fixed spacing against zero. This tests sign alignment under exchangeable signs, a doubtful assumption given label visibility. It does not test incremental gain over regression. The seven 19p pairs averaged −225 bp, versus +1,458 elsewhere. These comparisons were chosen after scoring.

## Does repeat similarity help in other people?

A [separate model](transfer.py) used repeat similarities to other samples at the same end. We reserved the entire ONT and Fiber-seq panels, predicting log(1 + bp) differences from the remaining assembly data. The model weighted other samples’ gaps by how much the same-numbered copies resembled each other compared with opposite copies. The refitted control already knew the distribution of similarities. No test sample contributed a reference gap. Panel membership differs from the primary analysis and some samples recur across analyses.

| Test at 200 bp | Samples | Ends | MSE reduction vs refitted control | Paired 95% range |
|---|---:|---:|---:|---:|
| ONT panel, assembly | 47 | 554 | 0.07% | −0.64 to 0.86% |
| ONT panel, read upper quartile | 44 | 456 | −0.04% | −1.07 to 0.87% |
| Fiber panel, assembly | 21 | 422 | −0.15% | −0.61 to 0.30% |
| Fiber panel, read upper quartile | 21 | 408 | −1.39% | −2.24 to −0.59% |

The 500 bp check also failed to show consistent gains. [All comparisons](transfer.json) include 39 random reference sign refits. This tests a different hypothesis from the rare duplication labels. Neither analysis supplies independent study replication.

## Replay locally

Use Python 3.14 with NumPy 2.5.4. From the project or unzipped folder, run the following in a virtual environment.

```sh
python -m pip install -r studies/telomere/repeat/requirements.txt
python -m unittest tests.test_telo_repeat
python -m studies.telomere.repeat.replay
```

The offline check verifies arithmetic, plan digests and the generated demo. For a full rebuild, review the public data terms and use a private directory outside this folder with at least 4 GB free. The optional download includes processed human read files. Keep these local. The code uses identifiers internally for matching and deduplication. Only aggregate results are distributed.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
python -m studies.telomere.repeat.replay ../repeat-input --download
python -m studies.telomere.repeat.replay ../repeat-input
```

The second command uses the local cache without network access. Source file digests, read-panel inventories and numerical outputs must agree. The read tables and similarity matrix come from the authors’ public data directory HPRC_R2_Telomere_Dubocanin_2026. See [sources.py](sources.py) and [pools.py](pools.py) for the full file selection. Use the same Python and NumPy versions to reproduce the seeded sample draws.
