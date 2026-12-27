# Which chromosome copy has the longer observed span?

[Offline comparison](demo.html) · [Pre-fit questions](PLAN.md) · [Primary results](results.json) · [Exploratory transfer](TRANSFER.md) · [Transfer results](transfer.json)

Across **865 paired chromosome ends in 65 human reference samples**, the two assays tended to agree on which copy showed more telomeric DNA. The simple rule agreed on direction about two thirds of the time. Its advantage over an estimate using the genome assembly remains uncertain. Extra information about interruptions in the repeat pattern failed the planned specificity test.

These are retrospective measurement tests in the TeloBench research track. They contribute no points. The work does not establish a person's true telomere lengths, their shortening rate, telomerase activity, polymerase accuracy, cancer risk or intervention safety.

## What we predicted

The [Dubocanin et al. preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174434/) and [authors' analysis repository](https://github.com/StergachisLab/HPRC-R2-Single-Molecule-Telomere-Analysis) provide mapped observations around chromosome ends. The authors already reported agreement in repeat patterns. [Chai et al.](https://doi.org/10.1038/s41467-026-77310-9) discussed length and variant abundance. Here we ask how well differences in **observed span** transfer between assays after matching both copies and controlling for sampling. The HPRC groups contain disjoint sample names from one resource. Here the 22 Fiber-seq samples use Oxford Nanopore technology as well. The two groups therefore test different sample sets and protocols on the same target platform. The two groups are not independent laboratories.

For each sample, take one autosome and one side. For each of the two assembled copies measure the 75th percentile of the observed span on the telomeric side of the boundary. Subtract log(1 + bp) for copy 2 from log(1 + bp) for copy 1. A positive difference means the first copy shows more sequence. The target assay never supplies a covariate to the estimator. It does determine eligibility. A read may stop within the telomere. Shared mapping, the assembled boundary, cell handling, fragment size and read selection can generate agreement.

* Start with 51 HiFi and nanopore sample pairs and 22 additional HiFi and Fiber-seq pairs. Use primary autosomal contigs with unique assignments. Drop repeated molecule identifiers, including potential overlap across assays within a sample. No shared identifiers were detected. A 28-byte source archive decompresses to zero records. We kept its sample in the availability count.
* Require each read to span at least 2 kb of flank and 1 kb of telomeric sequence. Require at least five distinct reads per copy per assay at an end, then at least three eligible ends per sample. This left 457 ends in 44 samples for nanopore and 408 in 21 for Fiber-seq. The higher-coverage check left 77 in 13 and 291 in 20. Public filenames, source hashes and extraction logic appear in [the manifest](sources.json) and [reader](sources.py). The two file formats have 21 or 22 fields. We check the final field against the recorded length and the two signed offsets.
* Weight samples equally and ends equally within each. Hold out one nanopore sample at a time. Transfer the final nanopore fit unchanged to Fiber-seq. Every fitted comparison gets its own penalty chosen by grouped inner folds on the relevant training data. Use an origin-constrained regression because swapping copies negates the contrast. Scale each feature by its training root mean square.
* The technical control uses differences in log read depth and log median and upper quartile of read size and flank. The assembly control adds the log difference of the assembled telomere spans. Assemblies can incorporate the same reads, so this is a strong, potentially overlapping measurement. The simple matched regression adds median and upper quartile HiFi span to the technical terms. The distribution model adds lower quartile, 90th percentile and fractions spanning six thresholds from 2 to 8 kb. The last feature measures the median fraction outside complete canonical motifs in the proximal 1 kb. It also reflects sequencing errors and motif boundaries. It is a proxy, distinct from published sequence calls.
* The one-slope model multiplies the HiFi log contrast by 0.3536 for transfer. Copying it with a multiplier of 1 increased mean squared error against equal copies by 47.7% on nanopore and 33.0% on Fiber-seq.

## Which tests passed?

The main plan required improvements over both equal copies and technical regression with positive lower bounds on both panels. The one-slope, simple matched and distribution models each missed at least one of the four comparisons. The table reports percentage reductions in mean squared error, with paired 95% intervals from 10,000 resamples of samples holding predictions fixed. Negative means worse. The last row tests whether the proximal signal adds to the refitted distribution model.

| Model and comparator | Nanopore | Fiber-seq |
|---|---:|---:|
| Simple matched vs equal | 23.5 [12.7, 32.9] | 10.4 [−6.9, 25.0] |
| Simple matched vs technical | 10.6 [3.6, 17.0] | 12.1 [6.4, 18.0] |
| Distribution vs equal | 24.1 [12.1, 34.3] | 11.6 [−1.4, 22.9] |
| Distribution vs technical | 11.4 [3.3, 18.7] | 13.2 [6.9, 19.3] |
| Distribution with assembly vs assembly | 4.0 [−1.7, 9.2] | 2.4 [−5.8, 10.0] |
| Proximal signal vs distribution | 1.2 [−1.9, 4.2] | 0.9 [−1.6, 3.4] |

At ten reads the incremental proximal gains became −0.1% and −1.0%. This stricter threshold changes sample composition. It is not a power-matched replication.

## The simplest calibration

We selected this model for extra comparisons **after** seeing the main results. The rule and the equal-copies comparison were in the original analysis. The detailed baseline contrasts and refit bootstrap are exploratory. Neither interval type adjusts for selecting models, previous studies, possible sample relatedness or common processing.

| One slope vs comparator | Nanopore, fixed fits | Fiber-seq, refitting on resampled panels |
|---|---:|---:|
| Equal copies | 20.0 [7.8, 30.1] | 18.1 [0.5, 31.2] |
| Technical | 6.6 [−4.3, 15.7] | 19.6 [9.7, 33.7] |
| Technical plus assembly | 0.1 [−9.2, 8.5] | 5.4 [−6.4, 21.6] |

The Fiber-seq column uses 2,000 draws from both panels, resampling whole samples, retuning on the resampled training panel with duplicates in the same fold, then scoring on the resampled test panel. Using assembly alone gave a gain of 3.3% [−14.1, 19.9]. The technical control by itself did slightly worse than equal copies on this panel.

* Direction agreement excluding ties was 68.4% [62.2, 74.3] on nanopore (456 non-ties) and 67.2% [60.7, 74.2] on Fiber-seq (408). Randomly exchanging source copies with probability one half increases expected mean squared error. The square root of expected error rises from 0.296 to 0.364 and from 0.262 to 0.312, respectively.
* Dropping each chromosome from scoring in turn left gains against equal copies of 18.6–23.2% and 16.2–21.6%. At ten reads the recalibrated gain against equal copies was 35.6% and 30.2%.
* Counting canonical bases on the whole read in both assays gave gains against equal copies of 10.4% [0.3, 18.8] and 12.5% [4.4, 20.2]. This avoids using the boundary for counting but still uses it for eligibility. Counting only beyond 1.5 kb in the target assay while retaining source span gave 18.3% and 17.9%. Neither check establishes full length.

## Where transfer failed

We applied the same slope to older HiFi data on HG002. We had studied other assays of [this reference line](../matched/README.md) before. At least five reads per copy across all three reports left 11 ends on ten chromosomes. Against [Schmidt et al. Figure 3](https://doi.org/10.1038/s41467-024-48917-7), eight directions agreed. Against [Sanchez et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11189511/), nine agreed. Transferred root mean squared errors were 0.174 and 0.195. Using the raw difference gave 0.163 and 0.175. A slope trained on the other chromosomes also did better at 0.171 and 0.189. At three reads, 19 ends remained and both losses persisted. The studies measure one reference line, with shared mapping and potential overlap in preparation. They provide no independent population estimate.

## Replay

Python 3.14 with NumPy 2.5.4 and openpyxl 3.1.5 was used for this calculation. From the repository root run

```sh
python -m unittest tests.test_telo_boundary
python -m studies.telomere.boundary.replay ~/.cache/telobench-boundary --download
```

Budget 3 GB for the source cache. The [public study directory](https://s3.kopah.uw.edu/dubocd/index.html) hosts processed genomic data. Follow the source terms and keep the cache private. No sequences or per-sample predictions are distributed with this replay. Run without the download flag to verify offline. Both plans capture local analysis order without an independent timestamp. Nothing here changes the competition or claims a clinical outcome.
