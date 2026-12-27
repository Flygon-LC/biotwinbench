# Does the time a chromosome end copies predict how much it will lose?

[Interactive results](demo.html) · [Forecast model](../../../biotwinbench/simulators/telomere_attrition.py) · [Original test](results.json) · [Timing plan](PLAN.md)

**Neither replication timing map reliably improved the forecast.** A separate finding is useful for designing a tougher test. In one optical study, a fitted rule cut squared error by 55% compared with predicting the same loss for every end. A rule that simply pulled each end halfway toward the average beat the fitted model. The ordering reversed in sequencing.

These are retrospective comparisons of published measurements. The studies sampled populations of cells at each stage. They did not follow individual molecules. Both series share an IMR90 background. Assay, cell history, stage and preparation differ. This comparison cannot isolate an assay effect, establish human aging rates or identify a mechanism. No telomerase intervention, polymerase fidelity or cancer outcome was tested. The results carry no leaderboard points.

## The forecast we tested first

* We used both ends of chromosomes 1–12 and 16–20. The older maps group several other arms. The two predictors of copying order were the average ranks transcribed from [Arnoult et al., Figs. 1E and 4B](https://doi.org/10.1371/journal.pgen.1000920) and the separate control TP map from [Piqueret-Stephan et al., Fig. S1](https://doi.org/10.1038/srep32510). The replay checks the source files, uses the stored transcription for the first two and reads the TP colors from the third. The external length control uses pooled child medians from [Zhou et al., Supplementary Fig. 1hij](https://doi.org/10.1038/s41467-026-78944-5). These are arm summaries across studies.
* In [Schmidt et al., supplementary workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC11189484.1/41467_2024_48917_MOESM5_ESM.xlsx) we fit one loss rate per end from the first four stages of the [IMR90 E6E7 series](https://doi.org/10.1038/s41467-024-48917-7) at 66.2, 68.7, 71.4 and 85 population doublings. Hide both ends of each target chromosome from rate calibration and model selection. Predict the change from stage 85 to 96 and 106.1 in one shot. Fit ridge penalties on training chromosomes by internal chromosome holdout.
* In [McCaffrey et al., optical IMR90 study](https://doi.org/10.1101/gr.222422.117), pool the mean lengths in [Table S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC5668947.1/supp_gr.222422.117_Supplemental_Table_S1.docx) by molecule count across reported haplotypes. Use the same sequencing fits and forecast from 17 to 45 and 61, then separately from 45 to 61. Score 21 complete ends of 15 chromosomes. Missing ends have no score. The later analyses below use the 45 to 61 interval.
* Score mean squared error (MSE), weighting each eligible end and horizon equally. Gains are 100 times one minus the model MSE divided by the comparison MSE. Positive means improvement. Paired 95% ranges use 10,000 resamples of chromosomes, keeping both ends, all horizons and predictions together. These conditional ranges exclude refitting uncertainty, assay-wide shifts and multiplicity across exploratory checks. Do not read them as uncertainty across donors.

On 34 sequencing ends, adding the older maps to a regression with external length, current length, log read count, initial length, standard deviation and first quartile gave **−0.67% [−3.21, +1.82]**. The TP map gave **−0.15% [−1.40, +1.35]**. Adding a timing by length interaction did not rescue the result. On optical data from 45 to 61, adding TP to external and current length and log count gave **+0.12% [−0.04, +0.52]**. Neither map passed the planned checks. The archive includes exchanged end labels, median sensitivity and centered optical errors. Centering uses outcomes for diagnosis only.

In a separate cell background we approximated the heights of the bars in [Zou et al., Fig. 1B](https://pmc.ncbi.nlm.nih.gov/articles/PMC491830/#fig1) with three image thresholds. Later TP timing agreed with a higher signal-free rate in 5 of 12 untied chromosome pairs at the central threshold. Shorter final sequencing length agreed in 12 of 17. Removing the two highest eligible peaks left 10 of 15 for length. This one-time BJ observation measures a missing signal. It cannot establish loss of a telomere or serve as longitudinal validation.

## Why the comparison matters

We had previously inspected the source series and tested a local length rule on a different arm set. The timing plan preceded this timing join. Each subsequent check below followed inspection of the previous results. The files contain local plan digests, without independent registration. None of these analyses supplies an untouched confirmation.

1. [Starting point](ANCHOR.md) · [Results](anchor.json). Estimating the starting point by averaging earlier measurements after adjusting for shared loss made sequencing forecasts worse. Adjusting for nominal read noise also failed. Directly scaling the common loss by current length looked stronger. Without ridge shrinkage, neither timing slope gave a consistent gain.
2. [Separate the predictor and outcome](SEPARATION.md) · [Results](separation.json). For proportional loss the optical gain was **19.9% [13.2, 24.3]** using the same reading that starts the change. With stage 17 as the predictor for change from 45 to 61 it was **2.5% [−3.3, 7.0]**. With the first sequencing reading it was **−7.0% [−23.9, 2.8]**. In the proportional rule the denominator averages other measured ends at the predictor stage, without filtering for future coverage. A calculation using published standard deviations and counts attributes about 0.102 of the observed 0.349 square kilobases of gain to shared measurement noise under its assumptions. This is an illustration. Timing, measurement error and genuine changes in the population could all matter. In sequencing the local gain of 11.3% included zero and the first horizon got worse.
3. [Equal information](REFIT.md) · [Results](refit.json). Estimate the average loss rate from the sequencing histories of other chromosomes. Estimate a slope from the change per doubling versus first length on other chromosomes of the target study, using only available history. For a horizon of h doublings, forecast the current length minus h times the shared rate, then subtract h times the slope times the end’s deviation from the current mean of the training chromosomes. The last term moves an unusually long or short end toward the center when the slope is positive. This is the fitted rule in the demo.
4. [Simple alternatives](SHRINKAGE.md) · [Results](shrinkage.json). Replace the fitted response with preset amounts of movement toward the average, keeping the same shared loss. The table compares the same fitted rule with each alternative. The separate hindsight fraction minimizes test error among fractions fixed across chromosomes for each horizon. It is only a diagnostic. A varying fitted fraction may do better.

| Comparison | Sequencing gain, % | Optical gain, % |
|---|---:|---:|
| Shared loss only | +8.8 [1.1, 17.4] | +54.8 [35.6, 66.6] |
| Regression with its own intercept | +10.1 [5.3, 15.1] | +1.5 [−6.4, 9.5] |
| Move 25% toward the average | +2.4 [−9.1, 13.8] | +24.0 [11.9, 34.5] |
| Move 50% toward the average | +27.1 [2.3, 49.8] | −18.3 [−36.0, −2.7] |
| Move all the way to the average | +69.9 [47.5, 84.1] | +15.2 [−42.5, 49.8] |

The fitted forecast had root mean squared errors of 0.746 and 0.891 kilobases. Comparison with a separate regression and a fixed rule changes how useful it looks. The simple halfway rule was examined after scoring. Treat it as a control for the next study. A convincing test would use independent cell backgrounds, repeated assays of the starting samples and a comparison chosen before inspecting any later observations.

## Replay

Open the demo offline. From the project root in a separate Python 3.13 environment run

```sh
python -m pip install numpy==2.5.5 openpyxl==3.1.5 pymupdf==2.3 pillow==13.0.0
python -m unittest tests.test_telo_attrition
python -m studies.telomere.attrition.replay ~/.cache/telobench-attrition --download
```

Use a new private folder outside the checkout. The first run downloads about 20 MB of published source files and verifies six SHA-256 digests. Omit the download flag to repeat offline. [Input code and links](sources.py) · [Scoring](evaluate.py) · [Standalone packager](package.py)
