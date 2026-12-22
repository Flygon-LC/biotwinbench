# Forecasting human fibroblast aging from early passages

[Interactive results](https://labs.flygonlc.com/aging/bench#passages) · [Leaderboard](../evals/aging_passages/LEADERBOARD.md) · [Equations](../evals/aging_passages/submissions) · [Protocol](aging_passages_plan.md)

## Findings

**GPT-6.3 Astra scored 0.4836 overall, against 0.5681 for persistence. Lower is better.** Claude Fable 5.2 led on the newly measured images. Claude Opus 5.6 led on the complementary tiles from those same images. Only Grok 4.7 beat persistence on relative telomere length. A linear trend beat every model on cell diameter. These results test prediction in culture and cannot establish that a model reproduces the underlying mechanisms of aging.

- Six of seven entries beat persistence overall. Astra's score was 14.9% lower. Fable and Neon followed at 0.4928 and 0.4950. The ordering of the seven overall scores stayed the same when we scored the complementary image tiles. Astra beat Fable on three of six lines. Dropping line E put Fable first (0.4858), Neon second (0.4875) and Astra third (0.4884). Dropping any other line kept Astra first.
- On images alone, Fable scored 0.4983 to Opus's 0.4995. On the other tiles Opus scored 0.4950 to Fable's 0.4983. These small differences show that the imaging lead depends on which regions are measured. The spatial repeat is not an independent experiment.
- Opus had the best interval score for growth. Grok had the smallest absolute errors for both growth and relative telomere length, averaging 0.0366 doublings per day and 0.0880 T/S units. The linear trend control missed diameter by 1.52 µm on average, compared with 1.98 µm for the closest model on absolute error, Fable.
- The intervals were too narrow for many outcomes. Among 103 window comparisons the seven programs covered 59 to 68 each with nominal 80% intervals. These descriptive counts weight windows equally. The ranked score balances lines and features instead.
- Freezing cell fractions worsened the overall score for six models. Abliterated improved from 0.7322 to 0.5987 when frozen. Fable reported increasing its image dependence to meet the numerical gate after early checks indicated little benefit for two image features. The result cannot distinguish a correct model of arrest from a useful statistical association.

## What was unknown at submission

We used the longitudinal human fibroblast experiment described by [Sturm et al., Scientific Data (2022)](https://doi.org/10.1038/s41597-022-01852-y). Gabriel Sturm and Martin Picard published the [brightfield images, version 1](https://doi.org/10.6084/m9.figshare.18444731.v1) and the [study table, version 2](https://doi.org/10.6084/m9.figshare.18441998.v2) on Figshare under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected a subset of passages and columns, assigned shorter line labels and computed new image summaries. The archive includes those derivatives. The raw images remain at Figshare.

- **Images.** The [protocol commit](https://github.com/Flygon-LC/biotwinbench/commit/861d4fb) fixed the eligible fields, feature definitions, public packet, controls and scoring rule before the models started. The [submission commit](https://github.com/Flygon-LC/biotwinbench/commit/c7cd3130603edc2ee4ad0698b4e7ade45b98fbce) froze the equations. The first scheduled default-network drand round at least 120 seconds after its committer timestamp was [6751440](https://api.drand.sh/public/6751440). We used that public value to select and measure previously unscored regions after submission. We first fetched the late images after the draw. We knew the source directory and coverage in advance.
- **Assays.** The later observations existed in the public CSV before collection. The administrator downloaded the table and checked coverage before submission. Entrants received only the early observations. The public assay measurements and raw photographs could have been present in training. The draw makes the exact spatial targets new, while the underlying biological experiment dates to 2018–2019.
- **Access.** Each contestant received its own folder with the [packet](../evals/aging_passages/packet.json), [forward driver](../biotwinbench/challenge/passage_program.py) and [arithmetic interpreter](../biotwinbench/challenge/aging_math.py). The shared host relied on instructions for isolation. Opus reported automatically supplied project context and potential familiarity with the study. Fable also recognized the design. Both reported using no recalled measurements. The administrator and one entrant used Astra in separate contexts. Five minutes was a soft goal. Providers differed in runtime and compute. The [manifest](../evals/aging_passages/manifest.json) records submissions and provider metadata where available.

## What the score measures

One equation set per contestant runs on all six lines. There is no line ID in the arithmetic language. At the end of passage 22 each program initializes cycling, stressed and arrested fractions, telomere reserve, cumulative damage and one auxiliary state. The shared driver accounts for site transfers, telomere loss and extension, and copying errors remaining after proofreading and repair. Each program sets these rates, updates its auxiliary state and maps state to six predictions with uncertainty through passage 32.

The [input series](../evals/aging_passages/packet.json) cover passages 14–22. A–C correspond to hFB6–8 from people with a mitochondrial disease background and D–F to reference lines hFB12–14. We use phase II controls in both groups. The line-level measurements in this analysis cover only one control series per line. Passage indexes a transfer, with varying time and numbers of cell divisions in between. Except where absent, the selected image dates and table dates match by line and passage.

| Measurement | Units or definition | Scored windows across all lines |
|---|---|---:|
| Contrast | Grayscale population standard deviation divided by mean | 18 |
| Texture scale | Mean absolute pixel difference at distance 16 divided by that at distance 2 | 18 |
| Alignment | Local gradient tensor eigenvalue gap divided by trace | 18 |
| Growth | Population doublings per day, `Doubling_Rate_DI` | 18 |
| Diameter | Micrometers, `Cell_Size` | 18 |
| Relative telomere length | Telomere to single-copy gene ratio, `Telomere_Length` | 13 |

**Imaging.** The [extractor](../scripts/measure_passages.py) takes one 10× brightfield field per available line and passage, using the earliest date then filename. It excludes one hFB12 image labeled P24 dated between P19 and P21. The December P24 file fits the sequence. The early series has 53 images and the later series 58. On the largest centered 6 × 4 grid inside the inner 80% of each image, we average 12 tiles per field. The scale statistic uses horizontal and vertical pairs. Alignment averages coherence over 32 × 32 pixel patches. The other 12 tiles form a paired repeat. Both halves share the same source fields and assays. Cell density, focus and illumination can affect these measurements independently of arrest.

**Weights.** The [scorer](../biotwinbench/challenge/passage_score.py) averages observations, predicted medians and 80% interval half-widths separately over the measured passages within each window. We score those window forecasts at P23–25, P26–28 and P29–32. Write e for the absolute error, r for the half-width and s for the population standard deviation of that measurement pooled over early observations. The normalized weighted interval score is `(0.5 e + 0.1 (2 r + 10 max(0, e − r))) / (1.5 s)`. Lower scores reward more accurate medians and narrower intervals that still cover the outcome. We equally weight available windows within each line and measurement, then lines and measurements. The 103 comparisons come from six related time series. The effective sample size is small, with just one to three later telomere readings per line. Loss of measurements may be related to cell state.

**Controls.** Persistence predicts the mean of the last three available early observations. Trend extrapolates an ordinary least squares fit with an intercept to all the available early values of each line and measurement, flooring negative forecasts at zero. Each control uses a half-width of one early standard deviation. Freezing cycling, stress and arrest at their initial fractions keeps all other updates and readouts active. The complementary tiles and frozen runs were specified in advance. We also report descriptive checks of scaled absolute error without interval terms, separate group scores and scores omitting each line. None of these checks affects rank.

**Can this identify enzyme activity?** Even perfect scores would leave distinct mechanisms indistinguishable. In the driver, adding the same amount to telomere extension and loss leaves the net change fixed. Likewise, doubling the number of modeled copying errors and halving the fraction escaping proofreading leaves the burden increase fixed at the same repair rate. Other equations see only the updated state. Separate experimental observations of those processes would be needed to distinguish them.

**Limits.** The sensitivity gates require measurable output changes under three synthetic perturbations, described in the packet. A small dependence can clear them. A latent state can count elapsed steps, and early summaries can distinguish lines. The three early telomere readings per line are noisy and refer to different starting passages. The driver checks initial cycling against 0.1 with a tolerance, but roundoff at exactly 0.1 can produce a tiny negative rate after the pulse. Astra used a 0.104 floor. We retained the driver as issued. These data cannot establish telomerase or polymerase kinetics, count senescent cells directly or validate a whole-body aging model.

## Reproduction

With Python 3.11 or later, replay is offline and uses the standard library. From the repository root run

```sh
python3 -m biotwinbench.cli aging-passages --check
python3 -m biotwinbench.cli aging-passages --trajectory evals/aging_passages/submissions/opus.json
python3 -m biotwinbench.cli aging-passages --submission evals/aging_passages/submissions/opus.json
```

To reproduce the measurements separately, use NumPy 2.4.6 and Pillow 13.0.0 on Python 3.11 as in the original extraction. Obtain the published CSV and use the pinned Figshare ZIP directory and range downloads, or pass `--archive` with the original 2.97 GB ZIP instead of `--cache`. A fresh directory keeps downloaded data outside the repository.

```sh
d=$(mktemp -d)
a=evals/aging_passages
curl -fsSL https://ndownloader.figshare.com/files/33207965 -o "$d/data.csv"
seed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["randomness"])' "$a/draw.json")
python3 scripts/measure_passages.py early --cache "$d/zip" --output "$d/early.json"
python3 scripts/measure_passages.py late --late-seed "$seed" --cache "$d/zip" --output "$d/late.json"
python3 scripts/build_passages.py early "$d/data.csv" "$d/early.json" "$d/packet.json"
python3 scripts/build_passages.py late "$d/data.csv" "$d/late.json" "$d/observations.json"
cmp "$a/early_images.json" "$d/early.json"
cmp "$a/late_images.json" "$d/late.json"
cmp "$a/packet.json" "$d/packet.json"
cmp "$a/observations.json" "$d/observations.json"
```

The offline check verifies pinned fingerprints and replay against the archived values. To check draw provenance, compare [draw.json](../evals/aging_passages/draw.json) with the public beacon response and the submission commit timestamp. The offline check does not authenticate the beacon signature or inspect the network.
