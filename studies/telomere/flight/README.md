# Did pre-flight telomerase activity improve a later telomere forecast?

[Open the offline demo](demo.html) · [Primary plan](PLAN.md) · [Primary results](results.json) · [Anchored offset and hindsight bounds](offset.json)

We tested whether two pre-flight measurements of blood telomerase enzyme activity help forecast post-flight telomere fluorescence (Telo-FISH) at R+180 on held-out participants. **The activity signal did not improve the forecast.** Adding pre-flight mean log telomerase activity to pre-flight length history raised held-out log mean squared error by **3.91%**, and every fitted regression lost to simply repeating each participant’s two-visit pre-flight average.

These retrospective checks examine 11 astronaut histories from a public analysis notebook and six diagnosis-to-follow-up lymphoma cases from an earlier publication. No individual measurements, participant identifiers or row-level predictions are distributed. The study makes no clinical, cancer-risk, spaceflight-safety or telomerase-intervention claim. Official BioTwinBench rankings stay unchanged.

## The primary test

Each fit leaves out one person, standardizes inputs using training means and population standard deviations, and predicts log Telo-FISH at R+180 from L−180 and L−60 readings with ridge penalty 0.25. Positive gains denote percentage reductions in pooled squared error.

| Forecast at R+180 (n = 11) | Log MSE | Log RMSE | Log MAE |
|---|---:|---:|---:|
| **Repeat pre-flight average** | **0.01344** | **0.11594** | **0.09956** |
| Repeat last pre-flight reading (L−60) | 0.02068 | 0.14380 | 0.11233 |
| Ridge on pre-flight mean length | 0.02253 | 0.15011 | 0.12144 |
| Linear fit on pre-flight mean length | 0.02305 | 0.15181 | 0.12830 |
| Pre-flight length mean and change (`history`) | 0.02455 | 0.15670 | 0.13151 |
| **Add pre-flight mean telomerase (`linked`)** | **0.02551** | **0.15973** | **0.13678** |
| Linear fit on separate early lengths | 0.02590 | 0.16094 | 0.13996 |
| Add telomerase mean and change | 0.02836 | 0.16839 | 0.14523 |
| Other participants' R+180 mean | 0.03185 | 0.17847 | 0.12297 |

* **Uncertainty and omissions.** Against `history`, the linked model’s gain was **−3.91%** with a paired 95% bootstrap interval of **−137.7% to +28.8%** across 5,000 person-level resamples (all 5,000 draws contained at least four distinct participants). Only 3 of 11 single-person omissions were positive (−14.75% to +2.27%), and 10 of 55 double omissions were positive (−49.26% to +12.59%). Shuffling both activity readings together across participants beat or tied the observed gain in 675 of 2,000 runs (plus-one tail fraction **0.3375**).
* **Numbering discrepancy.** One helper in the authors’ repository maps the last two participant codes differently from the first nine. Swapping the final two activity histories gave a gain of **−4.43%**; omitting both and refitting on the nine agreed records gave **−3.11%**.
* **Penalties and other visits.** Across the fixed penalty grid (0.01, 0.1, 0.25, 1 and 4), gains against `history` stayed negative (−7.79% to −0.83%). Complete-case diagnostics at incomplete recovery visits gave +7.40% at R+7 (n = 9; linked MSE 0.02985 still exceeded repeating the pre-flight average at 0.01806), −11.81% at R+60 (n = 10), and −5.07% at R+270 (n = 10).
* **Cross-study rank transfer.** Standardizing baseline length and activity midranks without destination outcomes failed in both directions. Training in flight and predicting the six lymphoma follow-ups gave **−2.53%** against length rank alone (0 of 11 source omissions positive) and **−15.41%** against repeating baseline length. Training in lymphoma and predicting flight gave +0.19% against length rank (2 of 6 source omissions positive) and **−166.67%** against repeating the geometric-mean baseline (MSE 0.03101 versus 0.01163).

## Why fitted models lost — and the exact hindsight ceiling

At n = 11, fitting an intercept and penalized slope on baseline telomere length shrinks every person’s forecast toward the ten-person training mean (MSE 0.03185). In [the post-scoring offset check](OFFSET.md), we eliminated baseline shrinkage by fixing unit weight on each astronaut’s pre-flight average and predicting only the post-flight log offset `d = y − repeat_average`:

1. **Anchored leave-one-out forecasts still lost.** At R+180, ridge on pre-flight mean telomerase activity had 5.35% larger error than a held-out constant shift and **26.23% larger error** than zero offset (`repeat_average`), losing under all 11 single omissions (−38.23% to −15.08%). Adding activity to pre-flight length change raised error by 6.67% (95% bootstrap −152.1% to +22.1%). Activity offsets also lost to zero offset at R+7 (−63.45%), R+60 (−13.33%) and R+270 (−12.17%).
2. **Exact algebraic hindsight bound.** Across the 11 complete R+180 records, standardized pre-flight mean log telomerase activity correlated slightly *negatively* with the post-flight telomere offset (`r = −0.175`, or `−0.163` swapped and `−0.192` on nine records). Solving the exact quadratic in a fixed weight `β` added to `repeat_average` shows that even an oracle seeing all 11 answers could cut MSE by at most **3.02%** (`β* = −0.0201`, break-even interval `[−0.0403, 0.0]`), or **3.05%** beyond an oracle constant shift. Any positive weight on pre-flight telomerase activity increases squared error.

## Reproduce

Open [demo.html](demo.html) directly in a browser without network access. From the repository or extracted kit root with Python 3.14 on Linux, run the commands below. The first check verifies plan digests, archived aggregates, hindsight roots and the rendered demo offline. The final command downloads the two pinned public sources into a private directory outside the checkout, recomputes both archives and runs 102 independent augmented least-squares checks.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/flight/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_flight
python -m studies.telomere.flight.replay
python -m studies.telomere.flight.replay "$HOME/.cache/telobench-flight" --download
```

## Attribution

- Pre-flight and post-flight cohort tables come from static displayed outputs in [Jared Luxton's public analysis notebook](https://github.com/Jared-Luxton/NASA-astronauts-telomeres-chromosomes/blob/00c16028aad856f3f6942f53d564a04e487082ba/NASA_telomeres/03a%20NASA%20Astros%20Telo%20Data%20Visualization%20and%20Stats.ipynb) accompanying [Luxton et al., *Cell Reports* 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7757734/). No downloaded notebook code is executed.
- Diagnosis-to-follow-up lymphoma enzyme activity and TRF measurements come from Table 2 of [Remes et al., *British Journal of Cancer* 1999](https://pmc.ncbi.nlm.nih.gov/articles/PMC2363336/). Source terms apply separately from the repository code license.
