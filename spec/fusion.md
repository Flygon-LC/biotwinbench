# Optional synthetic sensor fusion challenge

Can a forecaster transfer between devices when the readings disagree? This diagnostic runs separately from the frozen panels and the discovery composite. All records, indices and instruments are fictional. They contain no patients, human measurements, gene targets or treatment recommendations.

## Protocol

Each draw contains 192 training records, 64 calibration records and 96 queries. Sites A and B supply labeled training and calibration records. Site C and its instrument appear only in the withheld evaluation. Each record has visits at times 0, 1, 3 and 4. Forecast a continuous synthetic index at time 6 as a Gaussian mean and standard deviation.

Three evolving hidden quantities generate seven imperfect views.

* Microscopy, section and scan proxies are 8-by-8 grayscale rasters with bright spots, bands and smooth regions respectively. One decimal digit encodes one pixel.
* Expression, protein and chemistry proxies provide four correlated readings per channel. A wearable proxy provides twelve ticks per visit.
* Visit notes record the device offset and known instrument failures. A null channel indicates a missing measurement.

At site C, a change in the initial latent distribution coincides with a new calibration offset. The probability of a missing channel rises from 8% to 18%. Of available readings, 9.5% receive an inverted signal and an additive disturbance. The instrument log flags three quarters of these events in expectation. The generator also adds observation noise and independent outcome noise. The shift combines several changes, so differences between sites cannot isolate any single cause.

## Running the challenge

Generate a new local challenge in an unused folder. Share only `packet.json` and retain `private.json` in the evaluator's workspace.

```sh
python3 -m biotwinbench.discovery.fusion new exports/fusion-round
python3 -m biotwinbench.discovery.fusion grade exports/fusion-round submission.json
```

Use the exact public packet ID. Submit each query ID once. The example shows the shape of a single entry. A complete result has all 96 entries.

```json
{
  "packet_id": "REPLACE_WITH_PACKET_ID",
  "forecasts": {"case000": {"mean": 0.2, "sd": 1.1}}
}
```

The primary score is mean Gaussian negative log likelihood, with lower values better. The evaluator also reports root mean squared error (RMSE), empirical coverage and average width of central 90% intervals, and the Brier loss of the predicted probability that the index exceeds zero. An overly wide interval may cover more observations at the cost of worse likelihood. Missing forecasts, extra queries, nonfinite values, means outside ±1,000,000 and standard deviations outside [0.000001, 1,000,000] are invalid.

## Matched public-data comparison

Run `python3 -m biotwinbench.discovery.fusion check` to regenerate the [practice results](../evals/discovery_v1/fusion.json). Each method receives only the public data. The temporal model fits ridge regression on each channel's observed average, time slope and fraction of usable visits. The calibration split supplies residual bias and a common standard deviation. Single-channel fits retain device and exclusion notes. The latest-reading comparison uses one value per channel from its most recent usable visit.

The following entries average the per-seed scores equally over three draws with 288 held-out queries per method.

| Public-data model | RMSE | Gaussian loss | 90% coverage | Mean width |
|---|---:|---:|---:|---:|
| All seven channels with temporal features | 1.233 | 1.656 | 87.5% | 3.51 |
| All channels, ignoring notes | 1.607 | 1.936 | 87.5% | 4.84 |
| All channels, latest available readings | 1.126 | 1.543 | 89.6% | 3.45 |
| Best single channel by RMSE, chemistry | 1.863 | 2.047 | 90.6% | 6.38 |

Combining sensors improved RMSE relative to the strongest single sensor. The simpler latest-reading model outperformed the temporal model on both RMSE and Gaussian loss. Its intervals also came closer to the target coverage. These measurements describe the simulated generator and the supplied baselines. No frontier-model or real imaging result is implied.

Run `python3 -m unittest discover -s tests -p test_fusion.py -v` to check device separation, public packet integrity, note handling, missingness, malformed forecasts and analytic scoring examples.
