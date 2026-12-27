# Can TeloBench tell which cell lines change faster?

The best telomere forecast in the [fibroblast study](aging_passages.md) beat the original baseline. Replacing its six predicted changes with one shared curve **slightly improved** the result. This small retrospective check gives us a useful comparison for the next TeloBench study. It carries no leaderboard points.

## What we compared

[Sturm et al.](https://doi.org/10.1038/s41597-022-01852-y) followed human fibroblasts in culture. A passage is a step in growing and transferring the cells. The [archived data](../evals/aging_passages/) include three early relative telomere measurements per line from passages 14–22. The assay reports telomere signal relative to a single-copy gene (T/S). The six lines contribute 13 later windows in total, with only three lines represented in the last window.

We replayed all seven frozen programs and selected Grok 4.7 because it had the best published **telomere** result. For each later passage, we subtracted each line's early mean from its predicted value, averaged the six changes, then added the same average change to each line's own early mean. The other-five check omits the target line from that average. Both checks reuse the model's predictions. Neither uses later observations to build a curve.

We kept Grok's interval half-width of 0.20 T/S for every new comparison. The published persistence control uses the same early mean as the flat comparison, with its original half-width of about 0.184. We used the [original scoring rule](../biotwinbench/challenge/passage_score.py) and observation windows. We average windows within each line, then give all six lines equal weight. Lower is better on both measures.

| Forecast | Mean absolute error (T/S) | Weighted interval score |
|---|---:|---:|
| Published early mean | 0.1017 | 0.3406 |
| Early mean with matched width | 0.1017 | 0.3470 |
| Last measured value with matched width | 0.0989 | 0.3359 |
| Grok 4.7 as submitted | 0.0880 | 0.3123 |
| Shared change across all six | 0.0848 | 0.3031 |
| Average change from the other five | 0.0842 | 0.3012 |

The shared curve improved the interval score on four of six lines. Its average stayed ahead when we omitted any one line **from scoring** while holding the curves fixed. The advantage shrank to 0.0019 points when line E was omitted. These are overlapping checks on the same six lines.

## What to test next

We chose the model and comparisons after seeing results. A shared curve still uses simulated changes. This cannot establish whether the simulation itself is needed. Starting levels also reflect sparse assays at different passages. The results concern cultured cells and say little about telomere change in an individual person.

For the next study, lock a shared change curve using development donors only. Hold out entire donors, give every method the same early measurements and dates, and forecast repeated later measurements. Compare against the last assay, early mean, shared change and a simple fitted trend. Report change errors per donor, alongside prediction intervals and sensitivity to assay variability. Require an improvement over the shared curve on a second independent study before claiming a benefit from line-specific dynamics.

## Reproduce locally

Run `python3 -m scripts.telo_forecast` from the repository root to see all predictions summarized by method, including the six score omissions. The [script](../scripts/telo_forecast.py) reads the existing archive offline. Run `python3 -m unittest discover -s tests -p test_telo_forecast.py` to check the calculation.
