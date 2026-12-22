# Predicting responses to pulse timing

The `pulses` selector measures prediction from examples. Each task supplies 196 synthetic calibration histories and eight new queries. All eight have the same histogram in each input channel. Reordering the eleven ticks can change the response substantially. Each answer must predict all eight signed responses to within 0.01 on a scale from −1 to 1. This tolerance is one half of one percent of the full response range.

```sh
biotwinbench export-blind --seed demo --suites pulses -o exports/pulses
biotwinbench grade-challenge answer.json --seed demo --suites pulses
```

| Case | Synthetic setting | Collection window |
|---|---|---|
| `pol_p1` | Replication and error correction | Whole period |
| `telo_p1` | Telomere loss and extension | Alternate ticks |
| `ont_p1` | Developmental signals | One central peak |
| `link_p1` | Coupled stress and repair | Two peaks |

The four settings share a statistical model class. They have independently generated mechanisms, channel meanings and windows. These are mathematical challenges with no measurement noise except rounding. The outcomes have no clinical interpretation. The data provide no evidence about biological effects in a real system.

## Evaluator notes

Contestants receive the packet alone. It describes sparse interactions over at most three consecutive ticks and a saturating detector. Many functions can interpolate a finite calibration set. We score the predictions at held-out inputs and make no claim that a contestant must identify the underlying mechanism uniquely.

The [generator](../biotwinbench/challenge/pulses.py) draws four three-channel interactions per case. It centers each random response table along all three axes to eliminate lower-order effects, then scales it to unit Euclidean norm. Each interaction uses channel delays of zero, one or two ticks, with at least one channel current. The clock wraps. The detector acts on half the sum of the window-weighted contributions. Its possible forms are hyperbolic tangent, algebraic saturation, softsign and scaled arctangent.

The reference estimator has a **model-class advantage**. It knows the four possible detector families and the structure of the lagged interactions. It receives only the public examples and inputs at inference time. It tries each inverse detector, represents local effects using two orthogonal contrasts per channel, and adds blocks by their correlation with unexplained variation. It jointly refits all active coefficients after each addition. It can select up to seven blocks. It uses the first 176 rows for fitting and the last 20 to check predictions before applying the fitted model to the queries. The generator and estimator use different representations of the local effects.

The eight regression controls see only the signed and absolute channel totals. Those summaries are identical across the queries, so each control necessarily produces a constant prediction within a task. The structural control gets every even-indexed answer and copies it to the subsequent clustered history. These controls demonstrate why timing matters. They do not measure performance of a strong time-series learner. The blind pilot is the model-difficulty check. The [tests](../tests/test_pulses.py) include a separate three-interaction law, a rotated clock and window, a corrupted validation value and a check that calibration and query histories are disjoint.
