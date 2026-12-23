# BioTwinBench pre-release · Next visit

Use the supplied development summaries to decide which forecasts to trust for grip strength, subtotal lean mass and subtotal fat mass, all in kg. Predict a third assessment using the first two. Write one JSON file named `answer.json`. The goal is to minimize error for different people, including those who might miss a later visit.

## Setting

A California study followed older adults over four clinic waves, nominally four years apart. The actual intervals varied. The development group has 160 people with all four waves. Five folds of 32 people give validation errors for the third visit. No person contributes to training the fit used for their own error. Fits across folds overlap. For testing we refit the component models on all 160.

The test includes 224 other people with three consecutive complete visits. Most lack complete fourth-wave data. Their outcomes and all scores are withheld from this exercise. The source is public and some grip measurements appeared in previous studies. Work only from the supplied summaries. Do not look up the source or encode remembered results.

## Forecasts in packet order

- reference repeats the last measurement.
- original scales a simulated age curve using the two observed levels. It treats a visceral fat proxy as proportional to subtotal fat.
- combined adds immune and replication feedback to that curve.
- level predicts change by ridge regression on the latest value of that outcome.
- local fits change using age, recorded sex, own latest value and own previous change.
- ridge uses age, sex and all three levels and changes. The three regressions use a penalty of 0.1 per standardized predictor.
- calibrated evolves log strength per kg lean, log lean and log fat. The combined simulator supplies age-related drift for the first two states. A ridge fit corrects each drift using age, sex, state levels and previous deviations from expected change. Own state terms have penalty 0.1, cross-state terms 1 and demographics 0.15. Grip equals lean mass times strength per kg lean. No visceral fat conversion.
- neutral refits that same transition with all simulated drifts zero. It retains age, sex and the same penalty structure.

For each channel, mean is the vector of average signed errors (prediction minus observation). Second is the raw matrix E[error × error transpose], keyed as `second`. The development block pools all 160 predictions. The folds array gives the same summaries separately for each validation fold.

## Submission and scoring

Start by copying starter.json to answer.json. Keep packet_id and the exact schema. For each outcome supply eight numeric weights in the packet's methods order. Each weight must lie in [0,1] and the sum must be within 1e-9 of one. Your blend is fixed across people. Explain your reasoning, uncertainty, and any remembered results in hypothesis (1–1500 characters). UTF-8, no duplicate keys, at most 8192 bytes.

For each outcome, combine 75% of points for error variance with 25% for raw mean square error. For either loss, points are 100 × reference loss / (reference loss + model loss). Higher is better. The test averages all three outcomes equally. Run `python3 -B visit_engine.py` for a development check. These scores use the same summaries you can optimize on. No test feedback is available.

Use offline standard-library Python only, one process at a time, in this directory. Read only these instructions, packet.json, starter.json, visit_engine.py and your own files. No network, installs, git or delegation. Aim for about five minutes. Report when the answer is final, judge whether this is a useful test of the simulator, and disclose limitations, recognition or protocol issues.
