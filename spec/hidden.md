# Hidden system identification experiment

This standalone experiment asks for a predictor of a fictional scalar response. The public packet supplies 196 noisy observations, 28 noisy probes drawn across a wider range, the submission grammar and the evaluation objective. The mechanism, parameters, future inputs and target values remain with the evaluator. The experiment has its own score outside the 300 discovery slots.

## Practice

Run the following from the BioTwinBench checkout, using a fresh directory and output filename.

```sh
python3 -m biotwinbench.discovery.hidden new trial --practice-seed 2
python3 -m biotwinbench.discovery.hidden control trial/public.json candidate.json
python3 -m biotwinbench.discovery.hidden grade trial candidate.json
python3 -m biotwinbench.discovery.hidden check --draws 12 > hidden-replay.json
cmp hidden-replay.json evals/discovery_v1/hidden.json
python3 -m unittest discover -s tests -p test_hidden.py
```

The control command reads only the public packet. Replace the candidate with a separately developed expression to test another predictor. The public example below evaluates two columns of each unseen row. Set `packet_id` to the value in the packet.

```json
{"packet_id":"COPY_FROM_PACKET","expression":["add",["sin",["x",0]],["mul",0.2,["x",4]]]}
```

Each expression must fit in 1,024 nodes at depth at most 24. The evaluator accepts a fixed vocabulary of numeric operations and finite coefficients. It rejects arbitrary code, external calls, file access, invalid feature indices and intermediate results above 100 million in magnitude. Input files are limited to 128 KiB for model submissions.

## Independent evaluation

1. The host creates a new directory without a practice seed. Run `python3 -m biotwinbench.discovery.hidden new blind-round`.
2. Give the participant only `blind-round/public.json` in an isolated environment, with no checkout, evaluator, reference fitter or external lookup. The evaluator account must retain exclusive access to the round directory. Filesystem permissions alone cannot isolate processes running as the same user.
3. Freeze the submission before revealing any score. Use `python3 -m biotwinbench.discovery.hidden grade blind-round candidate.json`. The first parseable model claims the round before hidden execution. A rejected expression or numeric bounds violation consumes the claim. The result file includes the packet and submission identifiers. If multiple participants need the same test, the host should prepare separate private copies before evaluation and withhold feedback until all submissions are frozen.

## Reading the scores

Three disjoint sets of 128 new inputs measure performance under familiar conditions, larger input magnitudes and reversed correlation. Hidden targets are noiseless. Each split compares root mean squared error to the strongest of three public-data fits on that split. Those fits use linear ridge, quadratic ridge with all pairwise interactions, and the average of seven nearest neighbors. The best comparator can differ across splits.

Skill equals one minus candidate RMSE divided by comparator RMSE, with denominator floored at 1e-12. One is perfect. Zero ties the best comparator. Negative values report the magnitude of underperformance. The headline number is the lower of the two shifted skills. The familiar split remains visible as a diagnostic.

For [practice seeds 0 through 11](../evals/discovery_v1/hidden.json), the developer's public-data fit averaged **0.7105** on this worst-transfer measure, ranging from **0.5184 to 0.8416**. A separate private oracle implementing the exact simulator reached 1.0000 to rounding. The developer knew the generator design, and these are feasibility checks. Blind model difficulty remains unmeasured. Fresh seeds change the system instance but retain the same generator assumptions. Long-term contamination resistance requires new held-out system families.
