# Same training sample for both people

Post-scoring sensitivity. Comparing two leave-one-out clinical predictions compares two different fitted models, each trained on the other person. Drop both participants together instead. Refit a single ridge per pair and target using the same nested penalty selection on 18 people. Score predicted differences on the two excluded people. A constant forecast has exactly zero predicted difference. Report gain of the frozen healthy model, the equal average and fixed carrier correction against this stricter local comparator. No resampling of individual pairs as independent observations.

Separately decompose the change in raw squared error under the inherited-deficiency correction into calibration (squared mean residual by cell) and resolution (variance of residual by cell). Use population denominators to make the decomposition exact. Verify with a standard library script on the pinned clinical XML without any enrollment-level output.
