# Linked follow-up forecasting

Submit one small, adaptive estimation policy in answer.json. A starter that works is supplied. Run python3 -B linked_engine.py for toy checks. You receive the panel definitions and sample sizes only. The evaluator fits your policy to training statistics in each of five participant folds. No real observations, split or accuracy feedback are available during this round.

For each continuous target predict the signed change from the corresponding clinical baseline (first columns, same order). In cognition predict the 0/1 progression flag directly with an unclipped linear score. For each fold clip predictors at the training mean ±3 population SDs, then recenter and rescale on training data. Center and scale each target on the training fold without clipping. Zero SD is replaced by one. An intercept of zero in these units predicts the training mean. Use all eligible inputs for the scored model. A second diagnostic repeats the exact procedure with extra columns omitted. Both runs must work.

For each panel supply three scalar expressions, shared by its outcomes and evaluated for every input column i. Given training second moments C = E[xxᵀ] and b = E[xy], solve (C + diag(penalty))w = b + penalty * prior, where the rightmost product is elementwise. Multiply each fitted coefficient by retain. Use penalty in [0.001,1000], prior in [-2,2] and retain in [0,2]. Each can be a number or an arithmetic string over these inputs.

- n training people, p active predictors
- own is 1 for the clinical baseline matching the target, otherwise 0. No own column for cognition
- binary is 1 for cognition only. age is 1 for the age column. extra is 1 for additional, nonclinical-block predictors
- r is b[i], base is b[own column] or zero for cognition
- redundancy is the largest absolute training correlation with any other active predictor
- noise is 1/sqrt(n)

Use + - * / ** with literal signed integer exponents from -4 to 4, abs sqrt exp log min max. Each expression must fit 400 ASCII characters, 128 AST nodes including wrappers and depth 20. See aging_math.py. No identifiers for people, folds or specific columns beyond these flags. No encoding lookups or remembered outcomes. An invalid rule or a failure on a real fold makes the entry unscored. Keep all keys, include a 1–1500 character hypothesis with recollections disclosed and stay within 8192 UTF-8 bytes. No duplicate JSON keys or nonfinite numbers.

Pool held-out squared errors per outcome in original units across five folds. The outcome earns 100 times the clinical reference MSE divided by the sum of reference MSE and your MSE. Reference uses clinical columns only and starter parameters. Average outcomes equally per panel and panels equally. Higher is better. Forecast policy performance is the new contest. For the series leaderboard its score and the earlier frozen 2.0 score each have half weight. The diagnostic without extras earns no points.

One independent attempt per provider, offline standard-library Python only, one process at a time. Use only these files and your own work in this directory. No project access, network, other entries, delegation, git, installs or external lookup. The four-minute target is soft. State when final, describe your method, judge the task and report limitations, prior data recognition and protocol issues. Claims concern retrospective prediction only.
