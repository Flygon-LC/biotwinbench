# Stress mode for cohort prediction

These two optional variants ask for **posterior predictions** from noisy measurements. A single mechanism generated the observations. The grader integrates uncertainty over the competing hypotheses supplied in the packet. Thus distinct hypotheses can remain plausible without making the target impossible to compute. All processes are fictional.

Generate example packets from the project root.

```sh
biotwinbench discovery new exports/stress-demo --stress --suites wholehuman population --slots 1 11 21 --practice-seed 42
```

The evaluator retains the private directory. Isolate the public packet from the repository, tests and evaluator. The submitted arrays and zero-based plan selection follow [the cohort scoring contract](cohorts.md). The two stress suites have separate task distributions. Report them separately from the ordinary versions.

## WholeHumanBench

A hidden graph couples ten reserves through delayed nonlinear feedback and a separate decaying memory per system. Three calibration sites supply irregular observations of different systems during the first 12 reported years. Each site has a shared unknown measurement bias and an independent clock offset. Higher tiers allow a shift of up to one or two years in either direction. The schedule of shocks uses the true clock.

For each candidate, multiply Gaussian likelihoods within a site conditional on the bias and clock. Marginalize the pair **once per site**. Combine the three independent site likelihoods with the model prior. Then forecast the ordinary trajectory and a different initial condition under unseen shocks extending to 24, 30 or 36 years. Evaluate each three-stage redistribution separately under each model before averaging its utility. Taking the weakest reserve after averaging states can change the decision.

Both state vectors receive credit within 0.024 absolute error per coordinate. The utility scale is 0.018.

## PopulationTwinBench

Calibration consists of pooled binary counts. Participants have unobserved subtype membership. Every trial draws its own subtype. Measurements within a batch share a random misclassification rate. Average individual trial probabilities over subtype, account for outcome flips, and compute each batch likelihood conditional on its shared rate. Marginalize that rate separately for the two batches before combining the evidence.

The shifted population has a different marker distribution. The target is the distribution of latent reserve, including both subtypes, across competing models. A quantile of the predictive mixture generally differs from a mixture of quantiles. Each target panel contains 24 profiles with integer multiplicities representing 100,000 to one million people. The hypothetical plans extend beyond the observed calibration allocations.

The linear error scales for mean, lower quantile, median, upper quantile, fraction below the floor and rare-group mean are 0.025, 0.032, 0.03, 0.032, 0.03 and 0.024. The utility scale is 0.018.

## Validation and interpretation

Run `python3 -m unittest discover -s tests -p test_cohorts_stress.py -v`. The tests independently implement both forward models and probability-space inference from public packets, while the graders compute likelihoods in log space. A separate control receives the exact simulator with prior weights and ignores the observations. On direct generator seed 42 across all 30 slots per suite, that control passed 0/30 WholeHuman and 1/30 Population tasks. CLI practice seeds derive different per-form seeds.

These controls test inference feasibility, sensitivity to evidence and implementation consistency. They are developer checks. The actual difficulty for a given AI system requires blind evaluation. These finite hypothesis sets measure inference under a specified model family. They do not validate a causal model of human aging.
