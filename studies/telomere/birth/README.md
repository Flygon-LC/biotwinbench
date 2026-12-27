# TeloBench · What can birth tissues tell us about age four?

A fixed score combining two birth tissues correlated more closely with blood telomere measurements at age four than cord blood alone in a retrospective analysis of published Belgian summaries. **The evidence supports measuring a second tissue in this sample. It leaves the choice of model open.** Equal averaging could win. A two-input linear regression optimized on the same outcomes can always match or exceed this score.

[Offline explorer](demo.html) · [Analysis plan](PLAN.md) · [Grouped extension](EXTENSION.md) · [All calculations](results.json) · [Prediction code](../../../biotwinbench/simulators/telomere_birth.py)

## What was measured

[Martens et al., Figure 2 and sections 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7808927/#fig0002) reported both associations. In ENVIRONAGE, 273 children had a cord blood and a later blood reading. Among them 242 also had a placenta reading. We assume the reported cord–placenta and placenta–later correlations use the same 242 children. If they use different subsets, the combined inference must be withdrawn. Only children returning with usable measurements contribute. Samples for a child were assayed together on the same plate. The follow-up was later in life, but laboratory processing was paired.

Let X be cord, P placenta and Y later leukocyte relative telomere length (T/S), each standardized within those 242. Use a = corr(X,P) = 0.56 and b = corr(P,Y) = 0.60 with ±0.005 for rounding. The article's 0.71 for X and Y describes **273** children. We leave the smaller group's correlation c unknown.

We borrowed k = 0.168531 from the [adult GTEx training estimate](../tissues/internal.json), a different population, scale and assay context. Score X + k(P − aX). Only birth summaries enter that score. It retains the measured cord level and borrows the part of placenta that a linear fit to cord would miss. Applying a cross-sectional adult weight to this new setting is a hypothesis. We read the Belgian results before writing the local plan. This is exploratory model evaluation on previously published data, without prospective testing.

## What the numbers support

The ranges below enclose possible **differences in Pearson correlation** with Y. Positive values favor the fixed score. Endpoints are rounded out to 0.001. They reflect incomplete reporting and assumptions about figure rendering. They do not quantify sampling uncertainty.

| Comparator | Any 242 of 273 | Also require five published-plot band counts |
|---|---:|---:|
| Cord only, including optimal linear recalibration | +0.005 to +0.048 | +0.009 to +0.037 |
| Placenta only | −0.036 to +0.316 | +0.056 to +0.279 |
| Equal average of standardized readings | −0.072 to +0.065 | −0.038 to +0.051 |
| Replace placenta residual with independent noise of equal variance | +0.014 to +0.053 | +0.018 to +0.043 |

The noise comparison uses zero covariance by construction. It cannot rule out a common laboratory effect. In the main calculation only about 0.033 of unaccounted correlation in b, holding a and c fixed, could remove our conservative guarantee. That sensitivity is a bound on the argument, not an estimate of plate bias. No raw Belgian measurements, plate identifiers or age-four assay replicates were available here.

If both forecasts get the best intercept and scale **on these same outcomes**, the fixed score removes 5.47–8.68% of the squared residual left by cord alone. These are retrospective fit bounds. They do not imply a similar out-of-sample reduction in forecast error. The nominal best two-input regression gains at least 5.11% over cord even without using the figure, as shown below. Those lower bounds are conservative and use different information.

When we use an already fitted cord slope c and add the fixed placenta term without changing its scale, the relative reduction is 4.91–11.93%. A second comparison uses a persistence coefficient d = 0.62975 from the [WASH Bangladesh analysis](../longitudinal/README.md), calculated as the raw T/S correlation across visits in 535 children. The additional term saves 0.009–0.087 standardized MSE units versus dX. Against the optimal cord fit cX that range becomes −0.065 to +0.076. The externally weighted rule could lose. Each MSE comparison requires the age-four mean and scale and cannot establish error in absolute T/S units.

## Why the missing overlap matters

The partial R² from adding P to a refitted X regression is

    (b − ac)² / ((1 − a²)(1 − c²)).

For b > a > 0 its minimum over c occurs at a/b. Subtracting (b² − a²)/(1 − a²) leaves the nonnegative remainder (bc − a)²/((1 − a²)(1 − c²)). Even at b = 0.595 and a = 0.565 this floor is 0.051118. It refers to **remaining** variation, rather than total variation. It only uses the paper's rounded correlations. With ±0.01 rounding the floor is 0.03436.

The score's correlation is (c + k(b − ac))/sqrt(1 + k²(1 − a²)). The equal average gives (b+c)/sqrt(2+2a). For an optimal joint fit use the square root of c² + (b − ac)²/(1 − a²). The reduction in standardized squared error from adding the fixed term is 2k(b − ac) − k²(1 − a²) for any fixed cord slope. Subtract (d − c)² when comparing d plus the new term to c alone.

### Bounding c

[The script](subsets.py) measures vector marker centers in panel A of the [pinned paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC7808927.1/PMC7808927.1.pdf). The panels reproduce r = 0.71069 and 0.59816, consistent with the two-decimal correlations. Squaring the latter gives 0.358, slightly above the paper's 0.354. Marker positions are approximate. We neither match marks across panels nor save individual coordinates.

1. Standardize the full panel's two axes. Any mean over m marks lies between the means of the m smallest and m largest values. Apply this to the coordinates and their squares to bound the centered variances u,v.
2. Let l and h bound sqrt(u/v). Then (u + lh v)/(l+h) ≤ sqrt(uv) ≤ (u+v)/2. For any candidate correlation q, use these inequalities to bound covariance minus q sqrt(uv). Each bound involves a mean of a quadratic in paired coordinates plus a quadratic in the subset means. Rotate that second quadratic into a sum and difference of the means and discard the favorable term. Bound the remaining squared mean by the same sorted-sum rule. Bisection keeps only endpoints certified by the inequalities. The tests compare the results with exhaustive subsets of small arrays.
3. Allow 0.05 PDF page units of error per coordinate. Centering cannot increase the perturbation norm. Normalization changes a unit vector by at most twice the perturbation norm divided by the unperturbed norm. Add the two bounds to cover changes in correlation. The resulting enclosure for c is about 0.525–0.902. At ten times the assumed rendering error even the direction of the fixed score's advantage over cord becomes uncertain.
4. The exploratory grouped calculation repeats the sort within five broad horizontal bands using counts of 50, 56, 45, 38 and 53 points from panel B. Both vertical axes must share the same scale and origin. Boundaries lie in gaps in A with a margin above 0.10 in both panels. This narrows c to about 0.628–0.860. No child-level link is needed.
5. [Evaluation](evaluate.py) subdivides the c interval into 10,000 closed intervals and propagates bounds over each interval, with rounding ranges for a and b. The calculations can include impossible combinations. The bounds need not be attainable.

### A simpler model fits every main case

After the comparison we tested whether these correlations require biological interaction across tissues or time. Take one fixed, unit-variance variable S and three independent unit-variance errors independent of S. Give each standardized measurement the form `w S + sqrt(1 − w²) error`. Set the three squared weights to ac/b, ab/c and bc/a in X, P, Y order. All stay between zero and one over **the entire main uncertainty box**. Their pairwise products of positive square roots recover a, b and c exactly. For Gaussian errors and S, conditioning on the two birth readings then gives the same prediction as optimal two-input regression.

The data summaries therefore permit a world where the second tissue simply gives another noisy reading of a stable starting level. This counterexample uses the outcomes to establish compatibility. It does not compete as a forecast, establish the source of the shared signal or explain every feature of the data. Distinguishing a changing biological system from a common baseline needs additional observations, such as separately processed repeated measures in both tissues.

### Sampling and falsification

Under independent Gaussian linear errors, a conventional two-sided partial-correlation null test with one adjustment gives a nominal p no larger than 0.00041 at n = 242. Replacing n with 50 for illustration gives a bound near 0.118. Neither choice corrects for shared plates, cohort selection, the many analyses explored or selective reporting. Separate approximate simultaneous 95% Fisher intervals for a and b overlap enough to permit a zero population floor. That deliberately loose sensitivity ignores their covariance and is distinct from the conditional null test. **We cannot certify a gain in a new cohort.**

The separate EFPTS study in the same article lacks the matching cord control and uses a different endpoint. It cannot replicate this comparison. The [growth and function studies](../longitudinal/README.md) also failed to establish useful transfer. The next test requires unseen follow-up outcomes, separate lab batches or plate controls, and refitted single-input, equal-weight and flexible two-input models on the same split. Nothing here measures telomerase activity, polymerase fidelity, cancer risk, lifespan or a treatment effect.

## Replay

From the project root install NumPy and pypdf (tested with 2.5.4 and 7.4.2). Use a private cache outside the repository. The download option fetches the public paper and the pinned WASH file. Keep research data local. The full bundle can also regenerate the GTEx slope.

```sh
python -m studies.telomere.birth.evaluate ~/.cache/biotwinbench/telo-replay --download --check
python -m studies.telomere.birth.demo --check
python -m unittest tests.test_telo_birth
```

This unranked study leaves the competition archive unchanged.
