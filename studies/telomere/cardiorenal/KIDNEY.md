# What does baseline telomere length add for cystatin C?

[Zhang et al.](https://doi.org/10.1007/s12603-017-0905-4) measured 80 adults twice in Beijing, in 2011 and 2014. Under the assumptions below, adding initial leukocyte telomere length to initial cystatin C reduces **in-sample** linear RMSE for later cystatin C by **8.72–9.93%**. With age also in the comparison, **zero gain is compatible with the published summaries**. No held-out errors can be computed from these tables.

## Reading the summaries

Use [Tables 2–5, Figure 2 and the Discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC12876334/). Assume the same 80 people throughout, Pearson correlations, changes in original units (later minus earlier), ordinary partial correlations for age adjustment, and rounding to nearest. The paper leaves some conventions unspecified. Treat age at follow-up as initial age plus a constant. The code uses the paired subset only. The larger 2014 survey includes other people.

The wider range uses correlations alone. Also assuming standard two-sided t tests for the correlations gives an outer range of **8.95–9.71%**. Both ranges reflect rounding and conservative algebraic bounds. They omit sampling uncertainty. Interpret printed p = .000 as below .0005 for this check. This convention does not reconcile every row in the paper. For example, the separate serum creatinine change entry in Table 4 gives r = .013 and p = .913. At n = 80 the latter implies a magnitude below .012482, too small to round to .013. We use only cystatin C here.

## Reproduction

Write T for telomere restriction fragment length in kb, Y for cystatin C in mg/L, D = T₁ − T₀ and E = Y₁ − Y₀. Call the correlations in printed order (a,b) in Table 2, (A,B) in the unadjusted column of Table 3, (e,f,g) in Table 4, and (i,j) in Table 5.

Let L,H be the SDs of T₁,D divided by the SD of T₀. Because T₁ = T₀ + D, the two levels have the same residual after projecting on D. Thus L = √[(1−A²)/(1−B²)] and H = LB−A. Both are monotone in each argument over these rounding intervals. Let t,s be the corresponding SD ratios for Y₁,E relative to Y₀. Expanding covariances gives

    (Lb − Hf)t = a + is
             ft = e + gs

Cramer's rule gives each ratio as a quotient of functions linear in each of a,b,e,f,g,i,L,H separately. The denominator is positive at all 256 corners, hence throughout the box. Holding all but one coordinate fixed, each quotient is monotone or constant. Evaluate corners and bound both ratios separately. Ignoring dependence among intervals and reserving j for validation can widen the range.

With c = corr(Y₀,E) = (t²−1−s²)/(2s), the partial correlation is (i−ac)/√[(1−a²)(1−c²)]. Its square is the fraction of residual squared error explained by T₀ after Y₀. Both fits include an intercept. Replacing E by Y₁ leaves both residuals unchanged since Y₀ is already included.

## Why the age adjustment matters

The two covariance matrices in [kidney.py](kidney.py) are constructed examples. Their common four-variable block matches the printed SDs, correlations and p-values. The tests also verify consistency with the paired t statistics in [Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12876334/), assuming four groups of 20. No individual records are reconstructed.

Both examples preserve the reported age–T correlations, Table 3's age-adjusted results, and the Discussion's p = .119 for D versus Y₁ adjusted for age. Only the unreported correlation of age with Y₀ changes. At approximately .090 the partial covariance of T₀ and Y₁ given Y₀ and age is zero. A correlation of .450 gives **2.60%** improvement. Both matrices are positive definite. The summaries therefore leave the age-adjusted gain undetermined.

Run `python -m unittest tests.test_telo_kidney` from the repository root. The function `studies.telomere.cardiorenal.kidney.analyze()` returns the aggregate comparison with NumPy and SciPy.
