# Does the signal travel from plasma to white cells?

Local analysis plan, before fitting or scoring. This is retrospective. The papers,
their main findings and the table layouts are known. No independent registration or
unseen publication is implied. All tests here are outside the scoring leaderboard.

## Decision

* Two sources. [Buck et al.](https://doi.org/10.1038/s41467-026-77352-z), 12 children with
  dyskeratosis congenita (DC), plasma CDTA to lymphocyte length in kb. [Dey et al.](https://doi.org/10.18632/oncotarget.23767),
  28 unaffected BRCA carriers and 28 study controls, plasma telomeric DNA to relative
  leukocyte length. Fit these three groups separately, preserving assay units. The two
  adult groups share a paper and selection scheme. Do not combine them as replications.
  Use published point estimates. Exclude missing outcome, exposure or primary controls.
* The biological hypothesis is that greater abundance of telomeric DNA in plasma
  tracks longer telomeres in blood cells within a group. Estimate conditional response
  with a log link on the plasma **input** and linear readout. Test both unconstrained
  ridge and a positive response, which falls back to the base fit when the partial
  coefficient is negative. Primary prediction uses **unconstrained** ridge. For the
  expected direction require a positive full-sample coefficient.
* Refit with each person absent. Intercepts free. Standardize inputs using the training
  population SD. Zero constant columns. Ridge penalty 1 on the sum-of-squares scale.
  Baseline uses log age in years and (children) sex and indicators for the first reported
  gene or (adults) BMI, current smoking and menopausal state, plus reported gene class
  among carriers. Include all observed categories in one-hot coding. No row-order joins.
  Compare with adding log plasma only. Secondary checks use age alone, mean only, raw
  plasma, and penalties 0.1 and 10. An even stronger child comparator gives both runs
  granulocyte length. Check plasma against granulocytes, B cells and naive T cells where
  available as secondary readouts. Test granulocyte to lymphocyte length as a paired
  positive control under the same baseline and criteria. It shares a specimen and assay.
* Score relative reduction in leave-one-person-out RMSE. Refit in 4,000 person
  bootstraps keeping all copies together (redraw if fewer than three distinct people,
  omit undefined comparisons and report counts). Use percentile 95% limits as a
  stability check. Recompute after deleting each person in turn. For specificity,
  reassign plasma within first-gene groups in children, exhaustively. Among adults
  randomize within gene group for carriers, within sample for controls, 4,999 draws
  plus observed. Report the share at least as good with ties. This breaks some
  covariate relations too, so this is a stress test, not an exact conditional p value.
* A convincing shared signal needs at least 5% improvement in **each** primary group,
  lower bootstrap limit above zero, positive slope, positive gain after each single
  deletion, and at most 5% matching or better shuffles. Even a pass needs testing on
  new samples. No secondary panel or altered threshold can rescue a failed comparison.

## Group contrast and scope

Separately report the fraction of DC / other marrow-failure pairs in which the
child with DC has the lower CDTA. Give ties half credit. Bootstrap people separately
in each group. Check age and sex by comparing ridge group scores on each pair after
holding out both children, with and without plasma. No diagnostic threshold or future
outcome is estimated. This contrast has no length labels for the other children and
cannot validate a length sensor. Neither study tests an effect on cancer or aging.
