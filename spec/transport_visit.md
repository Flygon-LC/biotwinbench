# Can a grip forecast transfer to a different follow-up schedule?

This **unranked** comparison asks whether a shared physiological age curve helps predict grip after the same statistical calibration as a simple average. The central comparison is calibrated versus refit. No leaderboard points depend on this check.

## Data and timing

Fit only on the 160 [Rancho Bernardo development participants](extension_people.md) from [RoyChoudhury, 2019](https://doi.org/10.17632/pfxd9j49xg.4), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use visit 7 age and grip in kg at visits 7 and 8 to predict visit 9 grip. The four-year spacing between visits is nominal. Individual dates are unavailable.

Apply the frozen rules to all 55 [complete grip histories](visit_external.md) from [Dreyer, 2020](https://doi.org/10.6084/m9.figshare.13368776.v1). Use baseline age, baseline grip and six-month grip to predict grip at month 18. Omit sex and gender because coding differs across sources. Use no other participant fields or external sample statistics. The two calibrated fits assume the numerical grip scale is comparable to kg. The external file leaves the unit unspecified, so report errors in **source units**. The three unfitted rules work on any common proportional scale.

## Fixed forecasting rules

Let `x0` and `x1` be positive grip readings at ages `a0` and `a1`, and let `a2` be the target age. Use the existing [combined grip curve](personal_simulator.md) `S`, interpolating between adjacent birthdays. The external ages are baseline age plus 0, 0.5 and 1.5 years.

| Method | Forecast |
|---|---|
| Repeat | `x1` |
| Mean | `M = (x0 + x1) / 2` |
| Combined | `P = S(a2) × (x0 / S(a0) + x1 / S(a1)) / 2` |
| Refit | Apply a fitted correction to M |
| Calibrated | Apply a separately fitted correction to P |

For each anchor `A` in `M, P`, regress `log(observed grip / A)` on second-visit age, `log(x1)` and `d = log(x1 / x0)`. Use natural logs. Subtract development means, divide by development population standard deviations and minimize mean squared residual plus 0.1 times the sum of squared slopes. The intercept is unpenalized. Constant columns have zero slope. Both fits use the same participants, features and penalty.

Let `D` be the fitted log correction at the person's second-visit age and grip with the **raw** log difference set to zero. Let `w` be the standardized difference coefficient and `s` the development standard deviation of the difference. The external forecast is

```
A × exp((1.25 / 6) × D + w × d / s)
```

The two measurements have equal weight in the anchor. From their midpoint to the target, the nominal interval falls from six years to 1.25 years. We scale the drift correction accordingly. The difference term keeps its fitted weight as a correction for noisy readings. This assumes comparable measurement noise and can misattribute real change to noise. The raw physiological projection already uses the external calendar. Neither timing assumption is identified by the training data.

## Reporting and local replay

Bias is mean forecast minus observation. Each gain is control RMSE minus calibrated RMSE, so positive favors calibration. Resample 55 complete rows with replacement together across methods, 2,000 times with Python's `random.Random(20261223).choices`. Take linearly interpolated 2.5th and 97.5th percentiles of each paired gain. The intervals condition on the trained rules, omit training uncertainty and have no multiple-comparison adjustment.

Keep both source files outside the checkout. From the project root, call `scripts.transport_visit.analyze(folder)` with a `Path` containing the two pinned files described above. The [script](../scripts/transport_visit.py) returns aggregates only. The [synthetic tests](../tests/test_transport_visit.py) require neither file.

The external cohort received dental rehabilitation and had a much shorter observation window. This check cannot distinguish aging from other causes of change, validate a physiological mechanism or estimate treatment effects.
