# Does anchoring at each person's pre-flight average rescue the activity signal?

Post-scoring exploratory diagnostic written after observing that every fitted regression on R+180 lost to repeating the two-visit pre-flight log average (`repeat_average`, MSE 0.01344 versus 0.02455 for `history` and 0.02551 for `linked`). At n = 11, penalizing or refitting the slope on baseline telomere length shrinks predictions toward the group mean (MSE 0.03185). This follow-up tests whether holding the unit baseline weight fixed exposes a useful pre-flight telomerase activity effect, and derives the exact hindsight ceiling. It cannot rescue the failed primary test.

## Anchored offset comparisons

Define each participant's post-flight log offset as `d = y - repeat_average`, where `repeat_average` is the mean of log Telo-FISH at L−180 and L−60. Adding any offset prediction `d_hat` to `repeat_average` gives identical errors on `y` and `d`. Hold out one participant at a time with `telomere_flight.predict` at penalty 0.25:

1. `zero_offset`: `d_hat = 0` (`repeat_average`, zero fitted parameters).
2. `mean_offset`: held-out training mean of `d` (one common post-flight shift).
3. `change_offset`: ridge on standardized pre-flight log length change (`L-60` minus `L-180`).
4. `activity_offset`: ridge on standardized pre-flight mean log telomerase activity alone.
5. `linked_offset`: ridge on pre-flight log length change and pre-flight mean log activity jointly.

Evaluate all five across R+7, R+60, R+180 and R+270 on complete positive cases, and repeat R+180 under swapped final-two numbering and with the final two omitted. Report MSE and MAE in log units, percentage MSE gains of `activity_offset` over `mean_offset` and `zero_offset`, and percentage gains of `linked_offset` over `change_offset` and `zero_offset`. At R+180 compute 5,000 paired participant bootstrap draws (seed 6203, count weights with at least four distinct participants) and all 11 single-person omissions.

## Exact hindsight bound at R+180

Let `d` be the 11-person R+180 log offset vector and `z` be full-cohort standardized pre-flight mean log activity (zero mean, unit population variance). Consider any fixed linear rule `d_hat(alpha, beta) = alpha + beta * z`:

- **Unshifted (`alpha = 0`)**: adding `beta * z` directly to `repeat_average` gives MSE `mean((d - beta * z)^2) = mean(d^2) - 2 * beta * mean(d * z) + beta^2`. The hindsight optimum is `beta* = mean(d * z)`, achieving exact maximum MSE reduction `100 * (beta*)^2 / mean(d^2)` percent over `repeat_average`, with break-even roots `0` and `2 * beta*`.
- **Centered (`alpha = mean(d)`)**: allowing the hindsight group shift gives MSE `var(d) * (1 - r^2) + (beta - cov(d, z))^2`, where `r` is the Pearson correlation between `d` and `z`, achieving exact maximum reduction `100 * (1 - var(d) * (1 - r^2) / mean(d^2))` percent over `repeat_average` (and `100 * r^2` percent over the hindsight constant shift).

Report these exact algebraic bounds for the published, swapped and nine-person R+180 sets. Release only aggregate statistics; never output participant values or individual residuals.
