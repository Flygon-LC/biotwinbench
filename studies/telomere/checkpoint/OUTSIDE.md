# Prospective analysis plan for a retrospective cohort

**Status** · Synthetic rehearsal only. No application submitted, no access granted and no participant records obtained. This is a local specification. It has no external timestamp or independent registration.

## Why this cohort

[Lin and colleagues](https://doi.org/10.1042/CS20140481) describe 216 Baltimore Longitudinal Study of Aging participants followed for about five years. The actual eligible count will be smaller or equal. Table 1 reports R² of .38 with age and sex and .39 after adding activity. It pools visits and the number of samples falls from 364 to 320. Subtracting those figures cannot tell us whether knowing a person's enzyme activity helps predict their later length. The study also distinguishes cell composition and enzyme activity. [NIA provides the application route](https://www.nia.nih.gov/research/labs/blsa). We have not confirmed whether the exact ancillary measurements remain shareable.

## Request for the custodian, unsent

Could your team confirm whether the paired baseline and nominal five-year resting T-cell measurements in DOI 10.1042/CS20140481 are available for a secondary prediction analysis? We'd like to compare the same participants, with and without their initial telomerase activity, when forecasting a later T-cell telomere length. We can supply a local script and accept disclosure-reviewed aggregate output alone. Please advise which approvals, measurement units, detection codes and data-use terms apply. No records or identifiers are requested by email.

## Fixed comparison

Use one baseline and the paired nominal five-year visit in the paper. No intervening information, activated-cell assays, B-cell substitutions or 12-year visits. Require baseline age in years, sex as recorded for the study, initial resting T-cell length, initial naïve T-cell percentage, initial resting T-cell telomerase activity and the follow-up T-cell length. Use the same length assay and units at both visits. Require activity in the published equivalent-cell scale. Confirm that non-detects correspond to zero before using that code. Otherwise stop and document the measurement issue. Exclude missing fields explicitly and report total eligible and excluded counts under local rules. Unknown or incompatible units, missing mappings or duplicates must be resolved locally before export. Freeze cohort, script and settings before comparing outcomes.

The primary comparison adds log(1 + activity) to a ridge fit containing age, sex, baseline length, naïve fraction and centered squares of age, length and naïve fraction. The secondary comparison adds the centered interaction of activity and naïve fraction beyond both main effects and all four squares. The model family, fixed penalty 0.1 on standardized slopes with mean loss, and five person folds stay the same across all resamples. A separate ordinary regression on baseline length and repeating the baseline are additional checks. All preprocessing and coefficients are refitted on the training part. The outcome is the later length in the same units, without conditioning on survival past that visit.

Repeated draws of one person always stay in their original fold. Report paired percentile ranges from 1,000 participant resamples with full refits, conditional on fold assignment. No choice of seed, cohort exclusions or settings based on scores. A candidate activity signal must improve MSE over all three comparators, have a positive lower bound versus the clinical control, and improve MAE versus that control. The interaction is exploratory. Even a passing activity result needs replication. Associations among returnees cannot establish causality, healthy lifespan, or safety.

## Authorized local use only

An authorized custodian should prepare a table with this exact CSV header inside an approved environment. The key is a random, unique local alias per person, never a name or study ID. Use the study's binary sex indicator as in Table 1. One complete eligible pair per row. Do not send records to us or an AI service. Run on a secure system, inspect all output locally and follow the site's release rules. A minimum sample check in code is a numerical guard and conveys no permission to release results.

```
key,age,male,length,naive_pct,activity,later
```

```sh
export OPENBLAS_NUM_THREADS=1
python -m studies.telomere.checkpoint.outside --rehearse
python -m studies.telomere.checkpoint.outside --local /approved/path/to/pairs.csv
```

The first command simulates invented observations with an intentionally strong signal to check the program. It gives no biological evidence. The second reads the file in memory and writes summary metrics only to standard output. It has no network operations. It assumes a single harmonized assay and one paired specimen per person, which the script cannot verify.
