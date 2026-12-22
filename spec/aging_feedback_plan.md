# Tissue feedback evaluation plan · 22 December 2026

We fixed this internal comparison before extracting the NHANES telomere outcomes. We have seen the earlier GTEx, staining and organ comparisons. We will retain the existing simulator as the default, preserve the old leaderboard and publish the new experiment separately, including negative results.

## Dynamics to test

Keep all ten tissue profiles, the five site fractions, developmental arms and body coupling. In each tissue integrate two additional dimensionless states from zero at age 20. Use the same age-20 equilibrium for the original and experimental branches. Let T, P, V be transient, persistent and vacant fractions, F the replacement flux after the new renewal penalty, and u the local turnover profile. These coefficients are synthetic hypotheses chosen before the comparison. We will not tune them using the new measurements.

* Clearance demand D = 2.10 T + 0.46 P. Local immune workload W grows at 4 D (1 − W) and resolves at 0.35 W per year. Replace the local divisor 1 + 2 P by (1 + 8 D) / (1 − 0.6 W) in the immune-dependent clearance term. This makes both arrested pools compete for finite throughput. Retain immune-independent losses.
* Replicative stress R grows at (0.012 u + 0.8 F) (1 − R) and resolves at 0.06 R times local autophagy per year. Multiply replacement by (1 − 0.65 R), add 0.025 R to the DNA damage gain and 0.012 R to the stem reserve loss, and 0.01 R to telomere attrition gain. Add 0.12 R to arrest per stressed site. The existing stress, repair, persistence and inflammatory loops carry these changes into organ dynamics. Run each addition alone and both together.

## Human measurements and comparison rules

Primary new endpoint is cross-sectional leukocyte telomere T/S ratio, CDC NHANES [1999–2000](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.htm) for fitting and [2001–2002](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/TELO_B.htm) for testing. Keep cycles separate. Link by SEQN within cycle. Use valid positive TeloMean with positive WTMEC2YR and ages 20–79. Report counts and exam-weighted arithmetic means in six ten-year age groups. Keep outliers. Use public aggregates only.

For the original, workload only, replication only and combined branches use the uninjured original arm at seed 42 and 12 steps per year. Average 1 − telomere_attrition of the immune/hematopoietic tissue over the ten integer ages per group. For each branch fit an intercept and slope by least squares on the six fitting means. Apply the same rule to mean chronological age. Include a flat fit and a direct copy of the training means. Score mean absolute error in T/S units with equal weight over the six test means. Also swap cycles and fit on three younger groups only to predict the three older groups of the other cycle. Compare the combined model to both original and age in the primary test. Do not pool different assays or treat a comparison of means as a longitudinal or clinical validation.

Repeat both GTEx gene comparisons using the existing frozen readout and age control, refitting slopes only on the original fit donors for each branch. Repeat the seven published organ profile comparisons. These are retrospective checks. Show discrepancies and test injury, conservation, convergence and feedback ablation separately.

## Recovery pilot

Use the combined branch with a fresh random seed, 60 training and 24 test cases. Keep the existing six classes, two numerical targets, balance and point rule. Give the common pre-injury state and only one-year injured-minus-peer responses, withholding the separate peer and hit values. Use a training median and a nearest response control. Rank complete entries by unrounded mean score. Record omissions, errors above the maximum training age and leader stability on removal of each organ. Withhold the key and seed from entrant folders and score after collection. Accuracy here measures synthetic reconstruction only.
