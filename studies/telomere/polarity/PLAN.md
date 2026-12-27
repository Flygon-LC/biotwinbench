# Can a blood measurement distinguish two lung cancers?

Local retrospective plan, December 26, 2026. Written before matching or scoring the cancer tables. The first two adenocarcinoma rows were visible when checking format. The expected direction is published, including in work using the same cancer studies. We already know the fibrosis results. No new disease association, private trial, individual cancer prediction, telomerase intervention or causal claim.

## Locked comparison

Forecast allele log odds for lung adenocarcinoma (GWAS Catalog GCST004744). The predictor under test is the signed All of Us European ancestry blood telomere coefficient, positive for longer telomeres. The two lung inputs are squamous cell carcinoma (GCST004750, overlapping controls) and clinical pulmonary fibrosis (GCST90984755). Reverse the roles of the cancer outcomes as a specificity check. Include an IPF target using both cancer outcomes as a descriptive direction check. People may overlap between studies.

Start with all 183 UK PC1 sites from the fibrosis study. Include exact GRCh38 position and SNP pair matches with a valid estimate in US blood, clinical fibrosis and both cancers. Use harmonised effect alleles, require finite effects, positive standard errors, frequencies 1–99% and within ten percentage points of UK blood, align to its minor allele. No outcome significance filters. Repeat on the two existing geographically separated panels of 119 and 250 sites from the fibrosis replay without fitting on those sites. Distance of more than 1 Mb reduces direct duplication and does not establish independence. Treat these as two tests of extrapolation in the same cohorts.

## Models

Hold out each chromosome in turn. Fit by least squares weighted by inverse squared target standard error. Compare these candidates and refit their controls from scratch using identical training sites.

1. Single slope through zero for signed blood length against predicting zero.
2. Other cancer and clinical fibrosis slopes through zero, adding one coefficient for signed blood. This is the primary comparison.
3. The two lung coefficients, a flag for the same five regions used in the fibrosis study and interactions with each lung coefficient, plus blood sign, absolute blood coefficient, minor allele frequency and an intercept. Add the signed blood coefficient. Fit both by ridge with unit root mean square scaling of all columns on training sites and penalty 0.1 times the sum of training weights on all scaled coefficients except the intercept.

For transfer freeze all fits from the full first panel. Report percent reduction in mean squared prediction error after dividing each residual by its target standard error. Give results against zero too. Quantify sensitivity by 10,000 paired resamples of chromosomes with predictions fixed, omitting one chromosome from scoring and removing all five known regions within 1 Mb before fitting and scoring. Repeat removing ambiguous A/T and C/G pairs. Randomly flip the blood signs 4,999 times, refitting the primary comparison each time. This is a marginal sign check, given possible correlation with other inputs. Check whether adding blood reduces normalized error by more percentage points in adenocarcinoma than in squamous carcinoma using paired resampling.

## Decision

Require at least 60 markers and 15 chromosomes on each panel. For the first panel require a positive fitted blood-only coefficient for adenocarcinoma and a negative one for IPF, at least 5% gain in all three comparisons for adenocarcinoma, positive paired 95% lower limits for all three, positive gains after deleting any one chromosome and after removing the five regions, primary sign P below 0.05 and a positive lower limit on the specificity difference. Require primary gain and gain of the combined model against zero both positive with positive lower limits in each transferred panel before claiming reliable generalization. Three panels in shared studies cannot establish replication in new people. No impact on official rankings.
