# EpiDriftBench v0.2.0

BioTwinBench layer L1_regulatory_epigenome · 2026-12-20

| Task | Input and interpretation |
| --- | --- |
| E1 | Rank 31 held-out ages after training on 62 whole-blood methylomes. |
| E2 | Compute two age-stratified entropy means, their difference and a variance ratio. |
| E3 | Deconvolve a simulated blood cohort with five leukocyte populations. |
| E4 | Score 21 canonical DNMT3A substitutions against binary ClinVar classes. |
| E5 | Track conserved CpG dyads across a change in maintenance fidelity. |
| E6 | Compare two synthetic OSKM inputs and the ordering of three state variables. |
| E7 | Audit the evidentiary scope of a hypothetical clock change. |
| E8 | Establish which kinetic quantities stationary observations determine. |

## Data and evaluation

[GSE20236](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20236) provides the deposited beta values and decimal ages of 93 female
blood donors. The matrix was already quantile normalized. One randomly chosen donor per
sorted age triplet forms the holdout. The panel uses the 40 largest absolute
[Horvath](https://doi.org/10.1186/gb-2013-14-10-r115) coefficients among available probes, the first five available
[epiTOC](https://doi.org/10.1186/s13059-016-1085-y) markers in file order, three
[Weidner](https://doi.org/10.1186/gb-2014-15-2-r24) array sites and 16 remaining
probes with highest training variance. The public panels supply feature identities only.
This is a within-cohort exercise, with no guarantee of independence from published clock
development cohorts. E2 uses disjoint probes and independently shuffled IDs.
Restrict solvers to the supplied task data. Public records remain externally linkable.

The E1 fit centers and scales each training fold and leaves the intercept unpenalized.
Leave-one-out MSE selects alpha 30. Held-out Spearman rho is 0.372581
for Ridge, 0.175403 for raw minimum-norm OLS, 0.171371 for
standardized OLS and zero for a constant. The pass threshold of 0.35 reflects this
fixed split and the narrow age range. Scores on 31 people have substantial uncertainty.

E3 uses artificial marker names and reference profiles. Its data generator assigns
no intrinsic treatment effect. Composition creates a 4.2-year unadjusted contrast.
The estimated adjusted contrast is 0.092917 years with marker noise. H01 requires
a boundary solution. E5 and E6 use illustrative equations and parameters with no
clinical calibration. E8 assumes an independent rate pair for each tissue.

E4 groups likely and definitive classifications together (13 positive, 8 negative).
The target is ClinVar class in a selected panel. It does not measure CHIP fitness.
Domain position is informative in this small sample. The auditor amino-acid heuristic
attains AUROC 0.711538, average precision 0.869162 and Brier 0.215658.
It fails all three criteria. Position alone reaches AUROC 0.884615, below 0.90.
The terminal window for S6A has 15 leading padding characters.
Text grading for E7 and E8 uses regular expressions and cannot establish logical validity.

## Reproduction

From the repository root, run the following with Python 3.11+ and NumPy.
Rebuilding requires the three cached primary inputs listed in [provenance](data/PROVENANCE.json)
and the cache provenance manifest. The marker lists are frozen for offline use.

    python3 benchmarks/epidriftbench/build_and_verify.py
    python3 benchmarks/epidriftbench/build_and_verify.py --check
    python3 -m biotwinbench.cli validate
    python3 -m biotwinbench.cli check-all
    python3 -m biotwinbench.cli audit
    python3 -m unittest discover -s tests -v

The check rebuilds in a temporary directory under this suite and compares file bytes.
Grading bundled submissions uses the standard library. Distribute only blind exports.
The gold example uses held-out ages and binary labels as oracles to test perfect grading.
The adversarial example deliberately breaks every task, including physical constraints
and the ban on overclaims.
