# Does the second blood measurement belong to the same person?

[Open the interactive study](demo.html) · [Aggregate results](results.json) · [Simulator](../../../biotwinbench/simulators/telomere_plasma.py)

**In two studies, switching the readings usually made predictions worse.** We hid
the telomere lengths of lymphocytes and used lengths measured in another white-cell
type, granulocytes. The correct matches beat swapped matches in 207 of 245 Belgian
pairs and 28 of 33 pairs with telomere disorders. The larger sample showed a clear
gain over age alone. The best way to use the second measurement varied across studies.
Neither a future rate of aging nor the advantage of a specific biological mechanism
has been established.

These are retrospective tests on published data. No official scores change.
The plans were recorded locally at different stages. Their hashes protect against
accidental edits and cannot establish timing independently. The articles and some
previous analyses of the reference data were already known. The findings below
include analyses selected after scoring. Intervals are descriptive, without correction
for multiple tests.

## One measurement, three possible predictions

[Reference data](https://doi.org/10.1371/journal.pgen.1002696) give age curves
for both cell types. We fitted the fresh and frozen preparations separately on
391 and 418 complete samples. Slopes can change at ages one and eighteen. With
sex available we include it as a main effect. Predict the lymphocyte length from
its curve and add a fraction of the person's excess granulocyte length over that
cell type's curve. With a fraction of one this is also a linear regression on
the difference between cell types. Shared inheritance or shared measurement error
could generate the signal.

The table averages the two reference predictions and corrects each study's mean
error using the other participants or blocks. This step needs local calibration
examples. It cannot be applied unchanged to the first person at a new site.
Values are root mean squared errors in kilobases (kb). Lower is better.

| Test group | People | Age model | Half link | Full link |
|---|---:|---:|---:|---:|
| [Mahieu, Belgian volunteers](https://doi.org/10.7554/eLife.111391) | 491 | 1.126 | 0.695 | 0.598 |
| [Sande, telomere disorders](https://www.jci.org/articles/view/181659/figure/1) | 66 | 1.341 | 0.892 | 0.739 |
| [Lawal, RUNX1 platelet disorder](https://doi.org/10.3324/haematol.2025.288522) | 40 | 0.633 | 0.512 | 0.614 |
| [Buck, children with dyskeratosis congenita](https://doi.org/10.1038/s41467-026-77352-z) | 12 | 1.234 | 1.212 | 1.551 |

**Realistic competition matters.** A flexible age regression trained locally on
all other people scored 1.114 kb in Belgium and 1.025 kb in Sande. Giving it the
granulocyte measurement improved these to 0.562 and 0.689 kb, beating the full
link in both. The cell measurement carries information, and a regression uses it
well. In Sande the primary disease definition already incorporates short lymphocyte
telomeres. Shared families and the same assays can affect the results. The publications
are distinct, with no attempt to link people across them. Disjoint individuals,
unrelated participants and independent assay errors cannot be assumed.

## What was known before each test

1. [Plasma plan](PLAN.md). Lower circulating telomeric DNA abundance identified
   the DC child in 91 of 108 cross-group comparisons against nine children with
   other marrow disorders. This is a descriptive ordering on two selected groups.
   Bootstrapping children gave 64.8–99.1% for the fraction. A ridge score fitted
   without either child improved from 68 to 89 correctly ordered pairs after adding
   the plasma reading to log age and sex. Only DC had cell length data in that comparison.
2. [Shared departure](SHIFT.md). The two reference fits cut raw error against age
   by 57.9% and 59.8% in the 12 DC children. After removing the average error,
   prediction error **rose** 31.4% and 20.8%. Much of the raw gain was a group shift.
3. [Belgian comparison](BELGIUM.md). The original uncalibrated fresh fit improved
   8.4% over age, with a 95% range of −1.0 to 16.8%, and missed the lab mean by
   −1.125 kb. The frozen fit improved 49.2% [43.7, 53.9]. Only frozen passed the
   measurement test. Neither fit passed the equation test. The worst-corner
   calculation guarantees improvement over the corresponding external age fit
   on these rows for arbitrary changes of up to 0.070 kb (fresh) or 0.393 kb
   (frozen) in each held-site measurement. These conservative radii describe
   sensitivity to numerical changes, not known assay accuracy.
4. [Local calibration](OFFSET.md) followed the Belgian failure. In RUNX1 the
   full link reduced error by 6.6% [−18.1, 31.4] with fresh and −0.04%
   [−37.2, 27.4] with frozen, against equally calibrated age models. Free ridge
   slopes trained in the references and given the same offset scored 0.501 and
   0.597 kb. The locked comparison failed. In 5,000 within-block residual
   assignments including the original, 4 and 10 did as well. An additional exact
   count gives 3,451,712 and 7,263,161 out of 3,344,302,080. In narrower prefix
   groups the matching signal was weaker. A poor absolute prediction can still
   make the right match.
5. [Partial links](BOUNDS.md) came after inspecting full and half weights in
   Belgium, RUNX1 and DC. The first new source was Sande. The preselected
   40–60% range **failed** there. Its worst corner scored 1.044 kb against
   0.876 kb for the strongest age comparison. The equal half rule scored
   0.892 kb. The positive envelope result in Belgium was exploratory.
6. [Whole blood over time](EXPOSURE.md) was tested separately. In 29 participants
   at a second enrollment, age and sex interactions reduced mean squared error by
   3.21% [−16.94, 15.58] over the additive model. An average-change rule was
   stronger. Neither specificity nor forecast criteria passed. Workbook timing
   and a reported decline could not be reconciled. There is no claim about an
   intervention.

## When two measurements belong together

Take adjacent people after a stable sort on age. Compare the sum of squared errors
before and after exchanging their granulocyte readings. In Belgium one person is
left over. Median age gaps were 0.09 and 1 year, with maxima 4.66 and 5 years.
The counts at the top use the equal-reference full rule. The planned Sande
half rule also scored 28/33. All are uncalibrated pair comparisons. A common
constant cancels. Permuting the order of intact rows tied on age can give
203–210 and 22–29 wins respectively. These wins compare assignment, not error
against age alone.

[Exact-age check](TIES.md), added afterward. We scored every within-age pair
and gave each distinct recorded age equal weight. Ages can be rounded and pairs
can overlap. The next table uses differences in kb. For everyone sharing an age,
any function of age alone predicts a zero difference.

| Sample | Recorded ages | People | Same order | Age RMSE | Half RMSE | Full RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Belgium | 27 | 59 | 33/38 | 1.531 | 0.986 | 0.723 |
| Sande | 15 | 36 | 21/28, one tie | 1.178 | 1.000 | 1.191 |

The full rule reduced gap error by 52.8% [40.6, 61.7] in Belgium and −1.1%
[−75.0, 51.2] in Sande. Using half the observed gap instead gave 35.6% [29.0, 43.6]
and 15.1% [−24.8, 38.6]. The ranges resample ages, with the data dependence
limitations above. Exactly 1,749 of 43,486,543,872 Belgian assignments and
536,666 of 31,850,496 Sande assignments were at least as good as the real matches.
These counts preserve index multiplicity. A positive slope changes the size of
the errors while leaving the ordering of assignments unchanged. The enumeration
splits the age groups between two arrays, accumulates partial loss changes and
counts compatible sums by binary search. No assumption of random assignment is
needed to count them.

## A bound with unknown family membership

[Family proof](FAMILIES.md). To estimate differences between people, remove the
mean error. Comparing all unordered pairs yields exactly the same percentage
gain because the squared errors of their differences sum to n times the centered
sum of squares. This involves no fitting of individual evaluation labels.
Let an age-only model use the evaluation labels to fit its best curve in the
specified eight-knot linear spline family. A full link averaging both reference
fits reduced centered error 45.3% [40.3, 49.3] in Belgium and 17.0% [−22.5, 40.8]
in Sande. This analysis came after scoring. It does not control for other inputs.

For Sande, 166 people came from 146 families. The 66 complete rows can contain
at most 20 family members beyond the first in each family. Holding whole families
out of offset calibration, the full equal-reference model's **largest possible**
RMSE over these partitions is 0.866944 kb rounded up. The age spline's minimum
is 0.876212 kb rounded down. That 1.06% edge is below the target of 5%.
Frozen alone could reach 0.919 kb. The proof assumes the rows are paired as
printed. This is a sample bound and says nothing about future screenings.

The Sande worksheet places both lengths beside a shared age, with four missing
granulocyte readings among 70 rows. No identifiers or pedigree are supplied.
The 29 complete rows with unique ages in all 70 gave 13/14 neighbor wins.
Deliberately reversing the within-age ordering of the two assays on complete
rows raised the full rule's centered error from 0.727 to 1.228 kb. Thus the
row-pairing assumption matters. The public records do not establish overlap with
other studies and we use only the supplied row structure.

## What plasma added

For each group, fit each model again after holding out the target person.
Dey et al. measured a different plasma signal and leukocyte length in relative
units. One carrier with missing menstrual status was excluded. The controls'
mutation status was unreported. The DC comparison uses CDTA and lymphocyte
length in kb. These are paired by published study key. Simultaneous collection
is unconfirmed, and the paper notes restricted length range. The three CDTA
gene strata use the first reported gene, including for multi-gene records.

| Group | Complete | Baseline RMSE | Add plasma | Reduction with 95% range |
|---|---:|---:|---:|---:|
| DC | 12 | 1.165 | 1.166 | −0.07% [−46.5, 47.8] |
| [BRCA carriers](https://doi.org/10.18632/oncotarget.23767) | 27 | 0.397 | 0.403 | −1.55% [−19.0, 6.8] |
| Same study controls | 28 | 0.438 | 0.447 | −1.97% [−12.1, 8.7] |

Each model failed the primary criteria. In the tiny DC sample even adding
granulocyte length to the locally estimated model gave 37.1% higher error.
This design cannot distinguish an absent link from an underpowered test.

## Audit notes

Lawal Table S1 contains 44 visits from 40 codes. The primary comparison uses
the latest per code and groups sharing a prefix or identical normalized variant
label, transitively. This yields 19 blocks. Prefix alone yields 25. The paper
reports 23 families and 19 variants. We found 20 printed variant labels, and a
median age of 35.5 years instead of 30 using either visit choice. The proxies may
overgroup or split families. Earlier visits and alternative grouping left the
decision unchanged. The parser neither guesses kinship nor repairs the source.

Percentages are relative RMSE reductions unless marked otherwise. The code
resamples observations, or blocks when specified, and refits the compared
models. The later bounds and pair sensitivity checks condition on the external
fits. Intervals use 4,000 draws except for the separate two-cohort follow-up.
Resampling assumes independent units. Joint preparation results share targets.
Reusing studies, subgroup selection and testing many comparisons limit inference.
The small DC oracle can interpolate some bootstrap samples. We omit undefined
ratios, count valid draws and disallow a pass. No source is treated as prospective.

## Reproduce

Run from the root of the repository or the extracted replay. Python 3.14 on
Linux was used. The first run downloads ten checksum-pinned public article
files and workbooks to a private directory outside the project. The extractor
retains the original publications there. Only aggregates appear in the bundle.
Network access is unnecessary once the cache is filled.

```sh
python3.14 -m venv /tmp/telobench-env
. /tmp/telobench-env/bin/activate
python -m pip install -r studies/telomere/plasma/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_plasma studies.telomere.plasma.test_exposure
cache=$(mktemp -d)
python -m studies.telomere.plasma.verify "$cache" --fetch
python -m studies.telomere.plasma.verify "$cache"
python -m studies.telomere.plasma.package /tmp/TeloBench-plasma.zip
```

[Source versions and checksums](sources.py) · [Replay](replay.py) ·
[Model and bounds](../../../biotwinbench/simulators/telomere_plasma.py) ·
[Output inventory](package.py). The bundled code license does not transfer
rights to the third-party studies. No patient records are needed from the reader.
