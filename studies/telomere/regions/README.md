# Does the order carry over?

[Try the offline comparison](demo.html) · [Simulator code](../../../biotwinbench/simulators/telomere_regions.py) · [Earlier wrong sample test](../tracking/FINDINGS.md)

**One tissue can help predict a reading in another. We found no convincing advantage for the simulator over a simple rule.** The earlier wrong sample test showed that even a different person's reading could look useful when the lab batch matched. Here we compare two people within the same batch in each tissue. A constant batch offset on the log scale cancels when we subtract their readings.

The question in the demo is deliberately simple. If one person has the higher telomere reading in one tissue, who has the higher reading in a second tissue? This was a follow-up analysis after seeing the squared errors. The original tests below remain the basis for judging the model.

## Predicting the order

Each cell from Baseline through Joint ridge shows the percentage of correct orderings. The last column gives the paired difference in **percentage points** and its 95% bootstrap range.

| Population | People | Pairs | Baseline | Copy order | Linked | Fitted slope | Joint ridge | Linked minus baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GTEx, 15 tissues | 640 | 1,891 | 57.9 | 57.8 | 60.4 | 60.6 | 59.3 | +2.4 [−0.1, 5.0] |
| Same age decade and sex, GTEx subset | 275 | 291 | 53.4 | 50.9 | 55.0 | 55.0 | 52.3 | +1.6 [−6.0, 9.0] |
| Blood and cheek, FGDS | 68 | 127 | 54.7 | 70.9 | 69.7 | 68.5 | 68.9 | +15.0 [6.1, 27.2] |
| Plate-adjusted, same FGDS people | 68 | 127 | 54.3 | 70.9 | 68.9 | 69.7 | 69.3 | +14.6 [6.4, 25.7] |

The baseline predicts the difference from age band, sex and circumstances of death in GTEx, or age and reported gender in FGDS. Copy order simply follows the observed tissue. Linked adds a fraction of the other tissue's standardized residual difference to the baseline. The fraction comes from correlations across organs in GTEx training donors. The fitted slope instead estimates the fraction directly from training pairs. Joint ridge refits a linear regression on the demographics and observed tissue difference.

In GTEx the linked model trailed the fitted slope by 0.26 points [−0.99, 0.45]. In FGDS it trailed copying the order by 1.18 points [−13.41, 9.06]. Neither comparison establishes superiority or equivalence. The lower raw agreement in the matched GTEx subset is suggestive. The difference between the full sample and this subset was 6.9 points [−2.2, 16.6]. We cannot say that demographics explain it.

Both prediction directions count equally. Ties count half. Each pair gets one vote, divided over all its tissue combinations. The 1,891 GTEx pairs share donors and cover 2,172 combinations. Predictions exclude both donors' entire folds from every calibration and fit. For FGDS we transfer a coefficient of 0.147 from the original GTEx training split, recalibrating the scales and demographic effects in all other assay groups. FGDS uses one assay group for both tissues. GTEx requires two distinct containers. These are different designs.

[Order analysis plan](ORDER.md) · [Full paired results](order.json) · [Subset plan](SUBSETS.md) · [Independent raw count calculation](audit.py)

## What happened on the earlier tests?

Positive gains below mean a reduction in mean squared error relative to the named control. The ranges are paired 95% bootstrap intervals.

1. **Does the organ matter?** We fit a shared donor signal plus an additional correlation for paired sites in skin, colon, esophagus and brain. Training used 484 GTEx donors and testing drew from 465 others. Comparing two regional differences within the same donor largely removes the donor-wide signal. All four samples had to use distinct containers. On 125 contrasts from 72 donors the regional model improved over predicting zero difference by 1.50% [−2.56, 5.26]. Omitting colon gave −0.03%. The sign-flip tail fraction was 0.110. The anatomy check failed. [Plan](PLAN.md) · [Results](results.json)
2. **Can we fill in a missing reading?** On 594 hidden readings in 190 donors, regional predictions improved over separate linear and quadratic ridge fits by 8.05% [1.44, 15.04] and 9.45% [2.31, 16.96]. Against a pooled two-slope fit the gain was 1.10% [−0.24, 2.63]. Against the same model with equal correlations for all tissues it was just 0.20% [−2.05, 2.69]. We could not separate a specific benefit of anatomy from the benefit of pooling.
3. **Do the other tissues help on nine additional targets?** A shared donor estimate with tissue-specific weights and heavy-tailed noise reduced error over demographic and container calibration by 3.91% [−1.08, 8.71] across 479 hidden readings in 267 people. Five of nine targets improved. Omitting aorta gave 2.52%. Replacing every source with another donor's reading from the same container gave a 4.11% [−2.03, 9.96] advantage to correct matches in the eligible subset. The heavy-tailed version did worse than the Gaussian version by 1.84% [0.23, 3.71]. A flexible quadratic comparator was unstable with only ten aorta training donors. [Follow-up plan](RESERVE.md) · [Regularization change after a failed fit and before scoring](CALIBRATION.md) · [Results](reserve.json)
4. **Does the signal survive comparing people within a batch?** In the fixed GTEx test split, adding the linked signal to the demographic prediction reduced error by 4.98% [−0.97, 10.22] on 456 pairs. The sign-flip tail fraction for 107 nonoverlapping pairs was 0.218. In FGDS, adding the signal reduced error by 12.3% [6.1, 18.3], but the fitted slope had lower error. The joint criterion failed. [Plan](CONTAINERS.md) · [Results](containers.json)
5. **Does using every eligible pair help?** With five-fold cross-fitting across the entire GTEx sample, gain over demographics was 2.75% [−0.65, 5.95] or [−0.88, 7.14] when resampling containers. Disjoint pairs showed positive residual association under two pair selection orders (tail fractions 0.00075 and 0.00435). Association alone does not establish a reduction in forecast error. The matched subset gave −0.49% [−6.86, 5.47]. This sensitivity analysis reuses the original donors. [Plan](CROSSFIT.md) · [Results](crossfit.json)

## Limits and sources

The [GTEx study](https://doi.org/10.1126/science.aaz6876) already reported correlations across tissues. We used log relative telomere signal from the [public measurement and v8 phenotype files](../tissues/sources.py). The [Female Growth and Development Study](https://doi.org/10.3389/fgene.2021.728603) has [public sample measurements](https://doi.org/10.6084/m9.figshare.13872683.v2). We used log relative T/S readings from wave seven and only pairs from different families within an assay group. Two of 70 people lacked a comparison. The authors supplied the plate adjustments, which may use information across held-out groups.

These are previously studied observations. The sequence of hashed plans documents decisions locally. It is exploratory and has no external preregistration. We use 10,000 bootstrap draws holding predictions fixed. The table resamples GTEx donors or the 15 FGDS assay groups. The JSON also reports GTEx container resampling. Neither scheme captures every dependence or training uncertainty. There is no correction for multiple comparisons. Shared handling, tissue composition and selection can affect readings even after a common offset cancels.

The studies test simultaneous measurements. They cannot establish an aging rate, a causal link between organs, telomerase activity, polymerase fidelity or cancer risk. Official ranks are unchanged.

## Replay

From the repository root or the extracted replay folder, use a fresh Python environment. Keep downloaded research data private and outside version control. Use the original files under their source terms. File digests are pinned in the loaders. Open the HTML directly for an offline view.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
data="$(mktemp -d)"
python -m pip install 'numpy>=1.26'
python -m unittest tests.test_telo_regions
python -m studies.telomere.regions.evaluate "$data" --download --check
python -m studies.telomere.regions.reserve "$data" --check
python -m studies.telomere.regions.crossfit "$data" --check
python -m studies.telomere.regions.audit "$data" --check
python -m studies.telomere.regions.demo --check
```

For the additional FGDS file and both studies' order predictions, continue in the same shell. The containers step verifies the transfer coefficient used by the order calculation. Drop both download flags when running from a populated data directory.

```sh
python -m pip install pandas pyreadstat==1.3.9
python -m studies.telomere.tracking.batch "$data" --download --check
python -m studies.telomere.regions.containers "$data" --check
python -m studies.telomere.regions.order "$data" --check
```
