# One person, two roles

[Open the offline demo](demo.html) · [Read the primary plan](PLAN.md) · [Inspect the primary results](results.json)

Can two blood draws predict how fast a marker will change years later? Each eligible series has at least four distinct ages. We use the first two to forecast the rate between the last two. The early and late rates share no readings. Training in Italy and testing in the US gives us an outside comparison. Switching their roles tests sensitivity using the same people.

**No biological feature passed the primary test.** A UK telomere association changed US squared error by less than 0.02% after accounting for marker group. A large apparent benefit from the group label on a second scale turns out to be sensitive to the role one participant plays in both evaluations. This study is unranked.

## The primary result

Percent reduction in mean squared error against each separately tuned comparator. Positive values mean lower error. The target is the annual difference in `asinh(fraction / 0.005)`, which accommodates zero readings and reduces the leverage of very large values.

| Added information | Comparator | US test | Paired 95% interval | Italy test |
|---|---|---:|---:|---:|
| First reading and prior rate | Second reading, age and gap | 0.00% | −23.87 to +42.71 | +0.04% |
| Mutation group | History | +0.72% | −29.07 to +29.44 | −4.59% |
| UK association | History | 0.00% | −14.28 to +20.26 | +0.24% |
| UK association | History and group | −0.01% | −1.91 to +2.44 | +0.32% |
| Other markers | History, group and UK association | −0.26% | −17.73 to +9.28 | +1.29% |

The primary US history fit selected a constant. Group identity beat that baseline on 16 of 20 further training partitions. Reassigning the UK association to different groups frequently did as well as the actual assignment (plus-one tail fraction 0.332 for the fourth row). The [full record](results.json) includes all thresholds, simultaneous limits and failures. A 5% improvement alone could not pass. We also required positive uncertainty bounds, a positive reverse result, robustness to eligibility, scale and partition changes, and specificity for the UK comparisons.

## Why the demo changes when you press Both roles

For the exploratory check, use **raw percentage points per year** and compare history with and without group identity. Average predictions from all 21 tuning partitions before computing errors. Try switching from Keep all to Test only to Both roles.

| Omit one US participant | Italy trains, US tests | US trains, Italy tests | Mean of both gains |
|---|---:|---:|---:|
| Keep all | +22.39% | +8.50% | +15.44% |
| From testing only | −1.99% | +8.50% | +3.25% |
| From testing and training | −1.99% | +0.88% | −0.56% |

We selected this person **after** examining the results. The original fit lost in both directions after removal. None of the 20 further partitions repeated a double reversal. Removing people probes sensitivity. It supplies no justification for excluding anyone.

[All 10,395 pairs](cross.json) give a second check. Omit one person in each country from scoring alone and the mean gain stays positive every time (minimum +0.91%). Also omit those same people from training and retune on each surviving set with original fold assignments. The mean gain becomes negative for **181 pairs** (minimum −4.35%). Only one pair made both countries lose at once. These cases overlap heavily. Their frequency describes this sample and cannot estimate the chance of failure in a new study.

Even before removals, the US interval spans −24.26 to +58.69% and the Italian interval spans −1.94 to +17.22%. The UK association changed these pooled predictions' squared error by +0.06% and −3.15% on the improvement scale. Predicting zero change gave lower mean absolute error than the group model in both countries (0.171 versus 0.195 in the US and 0.294 versus 0.328 in Italy, percentage points per year).

## Evidence and limits

- [SardiNIA](https://doi.org/10.1038/s41586-022-04785-z) contributed 304 marker histories in 189 people. [Women's Health Initiative](https://pmc.ncbi.nlm.nih.gov/articles/PMC9128083/) contributed 113 in 55. We used the published tables of repeated variant allele fractions. Each fraction is the share of sequencing reads carrying the marker. The median gap between the two windows across eligible histories was 6.1 years in Italy and 3 years in the US. The final intervals themselves differed in length.
- The [UK association study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12425810/) supplied a summary for each of 14 marker groups from Supplementary Table 1. We used the earlier study mapping and −log(odds ratio)/0.1. This proxy for association with genetically predicted blood telomere length varies only by group. Adding it to indicators can change shrinkage even without adding information. We have no linked individual telomere measurements here.
- The larger early fraction had to be at least 0.5% and below 40%. All four readings had to be recorded for the target. We used only early values and dates in predictors, including summaries of other markers. Authors could detect or recover markers using later samples. Eligibility also depends on follow-up. The source studies are public and familiar from earlier work. This retrospective evaluation applies to selected, known histories. It cannot determine cancer risk, DNA copying fidelity, the effects of changing telomerase activity or the safety of any intervention.
- Each person carries equal weight, shared across their histories. Five training folds keep each person's rows together. Each comparison retunes a constant and linear or quadratic ridge models with six penalty levels using training rows alone. Bootstrap draws resample whole people within each cohort, assuming independent people. The 500 primary draws retune. The 500 exploratory pooled draws refit coefficients at fixed tuning choices. Neither accounts for new sites, assay shifts or all earlier research choices.
- The local plans record the order and scope of analyses. Their hashes check consistency and have no external timestamp. After the [primary analysis](PLAN.md) we examined [measurement scale](SCALE.md), [all 720 shared label alignments](ALIGN.md), [possible blends and independent least squares](WEIGHT.md), [partition sensitivity](REPEAT.md), [averaged predictions](POOL.md) and [all removals](CROSS.md). Only 12 of 720 alignments matched or exceeded the original mean signed-change gain. That label check cannot establish how well the model generalizes to new people.

## Reproduce

From the project root or the extracted replay kit, use Python 3.14. The demo has no external assets. The first check reads only bundled files and checks plan digests, cross-calculations, removal counts and the rendered demo. For a full computation use the last command. It fetches three public supplements and verifies the file hashes in the [source reader](../somatic/sources.py). Choose a private local directory outside the project. Leave out `--download` for a populated cache. The code license applies separately from the source publications.

```sh
umask 077
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r studies/telomere/bridge/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_bridge
python -m studies.telomere.bridge.replay
python -m studies.telomere.bridge.replay "$HOME/.cache/telobench-bridge" --download
```

The full run takes several minutes. It checks all seven aggregate reports without writing participant rows or changing the official scores.
