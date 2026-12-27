# Which end loses its signal?

[Compare the chromosome predictions](demo.html) · [First plan](PLAN.md) · [Exploratory checks](ROBUST.md) · [Chart audit](AUDIT.md)

**The most informative result is a contrast between two assays.** In BJ human fibroblasts, the shorter end of a chromosome in one publication matched the higher frequency of missing fluorescence in another on 14 of 17 chromosomes. Swapping in lengths from MRC5 cells scored 7 of 17 with half credit for ties. Our primary test of the strength of a later DNA damage response failed in both directions.

This is an unranked retrospective TeloBench study of chromosome ends in cultured human cells. Two publications on BJ do not constitute independent donors. A signal can fall below detection while DNA remains. Neither assay establishes a copying mistake, individual aging rate, cancer risk or safety of an intervention. The authors already knew that short telomeres were associated with these signals. The contribution here is a comparison of predictions, including the wrong cell strain, measurement error and refitted alternatives.

## Primary result

We used the p and q arms of chromosomes 1–12 and 16–20, matching the earlier replication timing panel. Each fit holds out both arms of the test chromosome in the source. Neither destination outcome enters calibration. All 34 arm lengths are available as input for scaling within each cell strain. [Meier et al., Figs. 2E–F and 3A–B](https://pmc.ncbi.nlm.nih.gov/articles/PMC1888678/) provide the pre-senescence Q-FISH lengths and the later peak γH2AX enrichment near each chromosome end. The experiments sampled populations of cells at different stages. They did not follow the same individual cell over time.

| Mean squared error in the later signal | Predict BJ | Predict MRC5 |
|---|---:|---:|
| Source mean | .922 | **.396** |
| Refitted five-feature control | .929 | .486 |
| Add the destination strain’s length | .890 | .561 |
| Substitute the source strain’s length | .930 | .562 |
| Relative length alone | **.864** | .471 |
| Bounded alternative, exploratory | .866 | .511 |

The control uses arm side, arm and chromosome sizes, pooled relative length from [Wise et al., Table 2](https://doi.org/10.1371/journal.pone.0006013), and mean rank from two maps of replication timing in [Arnoult et al., Figs. 1E and 4B](https://doi.org/10.1371/journal.pgen.1000920). The linked simulator adds a relative length measurement to the refit. The bounded alternative turns length into a hypothetical probability of being in a short tail under equal normal spread. Its spread was assumed. No within-end distribution was fitted. The model code is in [telomere_damage.py](../../../biotwinbench/simulators/telomere_damage.py).

* **BJ** gained 4.11% over the control (paired 95% range +1.19% to +7.61%). Two of 999 whole-chromosome shuffles at inference did as well. The gain fell below the planned 5%, and deleting one chromosome and refitting could reverse it. The worst gain was −0.52%.
* **MRC5** lost 15.47% (−59.50% to +7.65%). Of 999 shuffles, 318 did as well. A smaller response range made extrapolation difficult. Halving each linked prediction’s departure from the training mean lowered MSE to .421. The mean alone still won.
* Against the wrong strain’s length, gains were +4.23% (+0.28% to +8.23%) and +0.07% (−45.65% to +30.68%). Adding timing to the length model saved 0.50% and 0.82%, both unresolved. The fitted model got the stronger end right on 10 BJ chromosomes with one tie and 13 MRC5 chromosomes without ties. Choosing an end and estimating the size of the signal are different predictions.
* Accounting for the other strain’s signal and fitting on the remaining destination chromosomes gave a length gain of +32.09% in BJ and −4.31% in MRC5. Directly predicting differences between strains improved on a constant difference by 5.60% (−7.51% to +14.48%). These within-panel checks cannot demonstrate transfer.

## Separate BJ measurements

We revisited [Zou et al., Fig. 1B](https://pmc.ncbi.nlm.nih.gov/articles/PMC491830/). This figure was used in earlier timing work. We did not have a new blinded sample. For each chromosome the descriptive rule predicts that the end with less telomeric fluorescence in Meier will more often show no detectable telomeric fluorescence in Zou. The studies used related measurement technology. The association could reflect shared detection limits.

| Predict the higher signal-free rate | Points out of 17 |
|---|---:|
| Shorter end by BJ measurement | 14 |
| Ridge fit using the five control variables | 10 |
| Shorter end by MRC5 measurement | 7 |
| Shorter end by pooled external measurement | 7 |
| Later end by replication timing | 7 |

A tie in a prediction or outcome scores half. The paired 95% range for the BJ rule's advantage in fraction correct over MRC5 was +0.18 to +0.65. Against regression it was −0.06 to +0.53. The counts are exploratory, examined after the primary tests. This is a small set of homologous positions, with no multiplicity correction. The comparison cannot establish a general advantage over statistical learning.

For the **size** of the signal-free rate, we scored log(1 + rate per 100 metaphases) using refits that each held out a chromosome. Adding BJ length to the control reduced MSE by 23.40% (+7.01% to +39.67% with predictions fixed). Only one of 999 shuffled refits did as well. The gain stayed positive after any one chromosome was removed, ranging from 19.48% to 30.51%. However, the 2,000-resample range including training refits widened to −3.07% to +43.93%. The combined model scored .637 MSE. Ordinary regression using length alone achieved .575. Adding the damage signal to the combined model saved 3.33%, falling to −1.09% after removing chromosome 6. The matched advantage of BJ length over MRC5 length in this rate model also reversed from +20.89% to −1.35% without chromosome 6.

In the reverse comparison, adding the BJ signal-free rate to the five controls and mean length saved 6.12% on BJ damage (−10.85% to +20.78%) and 0.19% on MRC5 damage (−5.47% to +5.68%). Removing chromosome 6 reversed both. The papers do not supply a common time axis. Zou Fig. 2B illustrates co-localization at five selected ends, about 26.4% on 6p, 9.4% on 17q, 7.5% on 9q, 0.7% on 7q and 0.5% on 17p. The one complete pair agrees with a stronger signal on 17q. Selection for the experiment precludes treating this as independent confirmation.

## Measurement uncertainty

The source figures are small. [The recorded bar heights](heights.json) follow p then q within chromosome, excluding error whiskers. They are approximate manual readings assisted by grayscale profiles, recorded before fitting. For BJ and MRC5 respectively we used zero lines near rows 107 and 410 in Fig. 3 and rows 446 and 445 in Fig. 2. The BJ display converts at approximately 14.1 pixels per kb. The model scales lengths within strain. Both signal panels use 12.8 pixels per log₂ unit. The order of the two Arnoult maps is manually transcribed in [sources.py](sources.py). These steps require human inspection for a fully independent audit.

An automated threshold reading still gave +3.96% and −12.26% in the primary transfer, and 15 versus 7.5 points for BJ versus MRC5 in the separate BJ plot. Thirty-two of 34 reconstructed positions in each strain were within three pixels of a dark mark on the authors’ scatter plot. This is a coarse check because axes, guide lines or other points can be close, and those plots have more arms. For the small co-localization chart we required 85% of each bar width to be dark so that whiskers and text were excluded.

We enumerated all possible p/q choices for integer errors up to two pixels per length bar, allowing any of three independent brightness thresholds per chromosome for the Zou chart. The BJ lead over MRC5 spans **3 to 11.5 points**. This bound is conditional on that error budget and correct labels. It excludes unknown laboratory bias, passage differences and sampling variation. The separate random perturbation test of all four Meier charts kept the original direction of each primary result in the middle 95% of 1,000 draws.

Gains are 100 × (1 − model MSE / reference MSE). Unless noted, ranges use 10,000 paired resamples of whole chromosomes at fixed predictions. No range represents variability across people. The local plans record choices without an external timestamp. For every comparison see [primary results](results.json), [robustness](robust.json) and [audit](audit.json).

## Replay

From the project or extracted archive root, use a fresh Python 3.14 environment. The aggregate [profiles](profiles.json) suffice for offline replay after dependency installation.

```sh
python -m pip install -r studies/telomere/damage/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_telo_damage
python -m studies.telomere.damage.evaluate
python -m studies.telomere.damage.robust
python -m studies.telomere.damage.audit
python -m studies.telomere.damage.view
```

To verify the original public figures, the extracted Zou data and Wise measurements, run the following. Only the first command contacts the source servers. No source images are redistributed. The hand-read heights and timing order remain inputs.

```sh
cache=$(mktemp -d)
python -m studies.telomere.damage.evaluate "$cache" --download
python -m studies.telomere.damage.robust "$cache"
python -m studies.telomere.damage.audit "$cache"
```
