# TeloBench · what can a telomere measurement predict?

These unranked studies test three different claims. Can one assay predict another in the same sample? Does the signal travel to a different study? Can it forecast a later outcome beyond ordinary measurements? The strongest tumor results concern the first two questions. No study here demonstrates that changing telomerase activity is safe or that DNA copying fidelity explains cancer risk.

## Research demos and replays

[What did the twin add?](readout/demo.html) In 100 Swedish families the real twin beat most substitutes. Fitting the two personal readings separately did better than the original twin rule. The [replay](readout/README.md) also tests assay calibration across 17 cohorts and on the same 20 men measured both ways.

[Which blood tests help forecast survival?](cardiorenal/demo.html) Adding three heart and kidney markers reduced ten-year Brier error by 4.64% and 4.65% in two later U.S. surveys. The heart × kidney term and blood telomere length added no clear gain. A separate Austrian ranking check lacks follow-up times. [Read the analysis and replay it](cardiorenal/README.md) or [inspect the failed marrow response forecast](marrow/README.md).

[What can the first blood draw tell us?](turnover/demo.html) Adding the other cell type’s starting telomere length cut five-year forecast error by 10.8% compared with using one starting length in nine people. Family resampling includes losses. In a separate study the two cell changes tracked together, but both measurements required follow-up. [Three studies, competing explanations and replay](turnover/README.md).

[Whose blood sample is it?](plasma/demo.html) In 207 of 245 Belgian pairs and 28 of 33 pairs with telomere disorders, exchanging the granulocyte readings made lymphocyte predictions worse. Using the full difference in cell lengths helped in Belgium but slightly hurt among patients of the same recorded age. A local regression beat the calibrated full link in both studies. [Evidence, family bounds and standalone replay](plasma/README.md)

[Can age explain the gap?](relay/demo.html) Across 42 sibling pairs, a donor–recipient adjustment lowered held-out blood measurement error by at least 2.32% against a refitted age line for every assignment of the published ages. In 30 other pairs, a regression that learned the group difference scored better. The test of which cord blood unit took over failed. [Evidence and standalone replay](relay/README.md) · [How to test separate charts without linking individuals](relay/PROOF.md)

[Does the blood measurement help?](continuity/demo.html) Adding blood telomere length reduced three-year dementia forecast error by 16.7% in 25 people with related diagnoses at the same site. Five events drove the comparison. The gain over a simpler baseline was uncertain, and a UK study reported the opposite association. A separate forecast across five studies tests how much a second reading helps after accounting for measurement noise. [Evidence and standalone replay](continuity/README.md)

[Three tied at 6/6](clocklink/demo.html) Two surface markers picked after seeing the outcomes tied a telomerase rule in six selected donor pairs. The activity rule held up better with fewer training donors, but the totals include growth before the assay. In a separate future-growth test, the gain fell from 20.3% to an uncertain 1.5% after accounting for growth history. [Paired tests](reserve/CLONE_RESULTS.md) · [Cross-cohort forecasts and replay](clocklink/README.md)

[Does early length predict later growth?](reserve/README.md) A length-dependent growth limit cut error by 62.1% and 16.9% locally. Adding previous doublings reversed the first gain. Adding donor age reversed the second. [Test a historical slope across tissues](reserve/HISTORICAL.md)

[Eight pairs changed the story](heldpanel/demo.html) Telomeric DNA and telomerase activity together reduced probability error by 27.6% and 29.8% against the two single inputs in 943 cell lines. In a separate 26-tumor study, all eight additional correctly ranked pairs came from comparing different tumor subtypes. [Test rules, controls and replay](heldpanel/README.md)

[What happens later?](gaptrf/README.md) The first interval of telomere change failed to improve a forecast of the third in 34 cell lines. A [six-month study](weightlink/README.md) also failed both forecast comparisons. In a [separate microscopy study](apbtransfer/README.md) the two-measurement model ranked tumors well but predicted far too few positive results.

[When does early growth help?](mitolink/demo.html) Relative growth helped on average in two fibroblast studies. A stronger baseline made both gains uncertain, and the frozen model lost in a further fibroblast study. In four bone-marrow cell lines every blend of the two source models lost to an equally blended model without growth. [Transfer tests, uncertainty and offline replay](mitolink/README.md)

[Which count explains telomere loss?](mitotic/demo.html) A model counting passages had lower average error than one given later population doublings in three local fits. Forecasting growth from early readings helped in the development study but failed to replicate in two others. [Physical measurements, methylation checks and replay](mitotic/README.md)

[When two errors cancel](hayflick/demo.html) Only the test supplied with later division counts passed. The US test missed because one comparison tied. Improving the Korean growth forecast exposed an error in the assumed loss per division. [Correction and controls](hayflick/README.md)

[What counts cell divisions — and where an epigenetic proxy reverses](gate/demo.html) A locked three-laboratory test on the 140-CpG `DNAmTL` clock failed because `DNAmTL` rose with divisions in `GSE268145` primary cells (ranking the true `hTERT` gate 6th of 6) and rebounded at replicative senescence in `GSE227160`. On the same Sturm trajectories, physical `log(T/S)` and `PCDNAmTL` followed a Hayflick-decelerated, telomerase-gated division counter, cutting prospective error by 40.3% and 51.2% against 7-feature ridge. [Three-lab audit, Hayflick diagnostics and replay](gate/README.md)

[Did pre-flight telomerase improve the recovery forecast?](flight/demo.html) In 11 astronauts with complete R+180 follow-up, adding two pre-flight telomerase activity readings raised held-out log squared error by 3.91%. Repeating each person’s pre-flight average beat every fitted regression, and even an oracle linear weight on activity could cut error by at most 3.02%. [Anchored offsets, hindsight bound and replay](flight/README.md)

[Does the signal travel?](culture/demo.html) A locally calibrated mutation pattern cut squared error by 22.9% and 33.6% across two leukemia cohorts. Neither German lymphoma nor cultured B cells showed a reliable benefit. A locally learned link gave similar results in the leukemia samples. [Four groups, controls and replay](culture/README.md)

[One person, two roles](bridge/demo.html) A blood forecasting result survived all 10,395 paired removals from testing alone. In 181 cases the average gain disappeared when we also refit without the same two people. A telomere proxy showed no reliable benefit. [Methods and replay](bridge/README.md)

[Which sample has more telomeric DNA?](pairs/demo.html) A mutation signature picked the higher reading in 24 of 32 UK pairs and 15 of 16 Spanish pairs. Even with hindsight, an adversarial choice of eligible pairs could erase the result only in the UK. [Matching rules and replay](pairs/README.md)

[Can a forecast win after the visits are shuffled?](series/demo.html) A simple reversal rule still beat a timing and demographics model in all 199 shuffles in each of two cohorts, averaged across measures. It showed no clear advantage over a regression using three previous readings. [Offline checker and replay](series/README.md)

[Can ten local samples rescue a model trained abroad?](renew/demo.html) A B-cell mutation pattern cut average log-content squared error by 39% and 43% after recalibration in two leukemia cohorts. Local training became competitive, and a different lymphoma exposed the limits. [Study and replay](renew/README.md)

[Two surgeries and two telomere tests](advance/demo.html) In 64 glioma cases, a rule using only tumor type and two tissue markers must miss at least 31 later test pairs, even with hindsight. The joint transition did not clearly beat separate models. [Methods and replay](advance/README.md)

[Can a B-cell mutation pattern help estimate telomere content?](clone/demo.html) A weight learned in Spain reduced UK leukemia sample error by 22.7% after local refitting. The reverse gain was 33.8%. Freezing the whole model increased UK error. [Methods and replay](clone/README.md)

[Can the tip predict changes along the arm?](breaks/demo.html) In 20 brain tumors local telomere lengths raised error by 2.94%. Even choosing the best five correction weights with all answers visible could remove only 1.18% of error from the fixed baseline. [Public tables and replay](breaks/README.md)

[Does seeing a pattern twice predict extra DNA?](repeat/demo.html) Across 25 samples the labelled copies averaged 988 extra base pairs on another reader. Spacing cut squared error by 3.70% over regression but raised it by 6.20% when training and testing also used separate chromosomes. [Evidence and replay](repeat/README.md)

[Does it matter which parent is older?](paternal/demo.html) A mean difference survived missing family pairings. The age forecast failed, and the best constant gap could remove only 0.0635% of squared error on 2,365 outside chromosome ends. [Evidence and replay](paternal/README.md)

[Could seven stress markers help?](oxidation/demo.html) In 464 children the new link increased forecast error by 0.04%. Even with the answers visible, a broad family of decreasing corrections could remove only 0.86% of error when each extreme had to contain at least 24 children. [Two calculations and a full replay](oxidation/README.md)

[Which copy has more short readings?](tails/demo.html) One rule got 34 of 35 chromosome ends right in a single reference genome. Across 21 other samples it reached 60.9%. The simulated curve failed to beat a regression on the same readings. [Depth check, refits and offline replay](tails/README.md)

[Which end loses its signal?](damage/demo.html) In two publications on BJ cells, the shorter telomere picked the end with more missing readings on 14 of 17 chromosomes. A different strain scored 7 with ties. The primary damage forecast failed. [Two-strain study, chart uncertainty and replay](damage/README.md)

[Does a second signal help?](checkpoint/demo.html) Adding hTERT RNA raised error in 24 paired leukemia cases. In six lymphoma cases the enzyme activity result was a near tie. A separate later proliferation test gave the telomere and DNA copying interaction zero extra weight. [Direct follow-up, uncertainty and replay](checkpoint/README.md)

[What carries over to a second biopsy?](interval/demo.html) Chromosome location reduced later RNA forecast error by 0.60% and 0.76% in an exploratory telomere panel. The original five-gene test failed and other genes also benefited. [Matched studies, controls and replay](interval/README.md)

[Six hidden RNA readings](panels/demo.html) Giving genes on the same chromosome arm extra weight cut reconstruction error by 3.1% to 9.7% across four tumor groups. Against a stronger control, gains narrowed to 1.6% to 4.7% in three further colorectal studies. A separate three-year outcome forecast got worse. [Comparisons, limitations and replay](panels/README.md)

[One missing count can flip the result](registry/demo.html) Across 669 people with lung disease, the blood telomere group beat a diagnosis-only rule for every table consistent with the selected counts. Adding it to a model that knew the diagnosis could help or hurt. [Counting proof, scan comparisons and offline scorer](registry/README.md)

[Whose tumor matters?](fusions/demo.html) In 1,604 matched tumor and blood samples, a tumor measurement helped predict a telomere fusion signal in blood. On the US side, replacing the extra prediction with other people’s average worked just as well. The separate 95-tumor assay test missed its standard. [Holdouts, peer comparisons and replay](fusions/README.md)

[What happened in year two?](landmark/demo.html) At least three telomere readings fell during the second year if nine or more people returned, even though the study reported that all final readings exceeded baseline. A separate third-visit forecast uses 303 adults with linked visits. [Proof, forecast tests and replay](landmark/README.md)

[How far can one blood test go?](triangulation/demo.html) A second assay cut error by 33% and 40% in two Brazilian groups. Only one passed the sample-swap test. In a separate comparison, six labs agreed on the order of two DNA samples and three saw the reverse. [Calibration limits, offline checker and replay](triangulation/README.md)

[Whose blood counts?](response/demo.html) A 39% reduction in antibody forecast error survived replacing each person’s blood RNA with averages from other people. A different signal ranked first of 346 in nine flu studies and last after switching vaccines and assay. [The sample exchange, timing tests and replay](response/README.md)

[One chart, two possible answers](transcript/demo.html) All 23 older entries in a blood RNA sequencing panel came from reprogrammed cells. The same scatter and pooled correlation can support opposite conclusions after accounting for cell source. A separate age contrast in skin cells survived the checks. [Source audit, prediction tests and replay](transcript/README.md)

[128,800 readings, 14 people](holdout/demo.html) A fresh tree model scored 0.871 median R² even after shuffling the answers among familiar people. On unseen people with real outcomes it scored −0.302. [Recheck the archive and try invented outcomes](holdout/README.md)

[When two clocks disagree](clocks/demo.html) A correction learned in the US improved a telomere estimate in another US survey. Even the best rescaling after seeing the Swedish answers could cut later error by just 0.15%. [Transfer, mortality and functional forecasts](clocks/README.md)

[Which twin stays ahead?](forward/demo.html) A second blood reading from the same family helped a regression even when the two readings were swapped. In 62 pairs with comparable follow-up ages, only 32 kept their earlier telomere order. [Seven-year forecasts and independent count check](forward/README.md)

[The fifth measurement](anchor/demo.html) A correction reduced squared error by 45.8% while leaving every between-person difference unchanged. The proposed cell links ranked 13th of 15 in the separate study. [Exact audit, external tests and replay](anchor/README.md)

[One prediction, two explanations](profiles/demo.html) A model trained on 356 adult blood samples recovered hidden telomere differences in 30 transplant pairs. Two explanations gave identical predictions, and ordinary regression edged out the model. [Transfer results, proof and fifth cell check](profiles/README.md)

[Two assays, seven reversals](redistribution/demo.html) On 20 recorded pairs, even the best fixed order-preserving conversion from qPCR to Southern blot could beat the mean change by only 3.02%. A shared adjustment changed the answer. [Exact proof, offline checker and failed age forecast](redistribution/README.md)

[One model, three verdicts](attrition/demo.html) A fitted telomere forecast cut squared error by 55% against a shared rate in one optical study. Moving halfway toward the group average beat it. Sequencing reversed that comparison. Neither replication timing map reliably improved forecasts. [Study, controls and replay](attrition/README.md)

[Which end copies first?](timing/demo.html) Two earlier telomere maps agreed with the test map in all 12 chromosomes with a clear ordering. Five pairs were tied. The timing maps did little to predict age associations in blood. [Refits and replay](timing/README.md)

[What did the model learn?](chromatin/demo.html) Near the telomere boundary, adjacent DNA letters predicted chemical labels from another instrument. The gain disappeared inside intact repeats in all three regions. Matched site counts and clustering helped rule out a simple loss of precision. [The failed prediction, follow-up tests and replay](chromatin/README.md)

[Which copy is longer?](boundary/demo.html) Across 865 paired chromosome ends in 65 samples, two assays agreed on direction about two thirds of the time. A calibrated rule beat equal copies, but the advantage over the genome assembly was uncertain. [Refits, coverage and transfer](boundary/README.md)

[Why do short telomeres cluster?](concordance/demo.html) In 247 people with aplastic anaemia, 25 had very short readings in at least three immune cell types. Independent readings would predict 2.25. A common influence explained the count about as well as the detailed simulator. [Label sensitivity, reassignment tests and replay](concordance/README.md)

[The missing follow-up](donor/demo.html) tests donor telomere forecasts at three other transplant centers. At one year the forecast loses under every completion of missing counts. A two-year relapse-free survival advantage depends on what the comparison knows about the new donor mix. [Method, uncertainty and replay](donor/README.md)

[A link or a shift?](divisions/demo.html) Across 483 people with chronic lymphocytic leukemia, we tested whether telomere protection and DNA copying RNA signals help forecast later events. In the German test group, nearly all the apparent advantage survived removal of the individual interaction. [Study, algebra and replay](divisions/README.md)

[20 splits. One study.](rearrangement/demo.html) An interaction between tumor telomeric content and substitution burden improved survival ordering in 20 reshuffles of 87 people with leukemia. It helped in only 3 of 14 other cancer groups. [Study, controls and replay](rearrangement/README.md)

[What did the two signals add?](respiratory/demo.html) A blood RNA model beat age and sex in two pulmonary fibrosis cohorts. Testing the interaction between telomere protection and DNA copying against the same inputs entered separately reduced error by less than 1% in each. [Study, lung and longitudinal checks, and replay](respiratory/README.md)

[Can a better forecast still lose to zero?](polarity/demo.html) Adding a blood telomere estimate cut lung adenocarcinoma prediction error by 25% on 105 new variants. The combined forecast still had 53% more error than predicting no association. [Two cancer types, external test in Taiwan and replay](polarity/README.md)

[Blood telomeres and lung fibrosis](fibrosis/demo.html) compares clinical diagnoses with health records. Adding blood associations reduced clinical error by 43% across the first 126 variants. On 119 new variants the reduction was an uncertain 12%. [New locations, direction test and replay](fibrosis/README.md)

[One diagnosis carries the result](carriers/demo.html) compares recorded diagnoses among 341 rare TERT variant carriers in the US and UK. Population telomere associations failed the transfer test. Pulmonary fibrosis explained 90–95% of an exploratory model’s gains over local control rates. [Study and replay](carriers/README.md)

[One mismatch, half the error](genetics/demo.html) compares UK and US telomere associations. The two sequencing studies agreed on direction at 116 of 117 selected sites. The exception near DOC2B drove 55% of one model’s error and ranked among the four largest discrepancies across all three US groups in an exploratory check. The warning rule fell short of the full standard. [Study and replay](genetics/README.md)

[Which copy is longer?](matched/demo.html) tests two studies against a third on one reference cell line. The longer parental copy agreed at 26 of 28 chromosome ends. Adding a personal correction hurt in tissue pairs from 20 people. [Methods, alternatives and replay](matched/README.md).

[What starting length misses](kinetics/demo.html) tests the largest difference a shared length rule can explain across chromosome ends. The observed difference exceeded it in one cell series. Earlier measurements failed to predict which ends would diverge. [Forecasts, repeat measurements and replay](kinetics/README.md).

[The family signal](followthrough/demo.html) moves one maternal telomere coefficient between 453 mother and newborn pairs and 71 US trios. A refitted regression was competitive. The separate mitochondrial link failed to transfer consistently. [Read the reference crossover, calibration failure and replay](followthrough/README.md).

[The missing blood reading](hematology/demo.html) tests four cell populations in 720 complete blood samples. Calibrating on 24 separate samples helped after a change in preparation. Ordinary regression with the same readings was competitive. [Cell links, earlier failures and replay](hematology/README.md).

[Same person, different signal](replicate/demo.html) tests how a prediction changes when the same person’s blood is measured another way. Switching to exome sequencing reversed the gain in both groups. [Matched comparisons, tissue model and replay](replicate/README.md).

[Where do the repeats turn up?](terra/demo.html) tests tumor DNA against RNA and two teams’ junction calls. A separate test on 284 cell lines found a ranking signal for new chromosome ends. The ranking gain did not carry over to 80 separate lung tumors. [Full results and replay](terra/README.md).

[Which signals travel?](crossing/demo.html) tests five-year survival in Costa Rica and the US. Routine blood tests helped in the main comparison. Telomere length added little. [Cross-country refits and survey checks](crossing/README.md).

[Does the match matter?](contrast/demo.html) tests paired telomere measurements across 18 projects and 12 additional cancer types. [Tissue mixture, survival results and replay](contrast/README.md).

[What changes in the next blood sample?](somatic/demo.html) tests a UK telomere association against later measurements in the US and Italy. [Cross-study forecasts, a sixth visit and replay](somatic/README.md).

[Can a neighboring tissue fill the gap?](adjacent/demo.html) masks tumor RNA across four test datasets and checks later events in Singapore. [Refitted controls, failures and replay](adjacent/README.md).

[Which liver sample helps?](liver/demo.html) tests a Korean survival association against US clinical records and a rule from lung tissue. [Whole-batch holdouts, assay controls and replay](liver/README.md).

[Good ranking, wrong odds](external/demo.html) freezes a childhood tumor model and tests it on two additional cancers. [Repeat patterns, calibration and replay](external/README.md).

[Can a blood finding travel to the lung?](lung/demo.html) tests a US blood estimate against later outcomes after Dutch lung biopsies. [Refitted alternatives, uncertainty and replay](lung/README.md).

[One signal, two childhood cancers](assay_transfer/demo.html) tests whether a tumor measurement predicts a second assay across cancer types. [Two-way transfer, simpler rules and the microscopy check](assay_transfer/README.md).

[Does telomerase help forecast cancer progression?](progression/demo.html) checks the enzyme estimate on three cell panels and tests it against timed human outcomes. [Failure cases and replay](progression/README.md).

[Can a tumor marker predict what happens next?](clinical/demo.html) tests a second assay and five-year outcomes in neuroblastoma. [Results, data overlap and replay](clinical/README.md).

[Do telomere patterns travel?](incidence/demo.html) compares published associations across four biobanks with whole disease categories held out. [Controls, replication and the failed cancer test](incidence/README.md).

[Do the same cancers stand out?](populations/demo.html) tests whether telomere association estimates travel between populations. [Primary failures and the Korean to Japanese comparison](populations/README.md).

[Eight weeks after a blood donation](glycemia/demo.html) tests whether estimated blood cell turnover predicts a change in HbA1c. [Refitted controls, US survey and direct telomere results](glycemia/README.md).

[Can a forecast win by standing still?](metabolism/demo.html) tests whether forecast gains survive a static reconstruction plus a common change. [Masked score audit and two telomere follow-ups](metabolism/README.md).

[Which ends vary most with age?](age_map/demo.html) tests an external telomere length profile against age associations on held-out chromosomes. [Results, reverse test and source audit](age_map/README.md).

[Whose signal helps?](mission/demo.html) tests one-step genomic and cell-free telomere forecasts in five people. A shared time pattern can look like a personal prediction. [Results and controls](mission/README.md).

[Does the order carry over?](regions/demo.html) compares two donors within the same lab batch in each tissue. A simple rule matched the linked model in a separate blood and cheek study. [Tests of anatomy and batch effects](regions/README.md).

[The wrong sample test](tracking/identity.html) checks what survives when a model gets a different family’s measurement from the same lab batch. [Evidence and limits](tracking/FINDINGS.md).

The [tracking study](tracking/README.md) tests a childhood age curve in 112 children and an oral-to-blood forecast in 24 surgery patients. [Remove two people at a time](tracking/demo.html) to see why the correction matters.

The [chromosome-end map](endmap/README.md) tests how well the typical ordering of telomere lengths travels across studies. [Compare the four samples](endmap/demo.html) and equalize measurement depth in six donor pairs.

The [regional forecast test](serial/README.md) checks whether blood and physical measurements help predict a later visit. [Change the links](serial/demo.html) to compare joint and telomere error on 133 held-out participants.

See the [cross-study growth and mutation tests](transfer/README.md) for the follow-up across five other human cell studies.

The [survival analysis](survival/README.md) tests blood telomere measurements in two US survey waves. [Compare routine blood panels](survival/demo.html) in three later waves with 8,002 different participants.

The [neurological follow-up study](course/README.md) tests an association from the US on a German cohort over ten years. [Compare progression with relapse](course/demo.html) and switch to the original study’s cutoff.

The [infant follow-up study](infancy/README.md) shows how a forecast can match a group average at one year while missing the intermediate visit. [Move the predicted decline earlier or later](infancy/demo.html) to see what the last visit cannot reveal.

The [paired-tissue study](tissues/README.md) tests a different question. Can measurements from one person help estimate a missing tissue reading? It also tests the frozen TeloBench and PolFidelityBench molecular regression on a separate study of blood colonies.

The [paired leukemia study](paired/README.md) tests whether a published subtype difference helps predict telomere readings. The [offline comparison](paired/demo.html) includes a saliva control and a freely fitted alternative.

The [lineage test](lineage/README.md) asks whether related blood cells carry information about a hidden telomere measurement. [Change which labels are visible](lineage/demo.html) to see how a known marker changes the apparent gain.

The [blood colony comparison](colonylink/README.md) tests a specific mutation count in two human studies. The [offline demo](colonylink/demo.html) shows how mixing cell groups and changing the baseline alter the conclusion.

The [baseline-only follow-up study](longitudinal/README.md) tests whether a blood telomere measurement helps predict later growth or function in two public cohorts, with a separate two-assay comparison in a third.

The [birth-tissue analysis](birth/README.md) tests whether a second tissue adds information beyond cord blood when estimating a later blood telomere reading.

The [Dutch to US transfer](inheritance/trio_results.md) compares family measurements with ages alone. [See how three unusual families affect the result](inheritance/families.html).

The [POT1 comparison](inheritance/order_results.md) tests parent–child length rankings in three families. [See how each family changes the result](inheritance/explorer.html).

The [inheritance study](inheritance/README.md) tests a frozen chromosome-end model across two separate family studies, including controls that deliberately break the parental match.

The [liver recovery study](recovery/README.md) separates predicting one telomere assay from predicting day-seven organ volume in the same people. It includes a [two-view offline demo](recovery/demo.html) and two external calibration checks.

The [donor transfer test](graft/README.md) checks whether a fixed blood telomere displacement travels to new cohorts. It includes [bounds for age models](graft/BOUNDS.md) and an [offline explorer](graft/demo.html).
A separate [host-age check](host/README.md) stopped before scoring because the methylation marker lacked enough shared sites.

## Original study · human fibroblasts

**The four RNA panels did not improve forecasts of relative telomere length.** Tracking recent changes in a separate cell division panel looked promising at longer horizons. Other transcripts often worked just as well. The most repeatable result concerns forecasting RNA when a reading is missing.

This is an unranked retrospective study. It uses public measurements of cultured human fibroblasts. Each forecast is about a cell culture. The study does not measure a person's aging, telomerase activity, polymerase error rates, repair efficiency, or cancer incidence.

## What changed in the simulator

[TelomereForecast](../../biotwinbench/simulators/telomere_dynamics.py) estimates a common rate of decline of log T/S, the ratio of telomere signal to a single-copy gene signal. It projects past assays to the requested passage, averages the adjusted log readings and fits a correction in T/S units. The correction can use the measured history alone, changes in groups of RNA transcripts, or both. Each comparison gets its own fit. The division-clock variant extrapolates future divisions from the last observed interval. The RNA model separately predicts two successive changes in gene activity without reading either future visit.

We wrote [the initial plan](PLAN.md) locally before the first comparison. [Filtered measurements](FOLLOWUP.md), [longer forecasts](HORIZON.md) and [matched gene checks](SPECIFICITY.md) came successively after reviewing earlier scores. None has an independent timestamp or prospective registration. Previous benchmark rounds used some of these data. Leave-one-line-out protects against fitting on a test line within each run. It cannot undo choices made after earlier results.

## What happened to actual telomere measurements

The [Sturm lifespan study](https://www.nature.com/articles/s41597-022-01852-y) supplies the [assay table](https://doi.org/10.6084/m9.figshare.18441998.v2) and [RNA profiles](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE179848). We matched 298 profiles to the table by RNA ID, sample, cell line and passage. We kept study parts, conditions and replicate trajectories separate and excluded repeated-passage contact-inhibition series.

**Initial test.** For each line, fit on the other six lines. Forecast the next measurement one to four passages ahead. There were 170 T/S forecasts in 33 series from seven lines. The same target-specific rows are used for all methods. Lower root mean squared error (RMSE) is better.

| Forecast | T/S | DNAmSen | Doublings per day |
|---|---:|---:|---:|
| Repeat latest | 0.25291 | 1.08203 | 0.10445 |
| Average last two | 0.22480 | 1.15393 | 0.09719 |
| Shared change per passage | 0.23590 | 1.10849 | 0.08511 |
| Own history and timing | 0.19985 | 1.14587 | 0.08502 |
| Add other measured traits | 0.22351 | 1.12823 | 0.08511 |
| Other traits and cycling RNA | 0.22428 | 1.14548 | 0.08553 |
| Other traits and four RNA panels | 0.23381 | 1.09920 | 0.08552 |

The four-panel model lost to own history on six of seven lines for T/S. DNAmSen is a methylation score (174 forecasts). Growth uses only the next passage (678 forecasts). Each column has its own units.

**Separate test of noise and divisions.** Dropping the RNA requirement expanded development to 250 forecasts. Two additional lines in part 1 supplied 31 forecasts, 24 on hFB1 and seven on hFB2. These are different lines from the same laboratory. No RNA was available to test the four-panel hypothesis on these lines.

| T/S RMSE | Development, line held out | Part 1 | hFB1 | hFB2 |
|---|---:|---:|---:|---:|
| Own history with cumulative divisions | 0.20137 | 0.14081 | 0.17877 | 0.08773 |
| Own history without divisions | 0.19693 | 0.14005 | 0.17697 | 0.08894 |
| Passage filter with history correction | 0.18694 | 0.13677 | 0.16041 | 0.10807 |
| Passage filter plus growth and methylation | 0.18463 | 0.13912 | 0.16758 | 0.10308 |
| Division filter plus growth and methylation | 0.18586 | 0.16379 | 0.20326 | 0.11109 |

The passage correction improved the average on part 1 and hurt hFB2. The division model lost on both lines. No improvement cleared the two-line requirement.

**Longer forecasts.** Require two past RNA readings. Use the first assay in the specified future passage range without updating at intermediate visits. All fits see the requested gap. History includes the filter, time, previous divisions, T/S, growth, methylation and measurement timing. Cycling and four-panel fits add RNA changes per passage. Different eligible sets preclude comparing error levels across horizons.

| T/S RMSE | 1–4 passages, 153 forecasts | 5–9 passages, 104 forecasts |
|---|---:|---:|
| Own history | 0.21966 | 0.17160 |
| Filter and history | 0.18392 | 0.17128 |
| Add cycling | 0.18427 | 0.16549 |
| Add four panels | 0.18262 | 0.19016 |
| Add all five | 0.18381 | 0.19005 |

The small short-range four-panel gain reversed when scoring only the first eligible forecast per series (0.21305 versus 0.21021). At longer range the cycling panel reduced **mean squared error** by 6.64% relative to filtered history. Five lines improved. The average advantage survived dropping any one line from scoring. With only the first forecast per series, cycling scored 0.12865 against 0.13053 for filtered history.

Adding the change in measured growth between the RNA visits reduced the longer-range cycling advantage to 2.53% in MSE. Six lines improved. In 34 of 99 comparisons, a random panel of five other genes matched by training expression mean and spread did at least as well. Without growth change this happened 30 times. At short range cycling increased MSE by 2.03% after accounting for growth change. These checks give little reason to attribute the improvement specifically to the selected genes. They are descriptive and were chosen after seeing the result.

## What transferred to external studies

Four disjoint panels cover shelterin, polymerases, repair and senescence-associated RNA. A fifth covers proliferation. [Gene definitions and source hashes](sources.py) fix the inputs. We average log2(1 + abundance) within each panel, with LMNB1 inverted in the senescence panel. For the microarray we use already logged measurements and average probes within gene. Replicate profiles at the same stage are averaged.

Train on the Sturm series only. Start each four-visit window with two readings. Under masking, remove only the second reading of the target panel. Predict visits three and four from this prefix. When the target is hidden a separate fit uses other observed changes to estimate the missing state and the next visit relative to visit one. The local model then has only the first target and learned average changes. The second forecast propagates the model's own estimates. Direct regressions instead predict each horizon separately using training series with four visits.

| Study and input | Repeat | Local | Cycling | Four panels | All five, exploratory |
|---|---:|---:|---:|---:|---:|
| GSE63577, missing | 0.25085 | 0.15335 | 0.08788 | 0.07105 | 0.07367 |
| GSE175533, missing | 0.21870 | 0.15008 | 0.13353 | 0.13547 | 0.13190 |
| GSE41714, missing | 0.05171 | 0.06171 | 0.04276 | 0.04454 | 0.04245 |
| GSE63577, full | 0.09704 | 0.07156 | 0.06850 | 0.07020 | 0.06909 |
| GSE175533, full | 0.15968 | 0.13458 | 0.13630 | 0.13404 | 0.13227 |
| GSE41714, full | 0.02413 | 0.03197 | 0.03152 | 0.03211 | 0.03170 |

Values are MSE in each study's own expression units, equal weight per horizon, window, series and panel. The first two missing-reading tests beat the local fit by 53.67% and 9.73%. With complete histories the gains were 1.90% and 0.40%. Large changes count more in raw MSE. Averaging relative errors separately by series and panel made the complete-history result slightly worse than local in both studies. The linked model lost to cycling on the missing-reading test in WI-38 and on the array. Direct four-panel regressions scored 0.07599, 0.14034 and 0.04273 on those three missing-reading tasks.

- [GSE63577](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63577) has two overlapping windows each for HFF and MRC-5. HFF drove the improvement. MRC-5 missing-panel MSE rose by 22.2%. First and last stages come from a separate workbook from intermediate stages, leaving possible batch effects.
- [GSE175533](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175533) contributes seven overlapping WI-38 windows ordered by population doubling level. GEO timepoint labels reverse PDL45 and PDL46. Using GEO order, missing-reading MSE still improved (0.14310 versus 0.15279 local), while complete-history MSE worsened (0.15021 versus 0.14648).
- [GSE41714](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41714) is an exploratory platform check with eight overlapping windows ordered by reported doubling-time stage. Its stages are not equally spaced chronological observations.

The two planned studies passed the directional check against local and repeat forecasts. This has limited bearing on telomere biology. For example, predicting the shelterin panel alone with its second reading hidden got worse on both strains in GSE63577. Shared growth trends or assay variation could explain gains elsewhere. Neither RNA nor a single-time [crypt comparison](../../spec/v3_assays.md) establishes that polymerase errors drive later telomere loss.

## Reproduce

From the project root, install the science dependencies in an isolated environment. The replay used Python 3.14, NumPy 2.5.4 and python-calamine 0.11.0.

```sh
python3 -m pip install numpy==2.5.4 python-calamine==0.11.0
python3 -m studies.telomere.report ~/.cache/telobench-public --download --check
python3 -m unittest tests.test_telo_dynamics
```

The command verifies eight source files, rebuilds the observations, refits the models and compares every output to [results.json](results.json). Omit `--download` to use the local cache. Omit `--check` to print the regenerated results. No individual profiles are shipped in the archive.

For a single forecast, supply training series in [the loader's format](sources.py), plus an independent history ending at the cutoff. One RNA vector contains the five panel scores in source order. Assays are T/S, DNAmSen and doubling rate.

```python
from biotwinbench.simulators.telomere_dynamics import TelomereForecast

model = TelomereForecast.calibrate(training_series, (5, 9))
forecasts = model.predict(history_through_cutoff, gap=6)
```

All approaches average squared errors first within trajectories and then within lines for direct assays. Ridge penalties are selected by leaving out lines within training. For filtered corrections the common drift is estimated once per outer training set and held fixed during inner penalty selection. The outer test line contributes no calibration outcomes. Forecasts overlap. Line counts, selection for surviving cultures and repeated exploration limit inference. The next decisive test is to freeze this comparison and score independent donor lines with serial T/S, expression, growth and direct measures of copying errors and repair. Keep unmeasured mechanisms out of the claim.
