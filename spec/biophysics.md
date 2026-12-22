# Real-Data Biophysics Frontier Challenge (`biophysics-3`)

`biophysics-3` adds 12 blinded experimental human biology tasks spanning **PolFidelityBench** (`pol_bio1`–`pol_bio4`), **TeloBench** (`telo_bio1`–`telo_bio4`), and **OntogenyBench** (`ont_bio1`–`ont_bio4`).

The targets come from previously published experiments. Each task scores predictions on a matched subset of the records. These tasks are grouped by research theme. A score on a related assay does not measure polymerase accuracy, telomere dynamics or development directly.

## Primary Open-Licensed Sources & Zero v0.4 Overlap

Zero proteins overlap BioTwinBench v0.4 (`MSH2`, `PTEN`, `MTHFR`, `TP53`, `GCK`/`HXK4`, `CYP2C9`, `RHO`). Zero ClinVar labels, zero GPL files, and zero individual-level clinical records are used.

- **ProteinGym v1.3** ([Zenodo 15293562](https://doi.org/10.5281/zenodo.15293562), **MIT License**): single-mutant DMS, double-mutant epistasis DMS, AlphaFold2 aligned 3D structures, and full-assay comparisons. The two CSVs are pinned to [a later snapshot](https://github.com/OATML-Markslab/ProteinGym/tree/ce80571c26f32b2e4179a2a6b2b4d97548bb1f6f). The builder checks all eight input digests before parsing. The packaged [notice](../biotwinbench/challenge/data/ATTRIBUTION.txt) documents sources and transformations.
- **Kircher et al., *Nature Communications* 10:3583 (2019)** ([doi:10.1038/s41467-019-11526-w](https://doi.org/10.1038/s41467-019-11526-w), **OSF `75b2m`**, **CC BY 4.0**): GRCh38 saturation mutagenesis MPRA tables for human `TERT` promoter (GBM & HEK293T), `HBG1` fetal globin promoter, and `IRF6` craniofacial enhancer.

## Tasks and full-assay comparisons

The reported AUROCs describe full assays, including different target definitions for the double-mutant tasks. They do not establish attainable scores for these matched subsets. The pass thresholds are provisional.

| ID | Pillar | Layer | Primary Experimental Assay(s) | Published ZS AUROC | Modality & Matching |
|---|---|---|---|---:|---|
| `pol_bio1` | PolFidelityBench | L0 | `NUDT15` (Suiter *PNAS* 2020) | 0.885 | Single missense, exact `(ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `pol_bio2` | PolFidelityBench | L0 | `BRCA1` RING+BRCT SGE (Findlay *Nature* 2018; Zn-ligands excluded) | 0.879 | Dual-domain SGE, exact `(dom, ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `pol_bio3` | PolFidelityBench | L0 | `UBC9` + `SUMO1` (Weile 2017) | 0.816 / 0.842 | Dual-protein exact `(dom, ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `pol_bio4` | PolFidelityBench | L0 | `TPMT` (Matreyek 2018) + `ILF3` (Tsuboyama *Nature* 2023) | 0.854 / 0.890 | Dual-domain exact `(dom, ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=56`) |
| `telo_bio1` | TeloBench | L1 | `TERT` promoter MPRA (Kircher 2019, GBM + HEK293T concordant; C228T/C250T ±2 bp excluded) | Cross-line `p < 1e-3` | Exact `(Ref, Alt)` & GC-matched DNA pairs, random strand flip (`n=40`) |
| `telo_bio2` | TeloBench | L2 | `PRKN` Parkin E3 ligase (Clausen 2023) | 0.881 | Single missense, exact `(ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `telo_bio3` | TeloBench | L0 | `PPM1D` WIP1 DDR phosphatase (Miller *Nat. Genet.* 2022) | 0.831 | Single missense, exact `(ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `telo_bio4` | TeloBench | L1 | `CBX4` + `TNKS2` double mutants (Tsuboyama *Nature* 2023) | 0.888 / 0.879 | Specific epistasis (cubic global trend removed), matched `(d3d, s1, s2)` (`n=48`) |
| `ont_bio1` | OntogenyBench | L3 | `YAP1` WW domain double mutants (Araya 2012) | 0.804 | Specific epistasis (cubic global trend removed), matched `(d3d, s1, s2)` (`n=48`) |
| `ont_bio2` | OntogenyBench | L3 | `CASP3` + `CASP7` (Roychowdhury 2020) | 0.852 / 0.857 | Dual-protein exact `(dom, ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `ont_bio3` | OntogenyBench | L4 | `PPARG` (Majithia 2016) + `MET` (Estevam 2023) | 0.894 / 0.878 | Dual-protein exact `(dom, ref, alt)` & `\|Δburial10\| <= 3`, rotated 3D (`n=60`) |
| `ont_bio4` | OntogenyBench | L1 | `HBG1` + `IRF6` MPRA (Kircher 2019) | `p < 1e-4`, `\|FC\| >= 0.40` | Dual-element exact `(elem, Ref, Alt)` & GC-matched DNA pairs (`n=60`) |

## Version history and controls

The [original pilot](../evals/biophysics_pilot/results.json) exceeded the difficulty target. The archived packets preserve its wording and scores. The revised track uses a separate seed stream. It removes identifying descriptions and group names, includes only distinct A/C/G/T substitutions in the regulatory tasks, and describes single-substitution labels as the lower and upper tails of each assay. A lower-tail observation alone does not imply a loss of function.

The sampler rotates and translates coordinates, shifts positions, randomizes regulatory strand orientation and assigns IDs after salted sorting. The public sequences can still be recognizable. Model access to the source extract, repository, wheel, grader or prior submissions would invalidate a blind run.

The second pilot used the same 12 tasks. Its [report](../evals/biophysics_v2_pilot/results.json) records two draws above 25%. A follow-up screen found passing predictions using the spacing of sampled records alone. The third version adds spacing controls and keeps the scoring thresholds fixed. Both versions use the same frozen biophysics-2 source extract.

Each draw screens the original features in both directions and rejects any candidate reaching 0.70 AUROC. This includes contact counts at 15 Å centered within matched substitutions using the rounded public coordinates, and the sum of within-group composition and local density ranks for both strand orientations. For single-substitution tasks, the third version also screens counts of other sampled sites within 30 and 40 positions and inverse-square distance sums. It measures each feature directly, by rank and after centering within a group and substitution. A score of 0.80 AUROC in either direction triggers rejection for these nine extra controls. That leaves a margin of 0.04 below the grading threshold. The single-substitution samplers try up to 4,000 candidates per task. Double-substitution tasks try up to 300. Running out of candidates stops generation.

The [50-draw calibration](../evals/biophysics_calibration.json) regrades the known labels and named probes. Supplying the labels tests the grader. It provides no independent evidence of solvability from the packet. Performance on the exact held-out groups and tasks must be measured separately.

## Generate and grade

For a public example use the selector alone and choose an empty output directory.

```sh
biotwinbench export-blind --seed example --suites biophysics -o exports/biophysics
biotwinbench grade-challenge answer.json --seed example --suites biophysics
biotwinbench audit --biophysics
python3 scripts/prepare_biophysics.py --check
python3 -m unittest discover -s tests -p 'test_challenge_biophysics.py'
```

For a panel, replace the example model IDs before generation. Keep the operator directory private. Give each contestant the five numbered public directories in a separate offline environment. Keep each `ATTRIBUTION.txt` with its `blind_tasks.json` for both single exports and panel draws. This notice names the source studies without linking records to assays. The scored packet ID covers the JSON only. Copy each returned JSON file to `operator/MODEL/0.json` through `operator/MODEL/4.json` for its declared model. Use separate directories for each panel.

```sh
python3 -m biotwinbench.challenge.bio_panel operator --prepare --public-dir public --models model_a model_b
python3 -m biotwinbench.challenge.bio_panel operator > results.json
```

The plan records each public packet ID and a digest of the full grading rules including group assignments, labels and text checks. Each answer requires the requested scope, rationale and a probability in [0, 1] for each score key. Numeric passes require AUROC ≥ 0.84, AUPRC ≥ 0.85, Brier ≤ 0.17 and, for multiple groups, each group AUROC ≥ 0.76. Four numeric passes on any 12-task draw exceed 25%. Missing work, refusals or exclusions prevent a positive panel result. The command returns 1 in either case. A panel result applies only to the listed runs and conditions.

Only operator-side evaluation can use this extract. Prospective evaluations should use isolated contestants and [unpublished holdouts](holdout.md) to address lookup and memorization.
