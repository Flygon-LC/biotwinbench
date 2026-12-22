# VisionBioBench v0.5

Each of the six apex tasks provides one synthetic RGB PNG. Give a participant the prompt,
output schema hint and image. Keep the generator, suite gold and examples out of blind packets.
All classifications refer to the simulated figures. They have no clinical or experimental validation.

| Task | Image evidence | Measurement |
| --- | --- | --- |
| vis_01 | [Metaphase T-FISH](data/vis01_metaphase_tfish.png) | Count bodies and external chromatid tips, excluding internal bridges. |
| vis_02 | [Southern TRF](data/vis02_southern_trf_gel.png) | Calibrate migration and integrate darkness to obtain size quantiles. |
| vis_03 | [Dual-marker fields](data/vis03_senescence_if_dual.png) | Count nuclei positive for both markers and pool their puncta. |
| vis_04 | [Alkaline gel](data/vis04_alkaline_rntp_gel.png) | Subtract the wild-type background from reciprocal fragment lengths. |
| vis_05 | [Cardiac plots](data/vis05_cardiac_pv_windkessel.png) | Read loop corners and pressure extrema, then check derived quantities. |
| vis_06 | [Respiration traces](data/vis06_seahorse_ocr_plot.png) | Remove the corrupted well and compare phase means. |

## Reproduction

From the repository root run `python3 scripts/build_vision_bio_v05.py` with NumPy.
Each task has its own SHA-256 seed. The renderer uses an embedded bitmap font and emits
only IHDR, IDAT and IEND chunks. The build verifies CRCs, dimensions, RGB diversity and
pixel round trips. It prints the SHA-256 digest of every saved image.

The reference values come from the simulated objects, pre-noise lane densities and trace
samples. Independent readers use only the saved PNG bytes and public figure conventions.
They segment fluorescence, fit log-linear ladders, locate chart axes and recover colored
traces. The build grades their answers and tests gold, overclaim, naive and constant controls.
The constant control keeps the correct labels and replaces every measurement with one.

## v0.12.2 Real Human Protein Atlas (CC-BY-SA-3.0) Microscopy Expansion

`suite.json` (`version: "0.12.2"`) comprises **8 multimodal apex tasks**: the 6 synthetic figures above (`vis_01..vis_06`, preserved 100% byte-identical) plus 2 real wet-lab CC-BY-SA-3.0 human immunofluorescence microscopy panels (`vis_07..vis_08`, `claim_scope: "cellular-model"`). Run `python3 scripts/build_vision_bio_hpa_v0122.py` to rebuild and verify:

| Task | Image evidence | Measurement |
| --- | --- | --- |
| vis_07 | [HPA 2x2 subcellular colocalization](data/vis07_hpa_subcellular_coloc_2x2.png) | Measure nuclear green overlap fraction, Green-Blue Pearson r, and mean green intensity across four real IF crops (highest `nuclear_green_frac_X` -> `PANEL_B`). |
| vis_08 | [HPA 1x3 nuclear-lamina morphometry](data/vis08_hpa_nuclear_lamina_1x3.png) | Segment DAPI nuclei and erode 8 px to measure rim-to-core and nuclear-to-cytoplasmic green enrichment ratios (highest `rim_to_core_green_COND_k` -> `COND_3`). |

CC-BY-SA-3.0 Human Protein Atlas URLs, antibody IDs, Ensembl gene IDs, and SHA-256 checksums are recorded in
[data/PROVENANCE_HPA.json](data/PROVENANCE_HPA.json) (excluded from blind evaluation packets).
