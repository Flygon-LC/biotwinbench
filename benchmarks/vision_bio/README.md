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
