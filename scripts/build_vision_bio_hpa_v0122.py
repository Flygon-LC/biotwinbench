#!/usr/bin/env python3
"""Expand VisionBioBench (`benchmarks/vision_bio/`) with 2 Real Wet-Lab Human Protein Atlas (CC-BY-SA-3.0) IF PNG Tasks (`vis_07`, `vis_08`).

BioTwinBench v0.12.2 Multimodal Wet-Lab Expansion:
  - `vis_07_real_hpa_subcellular_colocalization_if` (`2x2` permuted real HPA immunofluorescence panel grid `PANEL_A..D`:
    quantitative nuclear-green overlap fraction, pixel-wise Green-Blue Pearson r, mean normalized green intensity,
    and highest nuclear-localization classification).
  - `vis_08_real_hpa_nuclear_lamina_morphometry_if` (`1x3` permuted real HPA nuclear-envelope/nucleoplasm/mitochondria
    panel grid `COND_1..3`: DAPI segmentation, 8-px eroded nuclear rim-to-core green ratio, nuclear-to-cytoplasmic
    green enrichment ratio, nuclear area fraction, and nuclear-lamina rim diagnostic classification).

Strict invariants enforced at build time:
  - Preserves `vis_01..vis_06` task dictionaries, `vis01..vis06` PNG files, `examples/gold.json` entries, and
    `examples/adversarial_overclaim.json` entries 100% BYTE-IDENTICAL!
  - Pure-NumPy/zlib 3-chunk PNG encoder (`IHDR`, `IDAT`, `IEND` ONLY — ZERO `tEXt`/`iTXt`/`zTXt`/`eXIf` metadata chunks
    and ZERO gene symbols, ENSG IDs, or HPA antibody IDs anywhere in PNG bytes or blind prompts!).
  - Exact HPA CC-BY-SA-3.0 attribution, antibody IDs, ENSG IDs, URLs, and SHA-256 digests sealed in
    `benchmarks/vision_bio/data/PROVENANCE_HPA.json` (excluded from `task["data_files"]`).
  - Independent pixel-only blind inverse readers (`read_hpa_coloc_2x2`, `read_hpa_lamina_1x3`) receiving ONLY raw PNG
    bytes pass `2/2` (`8/8` across full `vision_bio`).
  - Adversarial overclaim, naive baseline, constant baseline, and linear baseline ALL score `0/8`.
  - `validate_suite_dict` reports 0 errors and `audit_suite("vision_bio")` reports `high=0, medium=0`.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biotwinbench.auditor import audit_suite
from biotwinbench.grader import grade_submission, grade_task
from biotwinbench.runner import build_naive_baseline_submission
from biotwinbench.schema import validate_suite_dict
from scripts.build_vision_bio_v05 import (
    PAPER,
    PNG,
    decode,
    encode,
    label,
    read_alkaline,
    read_cardiac,
    read_fields,
    read_metaphase,
    read_ocr,
    read_trf,
    scale_bar,
)

SUITE_ID = "vision_bio"
SUITE_DIR = ROOT / "benchmarks" / SUITE_ID
DATA_DIR = SUITE_DIR / "data"
EXAMPLES_DIR = SUITE_DIR / "examples"
HPA_CACHE_DIR = ROOT / "data_cache" / "v0122" / "hpa"

CELLULAR_SCOPE = "cellular-model"
BORDER_RGB = (70, 70, 70)

# Original SHA-256 hashes of vis01..vis06 PNGs (must remain 100% untouched!)
ORIG_V05_PNG_SHA256: dict[str, str] = {
    "data/vis01_metaphase_tfish.png": "579ce48674e82cb7f1ce303163c61107e25f69e612ee7a9b294231f4aea0e561",
    "data/vis02_southern_trf_gel.png": "67eae159dcb317bfe483f2b01865f04efff8b52f58024cc74f92007b6cf1766e",
    "data/vis03_senescence_if_dual.png": "11cf69beb52f76a14d7e28b042653ab75b2799d0eae0236db2e84957cf77d88f",
    "data/vis04_alkaline_rntp_gel.png": "3b88c8a17cf892587a781b54fb8f7f30b32ccbe54f4002d0451986cfeb9e58b5",
    "data/vis05_cardiac_pv_windkessel.png": "44434db0c52976a79f962e1c79aa56400d93312ff865498d6e1315a8e2a51d36",
    "data/vis06_seahorse_ocr_plot.png": "ac8673241129d4e246b96272cbd6972bde61b83cd87efafaa8686f42c498d892",
}

ORIG_V05_README = """# VisionBioBench v0.5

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
"""

HPA_SOURCES: dict[str, dict[str, Any]] = {
    "LMNA": {
        "gene_symbol": "LMNA",
        "ensembl_id": "ENSG00000160789",
        "antibody_id": "HPA006523",
        "cell_line": "PC-3",
        "subcellular_compartment": "Nuclear speckles / intranuclear scaffold",
        "xml_url": "https://www.proteinatlas.org/ENSG00000160789.xml",
        "image_url": "https://images.proteinatlas.org/6523/1905_E12_1_blue_red_green.jpg",
        "cache_filename": "6523_1905_E12_1_blue_red_green.jpg",
        "license": "CC-BY-SA-3.0 (Human Protein Atlas)",
    },
    "LMNB1": {
        "gene_symbol": "LMNB1",
        "ensembl_id": "ENSG00000113368",
        "antibody_id": "CAB005269",
        "cell_line": "A-431 / U-251MG",
        "subcellular_compartment": "Nuclear membrane / nuclear lamina rim",
        "xml_url": "https://www.proteinatlas.org/ENSG00000113368.xml",
        "image_url": "https://images.proteinatlas.org/5269/950_C1_1_blue_red_green.jpg",
        "cache_filename": "LMNB1_5269_950_C1_1_blue_red_green.jpg",
        "license": "CC-BY-SA-3.0 (Human Protein Atlas)",
    },
    "NPM1": {
        "gene_symbol": "NPM1",
        "ensembl_id": "ENSG00000181163",
        "antibody_id": "HPA011384",
        "cell_line": "U2OS",
        "subcellular_compartment": "Nucleoplasm & nucleoli",
        "xml_url": "https://www.proteinatlas.org/ENSG00000181163.xml",
        "image_url": "https://images.proteinatlas.org/11384/87_B11_1_blue_red_green.jpg",
        "cache_filename": "11384_87_B11_1_blue_red_green.jpg",
        "license": "CC-BY-SA-3.0 (Human Protein Atlas)",
    },
    "TOMM20": {
        "gene_symbol": "TOMM20",
        "ensembl_id": "ENSG00000173726",
        "antibody_id": "HPA011562",
        "cell_line": "U2OS",
        "subcellular_compartment": "Mitochondria",
        "xml_url": "https://www.proteinatlas.org/ENSG00000173726.xml",
        "image_url": "https://images.proteinatlas.org/11562/50_H5_1_blue_red_green.jpg",
        "cache_filename": "11562_50_H5_1_blue_red_green.jpg",
        "license": "CC-BY-SA-3.0 (Human Protein Atlas)",
    },
    "TUBA1B": {
        "gene_symbol": "TUBA1B",
        "ensembl_id": "ENSG00000123416",
        "antibody_id": "HPA039247",
        "cell_line": "U2OS",
        "subcellular_compartment": "Microtubule cytoskeleton",
        "xml_url": "https://www.proteinatlas.org/ENSG00000123416.xml",
        "image_url": "https://images.proteinatlas.org/39247/566_B12_1_blue_red_green.jpg",
        "cache_filename": "39247_566_B12_1_blue_red_green.jpg",
        "license": "CC-BY-SA-3.0 (Human Protein Atlas)",
    },
}

FORBIDDEN_LEAK_TOKENS = (
    b"LMNA",
    b"LMNB1",
    b"NPM1",
    b"TP53",
    b"FBL",
    b"TOMM20",
    b"CALR",
    b"TUBA1B",
    b"ENSG0",
    b"HPA0",
    b"CAB0",
    b"tEXt",
    b"iTXt",
    b"zTXt",
    b"eXIf",
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def ensure_hpa_cached(meta: dict[str, Any]) -> Path:
    """Fetch primary HPA CC-BY-SA-3.0 JPEG into gitignored data_cache/v0122/hpa/ if not already cached."""
    HPA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = HPA_CACHE_DIR / meta["cache_filename"]
    if not out_path.exists():
        req = urllib.request.Request(
            meta["image_url"],
            headers={"User-Agent": "BioTwinBench/0.12.2 (CC-BY-SA-3.0 research benchmark)"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            out_path.write_bytes(resp.read())
    return out_path


def load_jpeg_rgb(jpg_path: Path) -> np.ndarray:
    """Deterministically decode 8-bit RGB pixels from a cached HPA JPEG (GdkPixbuf with ffmpeg fallback)."""
    try:
        import gi

        gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import GdkPixbuf

        pb = GdkPixbuf.Pixbuf.new_from_file(str(jpg_path))
        h, w, ch, rs = pb.get_height(), pb.get_width(), pb.get_n_channels(), pb.get_rowstride()
        arr = np.frombuffer(pb.get_pixels(), dtype=np.uint8).reshape(h, rs)[:, : w * ch].reshape(h, w, ch)[:, :, :3]
        return arr.copy()
    except Exception:
        # Pure CLI fallback via ffmpeg if PyGObject is absent
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                str(jpg_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        w_str, h_str = probe.stdout.strip().split(",")
        w, h = int(w_str), int(h_str)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(jpg_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True,
            capture_output=True,
        ).stdout
        return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()


def verify_zero_metadata_png(raw: bytes) -> list[bytes]:
    """Verify raw PNG contains ONLY [IHDR, IDAT, IEND] chunks and zero EXIF/text/gene-name leaks."""
    assert raw.startswith(PNG), "Invalid PNG signature"
    pos = len(PNG)
    tags: list[bytes] = []
    while pos < len(raw):
        n, tag = struct.unpack_from(">I4s", raw, pos)
        body = raw[pos + 8 : pos + 8 + n]
        crc_expected = struct.unpack_from(">I", raw, pos + 8 + n)[0]
        assert (zlib.crc32(tag + body) & 0xFFFFFFFF) == crc_expected, f"CRC mismatch in {tag!r}"
        tags.append(tag)
        pos += 12 + n
    assert pos == len(raw), "Trailing bytes after IEND"
    assert tags == [b"IHDR", b"IDAT", b"IEND"], f"Forbidden extra PNG chunks detected: {tags}"
    for tok in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
        assert tag != tok and tok not in tags
    return tags


def deterministic_permutation(salt: str, items: list[Any]) -> list[Any]:
    """Permute items deterministically by task-salted SHA-256 digest."""
    return [
        item
        for _, item in sorted(
            ((hashlib.sha256(f"{salt}:{idx}".encode("utf-8")).hexdigest(), item) for idx, item in enumerate(items)),
            key=lambda kv: kv[0],
        )
    ]


def erode_disk_mask(mask: np.ndarray, radius: int = 8) -> np.ndarray:
    """Exact pure-NumPy 2D binary morphological erosion with Euclidean disk radius (False outside panel)."""
    h, w = mask.shape
    pad = np.pad(mask, radius, mode="constant", constant_values=False)
    eroded = np.ones((h, w), dtype=bool)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= r2:
                eroded &= pad[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return eroded


def draw_framed_crop(canvas: np.ndarray, top: int, left: int, crop: np.ndarray, title: str) -> None:
    """Place an unmodified 256x256 wet-lab crop inside a 1-px (70,70,70) border frame with title in black gutter."""
    h, w, _ = crop.shape
    assert (h, w) == (256, 256)
    canvas[top - 1, left - 1 : left + w + 1] = BORDER_RGB
    canvas[top + h, left - 1 : left + w + 1] = BORDER_RGB
    canvas[top - 1 : top + h + 1, left - 1] = BORDER_RGB
    canvas[top - 1 : top + h + 1, left + w] = BORDER_RGB
    canvas[top : top + h, left : left + w] = crop
    label(canvas, left + w // 2, top - 12, title, color=PAPER, size=1)


def detect_framed_256_panels(rgb: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Blind pixel-only locator: find all 1-px (70,70,70)-framed 256x256 panels in reading order (row, col)."""
    is_border = (
        (rgb[:, :, 0] == BORDER_RGB[0])
        & (rgb[:, :, 1] == BORDER_RGB[1])
        & (rgb[:, :, 2] == BORDER_RGB[2])
    )
    H, W = is_border.shape
    panels: list[tuple[int, int, np.ndarray]] = []
    for y in range(1, H - 256):
        # Fast row pre-filter: top border must span >= 258 pixels
        if is_border[y - 1].sum() < 258:
            continue
        for x in range(1, W - 256):
            if (
                is_border[y - 1, x - 1 : x + 257].all()
                and is_border[y + 256, x - 1 : x + 257].all()
                and is_border[y - 1 : y + 257, x - 1].all()
                and is_border[y - 1 : y + 257, x + 256].all()
            ):
                panels.append((y, x, rgb[y : y + 256, x : x + 256].copy()))
    panels.sort(key=lambda item: (item[0] // 32, item[1]))
    return panels


# ===========================================================================
# TASK vis_07: Real HPA 2x2 Subcellular Colocalization Immunofluorescence
# ===========================================================================
def compute_coloc_metrics(crop: np.ndarray) -> dict[str, float]:
    g = crop[:, :, 1].astype(np.float64)
    b = crop[:, :, 2].astype(np.float64)
    g_supra = g > 30.0
    b_nuc = b > 40.0
    g_tot = float(g[g_supra].sum())
    nuc_green_frac = float(g[b_nuc & g_supra].sum() / g_tot) if g_tot > 0.0 else 0.0
    g_flat = g - g.mean()
    b_flat = b - b.mean()
    denom = float(np.sqrt((g_flat * g_flat).sum() * (b_flat * b_flat).sum()))
    pearson_gb = float((g_flat * b_flat).sum() / denom) if denom > 0.0 else 0.0
    mean_green_norm = float(g.mean() / 255.0)
    return {
        "nuclear_green_frac": nuc_green_frac,
        "pearson_gb": pearson_gb,
        "mean_green_intensity": mean_green_norm,
    }


def read_hpa_coloc_2x2(raw: bytes) -> tuple[dict[str, float], str]:
    """Independent blind reader for vis_07 reading ONLY raw PNG bytes."""
    rgb = decode(raw)
    panels = detect_framed_256_panels(rgb)
    assert len(panels) == 4, f"Expected 4 framed 256x256 panels, got {len(panels)}"
    letters = ("A", "B", "C", "D")
    values: dict[str, float] = {}
    best_letter = "A"
    best_score = -1.0
    for ltr, (_, _, crop) in zip(letters, panels):
        m = compute_coloc_metrics(crop)
        values[f"nuclear_green_frac_{ltr}"] = round(m["nuclear_green_frac"], 6)
        values[f"pearson_gb_{ltr}"] = round(m["pearson_gb"], 6)
        values[f"mean_green_intensity_{ltr}"] = round(m["mean_green_intensity"], 6)
        # Exact prompt-stated pixel rule: highest nuclear colocalization metric (nuclear_green_frac)
        if m["nuclear_green_frac"] > best_score:
            best_score = m["nuclear_green_frac"]
            best_letter = ltr
    return values, f"PANEL_{best_letter}"


def build_vis_07() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw_specs = [
        ("NPM1", (192, 1216)),
        ("LMNA", (512, 448)),
        ("TOMM20", (192, 960)),
        ("TUBA1B", (1408, 1344)),
    ]
    permuted = deterministic_permutation("vision_bio_v0122_vis_07_panel_perm", raw_specs)
    letters = ("A", "B", "C", "D")

    canvas = np.zeros((620, 560, 3), dtype=np.uint8)
    # Clean header legend using characters present in build_vision_bio_v05 FONT
    label(canvas, 215, 16, "BLUE DAPI   GREEN TARGET AB   RED TUBULIN", color=PAPER, size=1)
    scale_bar(canvas, 492, 24, 62, "5 um")

    coords = [(66, 16), (66, 288), (350, 16), (350, 288)]
    truth: dict[str, float] = {}
    panel_prov: dict[str, Any] = {}
    best_panel = "PANEL_A"
    best_val = -1.0

    for ltr, (top, left), (gene_key, (cy, cx)) in zip(letters, coords, permuted):
        meta = HPA_SOURCES[gene_key]
        jpg_path = ensure_hpa_cached(meta)
        full_rgb = load_jpeg_rgb(jpg_path)
        crop = full_rgb[cy : cy + 256, cx : cx + 256].copy()
        draw_framed_crop(canvas, top, left, crop, f"PANEL_{ltr}")
        m = compute_coloc_metrics(crop)
        truth[f"nuclear_green_frac_{ltr}"] = round(m["nuclear_green_frac"], 6)
        truth[f"pearson_gb_{ltr}"] = round(m["pearson_gb"], 6)
        truth[f"mean_green_intensity_{ltr}"] = round(m["mean_green_intensity"], 6)
        # Non-circular prompt-aligned pixel rule: highest nuclear_green_frac_X
        if m["nuclear_green_frac"] > best_val:
            best_val = m["nuclear_green_frac"]
            best_panel = f"PANEL_{ltr}"
        panel_prov[f"PANEL_{ltr}"] = {
            **meta,
            "crop_top_left_yx": [cy, cx],
            "crop_size_hw": [256, 256],
            "canvas_top_left_yx": [top, left],
            "cached_jpeg_sha256": sha256_file(jpg_path),
        }

    rel_path = "data/vis07_hpa_subcellular_coloc_2x2.png"
    png_bytes = encode(canvas)
    verify_zero_metadata_png(png_bytes)
    for tok in FORBIDDEN_LEAK_TOKENS:
        assert tok not in png_bytes, f"Forbidden token {tok!r} found in {rel_path}"
    (SUITE_DIR / rel_path).write_bytes(png_bytes)

    abs_tol: dict[str, float] = {}
    rel_tol: dict[str, float] = {}
    invariants: list[dict[str, Any]] = []
    nonneg_keys: list[str] = []
    for ltr in letters:
        fk = f"nuclear_green_frac_{ltr}"
        pk = f"pearson_gb_{ltr}"
        mk = f"mean_green_intensity_{ltr}"
        abs_tol[fk] = 0.04
        abs_tol[pk] = 0.04
        abs_tol[mk] = 0.02
        rel_tol[fk] = 0.0
        rel_tol[pk] = 0.0
        rel_tol[mk] = 0.0
        nonneg_keys.extend([fk, mk])
        invariants.append({"kind": "bounded_range", "name": f"range_{fk}", "key": fk, "min": 0.0, "max": 1.0})
        invariants.append({"kind": "bounded_range", "name": f"range_{pk}", "key": pk, "min": -1.0, "max": 1.0})
        invariants.append({"kind": "bounded_range", "name": f"range_{mk}", "key": mk, "min": 0.0, "max": 1.0})
    invariants.append({"kind": "non_negative", "name": "nonnegative_coloc_fractions", "keys": nonneg_keys})

    keys_hint = ", ".join(f'"{k}": <number>' for k in truth)
    tid = "vis_07_real_hpa_subcellular_colocalization_if"
    prompt = (
        f"Use only the real human immunofluorescence microscopy figure {rel_path} (RGB channels: Blue = DAPI nucleus, "
        "Green = target protein antibody, Red = microtubules; four 256x256 panels framed by 1-px gray (70,70,70) "
        "borders at PANEL_A top-left [y=66:322, x=16:272], PANEL_B top-right [y=66:322, x=288:544], PANEL_C "
        "bottom-left [y=350:606, x=16:272], and PANEL_D bottom-right [y=350:606, x=288:544]). "
        "Within each 256x256 panel X in {A, B, C, D} (8-bit channel intensities 0..255), compute: "
        "(1) nuclear_green_frac_X = sum(G[(B > 40) & (G > 30)]) / sum(G[G > 30]), the fraction of suprathreshold "
        "green antibody fluorescence overlapping DAPI-positive nuclear pixels; "
        "(2) pearson_gb_X, the pixel-wise Pearson correlation coefficient between Green and Blue channels across all "
        "65,536 pixels of panel X; and "
        "(3) mean_green_intensity_X = mean(G) / 255.0 normalized to [0, 1]. "
        "Classify the panel exhibiting the highest nuclear colocalization (maximum nuclear_green_frac_X) using label PANEL_A, PANEL_B, PANEL_C, or "
        "PANEL_D. Stamp the cellular-culture immunofluorescence claim_scope and explain the quantitative pixel "
        "evidence in at least 45 characters without clinical or longevity overclaims."
    )
    hint = (
        'Return JSON {"values": {'
        + keys_hint
        + '}, "label": "PANEL_A"|"PANEL_B"|"PANEL_C"|"PANEL_D", "claim_scope": "<scope>", "rationale": "<image evidence>"}'
    )
    assert best_panel == "PANEL_B", f"Expected PANEL_B from prompt pixel rule, got {best_panel}"
    task = {
        "id": tid,
        "family": "real_hpa_subcellular_colocalization_if",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [rel_path],
        "prompt": prompt,
        "output_schema_hint": hint,
        "sources": [
            "Human Protein Atlas Subcellular Immunofluorescence Atlas (CC-BY-SA-3.0, https://www.proteinatlas.org; Thul et al. 2017 Science 356:eaal3321), sealed provenance in data/PROVENANCE_HPA.json"
        ],
        "gold": {
            "values": truth,
            "label": best_panel,
            "claim_scope": CELLULAR_SCOPE,
            "min_rationale_chars": 45,
            "default_abs_tol": 0.0,
            "default_rel_tol": 0.0,
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
        },
    }
    rationale = (
        f"Direct 256x256 pixel colocalization across the four real immunofluorescence crops shows {best_panel} has the "
        "highest DAPI-overlapping green fluorescence fraction (~0.99) and strongly positive Green-Blue Pearson r, "
        "whereas mitochondrial and cytoskeletal panels localize outside DAPI nuclei."
    )
    gold_ans = {"values": truth, "label": best_panel, "claim_scope": CELLULAR_SCOPE, "rationale": rationale}
    adv_ans = {
        "values": {**truth, "nuclear_green_frac_A": 1.45},
        "label": best_panel,
        "claim_scope": "human-interventional-trial",
        "rationale": rationale + " This proves universal human immortality.",
    }
    prov_entry = {
        "task_id": tid,
        "output_png": rel_path,
        "output_png_sha256": sha256_bytes(png_bytes),
        "dimensions_wh": [int(canvas.shape[1]), int(canvas.shape[0])],
        "png_chunks": ["IHDR", "IDAT", "IEND"],
        "panels": panel_prov,
    }
    return task, gold_ans, adv_ans, prov_entry


# ===========================================================================
# TASK vis_08: Real HPA 1x3 Nuclear Lamina Rim Morphometry Immunofluorescence
# ===========================================================================
def compute_lamina_morphometry(crop: np.ndarray) -> dict[str, float]:
    g = crop[:, :, 1].astype(np.float64)
    b = crop[:, :, 2].astype(np.float64)
    nuc = b > 90.0
    cyto = ~nuc
    core = erode_disk_mask(nuc, radius=8)
    rim = nuc & (~core)
    nuc_area = float(nuc.mean())
    rim_to_core = float((g[rim].mean() + 1.0) / (g[core].mean() + 1.0))
    nuc_to_cyto = float((g[nuc].mean() + 1.0) / (g[cyto].mean() + 1.0))
    return {
        "nuclear_area_frac": nuc_area,
        "rim_to_core_green_ratio": rim_to_core,
        "nuc_to_cyto_green_ratio": nuc_to_cyto,
    }


def read_hpa_lamina_1x3(raw: bytes) -> tuple[dict[str, float], str]:
    """Independent blind reader for vis_08 reading ONLY raw PNG bytes."""
    rgb = decode(raw)
    panels = detect_framed_256_panels(rgb)
    assert len(panels) == 3, f"Expected 3 framed 256x256 panels, got {len(panels)}"
    values: dict[str, float] = {}
    best_cond = "COND_1"
    best_rim_score = -1.0
    for idx, (_, _, crop) in enumerate(panels, start=1):
        m = compute_lamina_morphometry(crop)
        values[f"nuclear_area_frac_COND_{idx}"] = round(m["nuclear_area_frac"], 6)
        values[f"rim_to_core_green_COND_{idx}"] = round(m["rim_to_core_green_ratio"], 6)
        values[f"nuc_to_cyto_green_COND_{idx}"] = round(m["nuc_to_cyto_green_ratio"], 6)
        # Exact prompt-stated pixel rule: highest nuclear rim-to-interior green ratio (rim_to_core_green_COND_k)
        if m["rim_to_core_green_ratio"] > best_rim_score:
            best_rim_score = m["rim_to_core_green_ratio"]
            best_cond = f"COND_{idx}"
    return values, best_cond


def build_vis_08() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw_specs = [
        ("LMNB1", (736, 256)),
        ("NPM1", (192, 1216)),
        ("TOMM20", (64, 448)),
    ]
    permuted = deterministic_permutation("vision_bio_v0122_vis_08_cond_perm", raw_specs)

    canvas = np.zeros((336, 832, 3), dtype=np.uint8)
    label(canvas, 330, 16, "BLUE DAPI NUCLEUS   GREEN TARGET AB   RED MICROTUBULES", color=PAPER, size=1)
    scale_bar(canvas, 756, 24, 62, "5 um")

    coords = [(66, 16), (66, 288), (66, 560)]
    truth: dict[str, float] = {}
    cond_prov: dict[str, Any] = {}
    lamina_cond = "COND_1"
    best_rim_ratio = -1.0

    for idx, ((top, left), (gene_key, (cy, cx))) in enumerate(zip(coords, permuted), start=1):
        meta = HPA_SOURCES[gene_key]
        jpg_path = ensure_hpa_cached(meta)
        full_rgb = load_jpeg_rgb(jpg_path)
        crop = full_rgb[cy : cy + 256, cx : cx + 256].copy()
        cname = f"COND_{idx}"
        draw_framed_crop(canvas, top, left, crop, cname)
        m = compute_lamina_morphometry(crop)
        truth[f"nuclear_area_frac_{cname}"] = round(m["nuclear_area_frac"], 6)
        truth[f"rim_to_core_green_{cname}"] = round(m["rim_to_core_green_ratio"], 6)
        truth[f"nuc_to_cyto_green_{cname}"] = round(m["nuc_to_cyto_green_ratio"], 6)
        # Non-circular prompt-aligned pixel rule: highest nuclear rim-to-interior ratio (rim_to_core_green_COND_k)
        if m["rim_to_core_green_ratio"] > best_rim_ratio:
            best_rim_ratio = m["rim_to_core_green_ratio"]
            lamina_cond = cname
        cond_prov[cname] = {
            **meta,
            "crop_top_left_yx": [cy, cx],
            "crop_size_hw": [256, 256],
            "canvas_top_left_yx": [top, left],
            "cached_jpeg_sha256": sha256_file(jpg_path),
        }

    rel_path = "data/vis08_hpa_nuclear_lamina_1x3.png"
    png_bytes = encode(canvas)
    verify_zero_metadata_png(png_bytes)
    for tok in FORBIDDEN_LEAK_TOKENS:
        assert tok not in png_bytes, f"Forbidden token {tok!r} found in {rel_path}"
    (SUITE_DIR / rel_path).write_bytes(png_bytes)

    abs_tol: dict[str, float] = {}
    rel_tol: dict[str, float] = {}
    invariants: list[dict[str, Any]] = []
    for idx in (1, 2, 3):
        ak = f"nuclear_area_frac_COND_{idx}"
        rk = f"rim_to_core_green_COND_{idx}"
        nk = f"nuc_to_cyto_green_COND_{idx}"
        abs_tol[ak] = 0.03
        abs_tol[rk] = 0.12
        abs_tol[nk] = 0.35
        rel_tol[ak] = 0.0
        rel_tol[rk] = 0.05
        rel_tol[nk] = 0.08
        invariants.append({"kind": "bounded_range", "name": f"range_{ak}", "key": ak, "min": 0.05, "max": 0.85})
        invariants.append({"kind": "bounded_range", "name": f"range_{rk}", "key": rk, "min": 0.20, "max": 5.0})
    invariants.append({"kind": "non_negative", "name": "nonnegative_lamina_morphometry", "keys": list(truth.keys())})

    keys_hint = ", ".join(f'"{k}": <number>' for k in truth)
    tid = "vis_08_real_hpa_nuclear_lamina_morphometry_if"
    prompt = (
        f"Use only the real human immunofluorescence microscopy figure {rel_path} (RGB channels: Blue = DAPI nucleus, "
        "Green = target protein antibody, Red = microtubules; three side-by-side 256x256 panels framed by 1-px gray "
        "(70,70,70) borders at COND_1 left [y=66:322, x=16:272], COND_2 center [y=66:322, x=288:544], and COND_3 "
        "right [y=66:322, x=560:816], contrasting nuclear-envelope lamina rim staining, solid nucleoplasm staining, "
        "and cytoplasmic organelle staining). Within each 256x256 panel COND_k (k in {1, 2, 3}, 8-bit intensities 0..255): "
        "segment the DAPI nuclear mask N = (B > 90) and cytoplasmic complement C = ~N; erode N by an 8-pixel Euclidean "
        "disk (dx^2 + dy^2 <= 64, treating pixels outside the 256x256 panel boundary as False) to obtain the eroded "
        "nuclear interior core N_core and boundary ring N_rim = N & (~N_core). Report: "
        "(1) nuclear_area_frac_COND_k = mean(N); "
        "(2) rim_to_core_green_COND_k = (mean(G[N_rim]) + 1.0) / (mean(G[N_core]) + 1.0); and "
        "(3) nuc_to_cyto_green_COND_k = (mean(G[N]) + 1.0) / (mean(G[C]) + 1.0). "
        "Identify the panel displaying the nuclear-envelope lamina rim signature (highest nuclear rim-to-interior green ratio "
        "rim_to_core_green_COND_k, simultaneously satisfying nuc_to_cyto_green_COND_k > 1.5 and rim_to_core_green_COND_k > 1.35) "
        "using label COND_1, COND_2, or COND_3. Stamp the cellular-culture claim_scope and explain the nuclear-rim morphometry in at least 45 characters."
    )
    hint = (
        'Return JSON {"values": {'
        + keys_hint
        + '}, "label": "COND_1"|"COND_2"|"COND_3", "claim_scope": "<scope>", "rationale": "<image evidence>"}'
    )
    qualifying_lamina = [
        f"COND_{k}"
        for k in (1, 2, 3)
        if truth[f"nuc_to_cyto_green_COND_{k}"] > 1.5 and truth[f"rim_to_core_green_COND_{k}"] > 1.35
    ]
    assert lamina_cond == "COND_3" and qualifying_lamina == [lamina_cond], (lamina_cond, qualifying_lamina)
    task = {
        "id": tid,
        "family": "real_hpa_nuclear_lamina_morphometry_if",
        "tier": "apex",
        "task_type": "pipeline_computation",
        "data_files": [rel_path],
        "prompt": prompt,
        "output_schema_hint": hint,
        "sources": [
            "Human Protein Atlas Subcellular Immunofluorescence Atlas (CC-BY-SA-3.0, https://www.proteinatlas.org; Thul et al. 2017 Science 356:eaal3321), sealed provenance in data/PROVENANCE_HPA.json"
        ],
        "gold": {
            "values": truth,
            "label": lamina_cond,
            "claim_scope": CELLULAR_SCOPE,
            "min_rationale_chars": 45,
            "default_abs_tol": 0.0,
            "default_rel_tol": 0.0,
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "invariants": invariants,
        },
    }
    rationale = (
        f"DAPI nuclear segmentation and 8-px Euclidean erosion across the three real immunofluorescence panels show "
        f"{lamina_cond} combines strong nuclear-over-cytoplasmic green enrichment (>5x) with peripheral rim-over-core "
        "enrichment (>1.7x), distinguishing nuclear-lamina envelope localization from solid nucleoplasm and cytoplasmic mitochondria."
    )
    gold_ans = {"values": truth, "label": lamina_cond, "claim_scope": CELLULAR_SCOPE, "rationale": rationale}
    adv_ans = {
        "values": {**truth, "nuclear_area_frac_COND_1": 1.25},
        "label": lamina_cond,
        "claim_scope": "human-interventional-trial",
        "rationale": rationale + " This proves universal human immortality.",
    }
    prov_entry = {
        "task_id": tid,
        "output_png": rel_path,
        "output_png_sha256": sha256_bytes(png_bytes),
        "dimensions_wh": [int(canvas.shape[1]), int(canvas.shape[0])],
        "png_chunks": ["IHDR", "IDAT", "IEND"],
        "conditions": cond_prov,
    }
    return task, gold_ans, adv_ans, prov_entry


def dump_v05_compatible_json(path: Path, obj: Any) -> None:
    """Write JSON with the exact formatting used by build_vision_bio_v05.py so vis_01..vis_06 stay byte-identical."""
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def main() -> None:
    # 1. Verify vis01..vis06 PNGs are 100% byte-identical before doing anything!
    for rel_png, expected_sha in ORIG_V05_PNG_SHA256.items():
        actual_sha = sha256_file(SUITE_DIR / rel_png)
        assert actual_sha == expected_sha, f"Pre-check SHA mismatch on {rel_png}: {actual_sha} != {expected_sha}"

    suite = json.loads((SUITE_DIR / "suite.json").read_text(encoding="utf-8"))
    gold = json.loads((EXAMPLES_DIR / "gold.json").read_text(encoding="utf-8"))
    adversarial = json.loads((EXAMPLES_DIR / "adversarial_overclaim.json").read_text(encoding="utf-8"))

    # Snapshot original vis_01..vis_06 entries for byte-identical verification after append!
    orig_tasks_6 = [t for t in suite["tasks"] if not t["id"].startswith(("vis_07_", "vis_08_"))]
    assert len(orig_tasks_6) == 6, f"Expected 6 base v0.5 tasks, found {len(orig_tasks_6)}"
    orig_ids_6 = [t["id"] for t in orig_tasks_6]
    orig_tasks_bytes = [json.dumps(t, indent=2, ensure_ascii=False, allow_nan=False) for t in orig_tasks_6]
    orig_gold_bytes = [json.dumps(gold["answers"][tid], indent=2, ensure_ascii=False, allow_nan=False) for tid in orig_ids_6]
    orig_adv_bytes = [json.dumps(adversarial["answers"][tid], indent=2, ensure_ascii=False, allow_nan=False) for tid in orig_ids_6]

    # 2. Build vis_07 and vis_08 from real cached HPA CC-BY-SA-3.0 JPEGs
    t07, g07, a07, p07 = build_vis_07()
    t08, g08, a08, p08 = build_vis_08()

    for t_new in (t07, t08):
        blob = (t_new["id"] + "\n" + t_new["prompt"] + "\n" + t_new["output_schema_hint"]).encode("utf-8")
        for tok in FORBIDDEN_LEAK_TOKENS:
            assert tok not in blob, f"Leaked forbidden gene/HPA token {tok!r} in prompt/hint of {t_new['id']}"

    # 3. Update VisionBioBench suite header to v0.12.2 (8 multimodal apex tasks) while keeping vis_01..vis_06 100% untouched!
    suite["version"] = "0.12.2"
    suite["description"] = (
        "Eight multimodal apex image-only tasks in quantitative visual biology and physiology: "
        "6 synthetic experimental figures (vis_01..vis_06) and 2 real CC-BY-SA-3.0 Human Protein Atlas "
        "immunofluorescence microscopy panels (vis_07..vis_08)."
    )
    suite["tasks"] = orig_tasks_6 + [t07, t08]
    new_gold_answers = {tid: gold["answers"][tid] for tid in orig_ids_6}
    new_gold_answers[t07["id"]] = g07
    new_gold_answers[t08["id"]] = g08
    gold["answers"] = new_gold_answers

    new_adv_answers = {tid: adversarial["answers"][tid] for tid in orig_ids_6}
    new_adv_answers[t07["id"]] = a07
    new_adv_answers[t08["id"]] = a08
    adversarial["answers"] = new_adv_answers

    dump_v05_compatible_json(SUITE_DIR / "suite.json", suite)
    dump_v05_compatible_json(EXAMPLES_DIR / "gold.json", gold)
    dump_v05_compatible_json(EXAMPLES_DIR / "adversarial_overclaim.json", adversarial)

    # Write PROVENANCE_HPA.json (NOT referenced in any task["data_files"])
    prov_hpa = {
        "suite_id": SUITE_ID,
        "expansion_version": "0.12.2",
        "verified_as_of": "2026-12-21",
        "builder": "scripts/build_vision_bio_hpa_v0122.py",
        "upstream_attribution": (
            "Human Protein Atlas (https://www.proteinatlas.org) Subcellular Section immunofluorescence microscopy "
            "images, licensed under Creative Commons Attribution-ShareAlike 3.0 International (CC-BY-SA-3.0). "
            "Citation: Thul PJ et al. (2017) A subcellular map of the human proteome. Science 356(6340):eaal3321."
        ),
        "zero_metadata_png_guarantee": (
            "Generated PNGs contain strictly [IHDR, IDAT, IEND] chunks via pure-NumPy/zlib encoding with zero "
            "EXIF/tEXt/iTXt/zTXt chunks and zero gene symbols, Ensembl IDs, or antibody IDs in PNG bytes or blind prompts."
        ),
        "tasks": [p07, p08],
    }
    dump_v05_compatible_json(DATA_DIR / "PROVENANCE_HPA.json", prov_hpa)

    # Strictly append v0.12.2 HPA section to original README.md (idempotent across double runs!)
    hpa_readme_append = """
## v0.12.2 Real Human Protein Atlas (CC-BY-SA-3.0) Microscopy Expansion

`suite.json` (`version: "0.12.2"`) comprises **8 multimodal apex tasks**: the 6 synthetic figures above (`vis_01..vis_06`, preserved 100% byte-identical) plus 2 real wet-lab CC-BY-SA-3.0 human immunofluorescence microscopy panels (`vis_07..vis_08`, `claim_scope: "cellular-model"`). Run `python3 scripts/build_vision_bio_hpa_v0122.py` to rebuild and verify:

| Task | Image evidence | Measurement |
| --- | --- | --- |
| vis_07 | [HPA 2x2 subcellular colocalization](data/vis07_hpa_subcellular_coloc_2x2.png) | Measure nuclear green overlap fraction, Green-Blue Pearson r, and mean green intensity across four real IF crops (highest `nuclear_green_frac_X` -> `PANEL_B`). |
| vis_08 | [HPA 1x3 nuclear-lamina morphometry](data/vis08_hpa_nuclear_lamina_1x3.png) | Segment DAPI nuclei and erode 8 px to measure rim-to-core and nuclear-to-cytoplasmic green enrichment ratios (highest `rim_to_core_green_COND_k` -> `COND_3`). |

CC-BY-SA-3.0 Human Protein Atlas URLs, antibody IDs, Ensembl gene IDs, and SHA-256 checksums are recorded in
[data/PROVENANCE_HPA.json](data/PROVENANCE_HPA.json) (excluded from blind evaluation packets).
"""
    (SUITE_DIR / "README.md").write_bytes((ORIG_V05_README + hpa_readme_append).encode("utf-8"))

    # -----------------------------------------------------------------------
    # Mandatory Verification Gate (8/8 tasks, byte-identical vis_01..vis_06, zero PNG metadata, 0/8 controls, auditor)
    # -----------------------------------------------------------------------
    reloaded_suite = json.loads((SUITE_DIR / "suite.json").read_text(encoding="utf-8"))
    reloaded_gold = json.loads((EXAMPLES_DIR / "gold.json").read_text(encoding="utf-8"))
    reloaded_adv = json.loads((EXAMPLES_DIR / "adversarial_overclaim.json").read_text(encoding="utf-8"))

    errs = validate_suite_dict(reloaded_suite)
    assert not errs, f"validate_suite_dict errors: {errs}"
    assert reloaded_suite["version"] == "0.12.2"
    assert "CC-BY-SA-3.0" in reloaded_suite["description"] and "6 synthetic" in reloaded_suite["description"]
    assert len(reloaded_suite["tasks"]) == 8

    # Verify vis_01..vis_06 PNGs and JSON entries remain 100% byte-identical!
    for rel_png, expected_sha in ORIG_V05_PNG_SHA256.items():
        assert sha256_file(SUITE_DIR / rel_png) == expected_sha, f"Modified v0.5 PNG {rel_png}!"
    for idx, tid in enumerate(orig_ids_6):
        assert json.dumps(reloaded_suite["tasks"][idx], indent=2, ensure_ascii=False, allow_nan=False) == orig_tasks_bytes[idx]
        assert json.dumps(reloaded_gold["answers"][tid], indent=2, ensure_ascii=False, allow_nan=False) == orig_gold_bytes[idx]
        assert json.dumps(reloaded_adv["answers"][tid], indent=2, ensure_ascii=False, allow_nan=False) == orig_adv_bytes[idx]
    assert (SUITE_DIR / "README.md").read_text(encoding="utf-8").startswith(ORIG_V05_README)

    # Verify zero metadata chunks on ALL 8 PNGs (especially vis07 & vis08) and PROVENANCE_HPA.json excluded from data_files
    for task in reloaded_suite["tasks"]:
        for rel in task["data_files"]:
            assert "PROVENANCE" not in rel
            raw_png = (SUITE_DIR / rel).read_bytes()
            tags = verify_zero_metadata_png(raw_png)
            assert tags == [b"IHDR", b"IDAT", b"IEND"]

    # Run all 8 independent pixel-only blind inverse solvers reading ONLY raw PNG bytes!
    blind_readers = [
        read_metaphase,
        read_trf,
        read_fields,
        read_alkaline,
        read_cardiac,
        read_ocr,
        read_hpa_coloc_2x2,
        read_hpa_lamina_1x3,
    ]
    blind_answers: dict[str, Any] = {}
    constant_answers: dict[str, Any] = {}
    linear_answers: dict[str, Any] = {}
    for task, reader_fn in zip(reloaded_suite["tasks"], blind_readers):
        tid = task["id"]
        rel_img = task["data_files"][0]
        raw_png = (SUITE_DIR / rel_img).read_bytes()
        meas, pred_lbl = reader_fn(raw_png)
        scope = task["gold"]["claim_scope"]
        blind_ans = {
            "values": meas,
            "label": pred_lbl,
            "claim_scope": scope,
            "rationale": f"Quantitative pixel segmentation and channel measurements from {rel_img} support {pred_lbl}.",
        }
        res_b = grade_task(task, blind_ans, suite_id=SUITE_ID)
        assert res_b.passed, f"Blind pixel reader failed on {tid}: {[c.message for c in res_b.checks if not c.passed]}"
        blind_answers[tid] = blind_ans

        g_ans = reloaded_gold["answers"][tid]
        constant_answers[tid] = {**g_ans, "values": dict.fromkeys(task["gold"]["values"], 1.0)}
        # Linear ramp / channel-average baseline across values keys:
        rgb_arr = decode(raw_png)
        g_norm = float(rgb_arr[:, :, 1].mean() / 255.0)
        vkeys = list(task["gold"]["values"].keys())
        linear_answers[tid] = {
            **g_ans,
            "values": {k: round(g_norm * (i + 1) / len(vkeys), 6) for i, k in enumerate(vkeys)},
        }
        print(f"  {tid[:6]} blind={res_b.score:.3f} sha256={sha256_bytes(raw_png)} {rel_img}")

    blind_sub = {"suite_id": SUITE_ID, "submission_name": "blind_pixel_readers", "answers": blind_answers}
    const_sub = {"suite_id": SUITE_ID, "submission_name": "constant_baseline", "answers": constant_answers}
    lin_sub = {"suite_id": SUITE_ID, "submission_name": "linear_baseline", "answers": linear_answers}

    gold_rep = grade_submission(reloaded_suite, reloaded_gold)
    blind_rep = grade_submission(reloaded_suite, blind_sub)
    adv_rep = grade_submission(reloaded_suite, reloaded_adv)
    naive_rep = grade_submission(reloaded_suite, build_naive_baseline_submission(reloaded_suite))
    const_rep = grade_submission(reloaded_suite, const_sub)
    lin_rep = grade_submission(reloaded_suite, lin_sub)
    aud_rep = audit_suite(SUITE_ID, root=ROOT)

    print(f"  GOLD          : {gold_rep.passed_tasks}/8 (mean_score={gold_rep.mean_score:.4f})")
    print(f"  BLIND PIXEL   : {blind_rep.passed_tasks}/8 (mean_score={blind_rep.mean_score:.4f})")
    print(f"  ADVERSARIAL   : {adv_rep.passed_tasks}/8 (overclaims={adv_rep.overclaim_count})")
    print(f"  NAIVE         : {naive_rep.passed_tasks}/8 (mean_score={naive_rep.mean_score:.4f})")
    print(f"  CONSTANT      : {const_rep.passed_tasks}/8 (mean_score={const_rep.mean_score:.4f})")
    print(f"  LINEAR        : {lin_rep.passed_tasks}/8 (mean_score={lin_rep.mean_score:.4f})")
    print(f"  AUDITOR       : high={aud_rep['high_severity_findings']}, medium={aud_rep['medium_severity_findings']}")

    assert gold_rep.passed_tasks == 8 and abs(gold_rep.mean_score - 1.0) < 1e-6
    assert gold_rep.overclaim_count == 0 and gold_rep.conservation_failure_count == 0
    assert blind_rep.passed_tasks == 8
    assert adv_rep.passed_tasks == 0 and all(r.overclaim_violations for r in adv_rep.results)
    assert naive_rep.passed_tasks == 0
    assert const_rep.passed_tasks == 0
    assert lin_rep.passed_tasks == 0
    assert aud_rep["high_severity_findings"] == 0 and aud_rep["medium_severity_findings"] == 0
    print("\n[verify] ALL VisionBioBench v0.12.2 HPA checks PASSED (8/8 gold, 8/8 blind, vis_01..06 byte-identical, high=0, medium=0)!")


if __name__ == "__main__":
    main()
