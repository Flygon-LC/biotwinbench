"""Match Oja et al. Fig. 2a culture days to Fig. 5c–d telomere measurements.

https://pmc.ncbi.nlm.nih.gov/articles/PMC5763576/#Fig2
The published growth markers, ordered left to right after the origin, start
at passage zero. Index by symbol and passage before comparing PD coordinates.
"""

import zlib
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import correlate2d, find_peaks

from ..mitotic import figure

DAY_PIXEL = 100 / (585 - 100.5)
PD_PIXEL = 50 / (349.5 - 39.5)


def _growth(raw):
    # Object 156 in this pinned PDF is a Flate-encoded RGB image of Fig. 2.
    if sha256(raw).hexdigest() != figure.PDF:
        raise ValueError("Figure source changed")
    off = raw.index(b"stream\n", raw.index(b"\n156 0 obj\n")) + 7
    rgb = np.frombuffer(zlib.decompress(raw[off : off + 977955]), dtype=np.uint8)
    patch = rgb.reshape(697, 1420, 3)[:340, 112:570].astype(float)
    y, x = np.mgrid[-8:9, -8:9]
    radius2 = x**2 + y**2
    triangle = (y <= 5) & (abs(x) <= (y + 6) * 0.56)
    # Legend order, marker template and number of visible events after the origin.
    symbols = [
        ((248, 5, 5), radius2 <= 35, 8),
        ((4, 125, 5), np.maximum(abs(x), abs(y)) <= 6, 6),
        ((4, 5, 175), triangle, 6),
        ((7, 117, 141), triangle[::-1], 7),
        (None, abs(x) + abs(y) <= 6, 8),
        ((205, 0, 82), (radius2 >= 21) & (radius2 <= 60), 10),
    ]
    curves = []
    for color, mask, count in symbols:
        if color is None:
            # The teal triangles obscure much of the first orange diamonds.
            # Detect their exposed edges by channel contrast.
            red, green, blue = np.moveaxis(patch, -1, 0)
            weight = ((red - green > 30) & (green - blue > 15)).astype(float)
        else:
            weight = np.exp(-np.sum((patch - color) ** 2, axis=2) / 4000)
        score = correlate2d(weight, mask.astype(float), mode="valid")
        peaks, _ = find_peaks(
            score.max(axis=0),
            height=10 if color is None else 35,
            distance=20,
            prominence=4,
        )
        if len(peaks) != count:
            raise ValueError("Unexpected Fig. 2a marker count")
        # Add back the crop offset and half the template width. Keep fractional
        # days. Ordering by x separates the last two points on the magenta plateau.
        days = (peaks + 112 + 8 - 100.5) * DAY_PIXEL
        pd = (349.5 - (score[:, peaks].argmax(axis=0) + 8)) * PD_PIXEL
        curves.append(np.c_[days, pd])
    return curves


def _read(root, download):
    root = Path(root).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Keep data outside the checkout")
    if download:
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        figure.source(root, download=True)
    telomeres = figure.traces(root)
    curves = _growth((root / "oja.pdf").read_bytes())
    rows, errors = [], []
    for i, a in telomeres:
        passage, pd, kb = a.T
        days, check_pd = curves[i][passage.astype(int)].T
        if np.any(np.diff(days) <= 0) or np.any(kb <= 0):
            raise ValueError("Invalid Oja measurements")
        errors.extend(abs(pd - check_pd))
        rows.append((i, np.c_[days, pd, np.log(kb), np.full(len(a), np.nan)]))
    if len(errors) != 20 or not np.all(np.array(errors) < 2 * PD_PIXEL):
        raise ValueError("Oja growth and telomere panels disagree")
    return rows, {
        "growth_markers": sum(map(len, curves)),
        "matched_markers": len(errors),
        "series": len(rows),
        "series_with_three_or_more": sum(len(a) >= 3 for _, a in rows),
        "days_per_pixel": DAY_PIXEL,
        "max_abs_pd_difference": float(max(errors)),
    }


def traces(root, download=False):
    """Return (series index, [day, cumulative PD, log kbp, missing mtDNA]) pairs."""
    return _read(root, download)[0]


def checks(root, download=False):
    """Report only aggregate digitization and matching diagnostics."""
    return _read(root, download)[1]
