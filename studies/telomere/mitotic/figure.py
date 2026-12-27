"""Locate the six series in Fig. 5c and check passage mapping against Fig. 5d."""

import os
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.signal import correlate2d

from .sources import h

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC5763576.1/PMC5763576.1.pdf"
PDF = "29166565d8edeb8613a2cb11915484ba93f275d30a7612f4fa44e4f7f9a659a0"


def source(root, download=False):
    p = root / "oja.pdf"
    if p.is_symlink() or root.stat().st_mode & 0o077:
        raise ValueError("Use private cache")
    if download and not p.exists():
        with NamedTemporaryFile(dir=root, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(URL, timeout=120) as r:
                tmp.write_bytes(r.read(4000000))
            if h.digest(tmp) != PDF:
                raise ValueError("Figure source changed")
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
    if h.digest(p) != PDF:
        raise ValueError("Figure source changed")
    # This exact publication uses an unpredicted RGB Flate stream for Fig. 5.
    raw = p.read_bytes()
    off = raw.index(b"stream\n", raw.index(b"\n221 0 obj\n")) + 7
    return np.frombuffer(
        zlib.decompress(raw[off : off + 354369]), dtype=np.uint8
    ).reshape(984, 1420, 3)


def points(img):
    colors = np.array(
        [
            [248, 5, 5],
            [4, 125, 5],
            [4, 5, 175],
            [7, 117, 141],
            [238, 96, 6],
            [205, 0, 82],
        ]
    )
    y, x = np.mgrid[-9:10, -9:10]
    circle = x * x + y * y
    triangle = (y <= 5) & (np.abs(x) <= (y + 7) * 0.55)
    shapes = [
        circle <= 39,
        np.maximum(abs(x), abs(y)) <= 6,
        triangle,
        triangle[::-1],
        abs(x) + abs(y) <= 6,
        (circle >= 33) & (circle <= 73),
    ]
    passages = [[1, 3, 5, 7], [1, 3], [1, 3], [1, 3, 5], [1, 3, 4, 5], [1, 3, 5, 7, 8]]
    for i, (ps, shape, color) in enumerate(zip(passages, shapes, colors, strict=True)):
        patch = img[550:870, 120:1300].astype(float)
        prob = np.exp(-np.sum((patch - color) ** 2, axis=2) / 4000)
        score = correlate2d(prob, shape.astype(float), mode="same")
        coords = []
        for p in ps:
            x0 = round(833 + 62.1 * (p - 1)) - 120
            col = score[:, x0 - 3 : x0 + 4].max(axis=1)
            dy = np.argmax(col)
            # The magenta and orange starting markers in panel d are
            # hidden by the green square. Locate their first peaks in c.
            hidden = p == 1 and i in (4, 5)
            width = 20 if (p == 3 and i == 3) else 4  # triangle vs error-bar cap
            lo = 0 if hidden else max(0, dy - width)
            chunk = score[:140, :110] if hidden else score[lo : dy + width + 1, :495]
            yy, xx = np.unravel_index(chunk.argmax(), chunk.shape)
            yy += lo
            coords.append([p, xx + 120, yy + 550, np.nan if hidden else yy - dy])
        yield i, np.asarray(coords, dtype=float)


X_UNIT = 30 / (631.5 - 190.5)
Y_UNIT = 3 / (845 - 536)


def traces(root):
    rows = []
    for i, coords in points(source(root)):
        p, x, y, _ = coords.T
        if np.any(np.diff(x) <= 0) or np.any((y < 535) | (y > 846)):
            raise ValueError("Unexpected marker positions")
        rows.append((i, np.c_[p, 20 + (x - 190.5) * X_UNIT, 9 - (y - 536) * Y_UNIT]))
    return rows
