"""Read published scatter plots in PMC4479406. No named or ordered joins."""

from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.signal import correlate

_CDN = "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/3592/4479406/"
STRESS = {
    "stress3.jpg": (
        _CDN + "99b0954cbfc7/nihms-652832-f0003.jpg",
        "8d1c27ae4b5e484abeaaa6330d60cdbb6acb30b21ea4bb54bad3bfe26784b6e3",
    ),
    "stress4.jpg": (
        _CDN + "c2ac25c832c4/nihms-652832-f0004.jpg",
        "358a12513c0cbd7ffb323ac3e2639fde8266f2780090a832421e86a2f2bb8177",
    ),
    "stress5.jpg": (
        _CDN + "b42fbc1d1f7b/nihms-652832-f0005.jpg",
        "61eaf2c5da4aa953ec38c6e3264c48d703b6e39a2c94fa1777f04af4479a5df0",
    ),
    "stress6.jpg": (
        _CDN + "5fc448255ebb/nihms-652832-f0006.jpg",
        "8cef12ea492dc810522b142552118fe20b5458bed126ada68f0022e56989020a",
    ),
}

# X tick centers, Y tick centers and plot interiors, A (CD14+) then B (CD14−).
# Coordinates count from the top-left pixel center at (0, 0).
_AXES = {
    3: (
        (
            [138.5, 212.5, 287.5, 361.5],
            [68, 102.5, 137.5, 172.5, 207.5, 242.5, 277.5],
            (87, 376, 56, 288),
        ),
        (
            [465.5, 540.5, 615.5, 690.5],
            [67.5, 102.5, 137.5, 172.5, 207.5, 242.5, 277],
            (414, 705, 56, 288),
        ),
    ),
    4: (
        (
            [97.5, 140.5, 184.5, 227.5, 271.5, 315, 358.5],
            [67.5, 101.5, 135.5, 169.5, 203.5, 238, 272.5],
            (83, 373, 56, 283),
        ),
        (
            [415, 458.5, 502, 545.5, 589.5, 633, 676.5],
            [67.5, 101.5, 135.5, 170, 204.5, 238.5, 272.5],
            (401, 691, 56, 284),
        ),
    ),
    5: (
        (
            [102.5, 145.5, 188.5, 231.5, 273.5, 316.5, 359.5],
            [65.5, 117.5, 169.5, 220.5, 272.5],
            (89, 373, 55, 284),
        ),
        (
            [423.5, 466.5, 509, 551.5, 594.5, 637.5, 680.5],
            [66.5, 118.5, 170.5, 222, 273.5],
            (410, 695, 55, 285),
        ),
    ),
    6: (
        (
            [104.5, 154.5, 205.5, 255.5, 305.5, 356.5],
            [66, 117.5, 168.5, 220.5, 272],
            (91, 370, 55, 282),
        ),
        (
            [424, 475.5, 526.5, 578, 629.5, 681.5],
            [66.5, 118, 170, 222, 274],
            (410, 695, 55, 285),
        ),
    ),
}

_X = {3: [2, 4, 6, 8], 4: range(-4, 3), 5: range(-4, 3), 6: range(1, 7)}
_Y = {
    3: range(2, -5, -1),
    4: range(10, -21, -5),
    5: range(20, -21, -10),
    6: range(20, -21, -10),
}


def _centers(blob):
    with Image.open(BytesIO(blob)) as im:
        if im.size != (735, 363) or im.mode != "L":
            raise ValueError("Unexpected scatterplot format")
        darkness = 1 - np.asarray(im, dtype=float) / 255
    dy, dx = np.mgrid[-7:8, -7:8]
    ring = np.exp(-((np.hypot(dy, dx) - 4.4) ** 2) / 1.7)
    ring -= ring.mean()
    score = correlate(darkness, ring / np.linalg.norm(ring), mode="same")
    return np.where((score >= 2.6) & (score == maximum_filter(score, size=5)))


def _panel(i, centers, axis):
    xticks, yticks, (left, right, top, bottom) = axis
    y, x = centers
    keep = (left < x) & (x < right) & (top < y) & (y < bottom)
    if np.sum(keep) != (17 if i >= 5 else 22):
        raise ValueError("Published point count not recovered")
    xx = np.polyval(np.polyfit(xticks, _X[i], 1), x[keep])
    yy = np.polyval(np.polyfit(yticks, _Y[i], 1), y[keep])
    return np.column_stack((yy, xx))


def load(root):
    """Return {3: (plus, minus), ...}, each array in [y, x] order.

    3: change in telomere MFI index, baseline index.
    4: change in BSI-18 global score, change in telomere MFI index.
    5: change in %CD45RA, change in telomere MFI index.
    6: change in %CD45RA, baseline telomere MFI index.
    The order of points has no meaning within or across panels.
    """
    data = {}
    for i, axes in _AXES.items():
        filename = f"stress{i}.jpg"
        blob = (root / filename).read_bytes()
        if sha256(blob).hexdigest() != STRESS[filename][1]:
            raise ValueError("Unexpected scatterplot digest")
        centers = _centers(blob)
        data[i] = tuple(_panel(i, centers, axis) for axis in axes)
    return data
