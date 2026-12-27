"""Figure 3, Alter et al. Extract drawn line endpoints only, no clinical IDs or ages."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader
from scipy import ndimage, optimize

_DIGEST = "32b7602f98936bea650d044658a169c289a1f8cfbffe62929db2933574a68ebc"


def _segments(c, x, band, threshold=0):
    # Restrict to the strip with the longitudinal segments. Exclude the upper
    # dashed blue and suppress the thin horizontal grid in the black layer.
    C, M, Y, K = np.moveaxis(c[255:379, x + 9 : x + 520].astype(float), 2, 0)
    mask = (
        (M > 180 + threshold) & (Y < 150) & (C < 20),
        (C > 130 + threshold) & (M < 80) & (Y > 150),
        (C > 75 + threshold) & (M < 25) & (Y < 50),
        (C > 155 + threshold) & (M > 125) & (Y < 25),
        K > 165 + threshold,
    )[band]
    if band == 4:
        mask = ndimage.binary_opening(mask, np.ones((2, 2)))
    if band == 3:
        mask[:54] = False
    lab, _ = ndimage.label(mask, np.ones((3, 3)))
    parts = [
        np.argwhere(lab == j + 1)[:, ::-1]
        for j, s in enumerate(ndimage.find_objects(lab))
        if s[1].stop - s[1].start > 5 and np.count_nonzero(lab[s] == j + 1) > 15
    ]
    parts.sort(key=lambda a: a[:, 0].min())
    runs = []
    for xy in parts:
        # L blue panel: distinct lines overlap in x. The shorter detached
        # fragment belongs to the second line and is split off by a red dash.
        if band == 3 and x == 766:
            if len(xy) < 60:
                continue
            runs.append(xy)
        elif runs and xy[:, 0].min() - runs[-1][:, 0].max() < 12:
            runs[-1] = np.concatenate([runs[-1], xy])
        else:
            runs.append(xy)
    if band == 3 and x == 766:
        if len(runs) != 2:
            raise ValueError("Unexpected blue line count")
        tiny = [v for v in parts if len(v) < 60]
        for v in tiny:
            near = []
            for q in runs:
                line = np.polyfit(q[:, 0], q[:, 1], 1)
                near.append(abs(v[:, 1].mean() - np.polyval(line, v[:, 0].mean())))
            j = np.argmin(near)
            runs[j] = np.vstack([runs[j], v])
    return runs


def _bounds(pts):
    a, b = pts[:, 0].min() + 1.5, pts[:, 0].max() - 1.5
    return np.array([a, b])


def _fit(points, ab, radius=2.05):
    """Fit one or two round-ended strokes against their thresholded pixel mask."""
    pts = np.vstack(points)
    x, y = pts.T
    xx, yy = np.meshgrid(
        np.arange(min(x) - 3, max(x) + 4), np.arange(min(y) - 3, max(y) + 4)
    )
    ink = np.zeros(xx.shape)
    ink[y - yy.min(), x - xx.min()] = 1
    xx, yy = xx.ravel(), yy.ravel()

    def residual(z):
        dist = np.full(len(xx), np.inf)
        for (x0, x1), (y0, y1) in zip(ab, z.reshape(-1, 2)):
            dx, dy = x1 - x0, y1 - y0
            t = np.clip(
                ((xx - x0) * dx + (yy - y0) * dy) / (dx * dx + dy * dy), 0.0, 1.0
            )
            dist = np.minimum(dist, np.hypot(xx - x0 - t * dx, yy - y0 - t * dy))
        return np.clip(radius + 0.6 - dist, 0, 1.2) / 1.2 - ink.ravel()

    initial = []
    for j, (x0, x1) in enumerate(ab):
        if len(ab) == 1:
            start = np.polyval(np.polyfit(x, y, 1), [x0, x1])
        else:
            # In the merged blue pair use the two exposed ends, and fit the
            # other end from the lower (first) or upper (second) ink boundary.
            q = np.arange(int(x0) + 1, int(x1))
            side = [(max if j == 0 else min)(y[x == i]) for i in q]
            start = np.polyval(np.polyfit(q, side, 1), [x0, x1]) + (
                -1.5 if j == 0 else 1.5
            )
        initial.extend(start)
    z = optimize.least_squares(residual, initial, loss="soft_l1", f_scale=0.35).x
    support = np.mean((residual(z) + ink.ravel())[ink.ravel() > 0] > 0.25)
    if support < 0.82:
        raise ValueError("Poor stroke fit")
    return z.reshape(-1, 2), support


def _read(root):
    p = PdfReader(Path(root) / "alter.pdf").pages[6]
    for key in ("/Fm30", "/Fm31", "/Im14"):
        p = p["/Resources"]["/XObject"][key]
    raw = p.get_data()
    if (p["/Width"], p["/Height"]) != (2015, 996) or sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("Figure 3 source changed")
    return np.asarray(Image.frombytes("CMYK", (2015, 996), raw))


def _extract(c, radius=2.05, threshold=0, dx=0):
    cells = []
    blocks = []
    ds = []
    support = []
    for k, n in enumerate([2, 2, 2, 2, 1]):
        gr, ly = (_segments(c, x, k, threshold) for x in [90, 766])
        if len(ly) != n or len(gr) != (1 if k == 3 else n):
            raise ValueError("Unexpected stroke count")
        bl = np.array([_bounds(q) for q in ly])
        bg = np.array([_bounds(q) for q in gr])
        # Figure has a common x axis. Compare only graphical anchor locations
        # between corresponding panels. Never infer an age from a position.
        if k == 3:
            ds.extend([bl[0, 0] - bg[0, 0], bl[1, 1] - bg[0, 1]])
            bg = bl.copy()
        else:
            # One beginning in L sits underneath a dashed reference stroke.
            # Transfer the matching unobstructed x anchor from G, retaining
            # the L slope and height. All other control anchors must agree.
            if k == 0:
                if not 4 <= bl[1, 0] - bg[1, 0] <= 8:
                    raise ValueError("Unexpected reference occlusion")
                bl[1, 0] = bg[1, 0]
            ds.extend((bl - bg).ravel())
        if n == 2 and np.min(np.diff(bl, axis=0)) < 8:
            raise ValueError("Unclear within-color ordering")
        l = [_fit([q], [b + dx], radius) for q, b in zip(ly, bl)]
        g = (
            [_fit(gr, bg + dx, radius)]
            if k == 3
            else [_fit([q], [b + dx], radius) for q, b in zip(gr, bg)]
        )
        support.extend(s for _, s in l + g)
        cells.extend(
            np.column_stack(
                [np.vstack([e for e, _ in v])[:, j] for j in (0, 1) for v in [l, g]]
            )
        )
        blocks.extend([k] * n)
    # Ticks read from the printed 14, 12, ..., 0 kb grid on both panels.
    ticks = np.array([98, 146, 193, 239.5, 288, 334.5, 381, 428])
    scale = np.polyfit(ticks, np.arange(14, -1, -2), 1)
    values = np.polyval(scale, np.asarray(cells) + 255)
    return values, np.array(blocks), np.array(ds), min(support)


def load(root: Path):
    """Return approximate [early L, early G, late L, late G] in kb and family codes."""
    values, blocks, deltas, _ = _extract(_read(root))
    if np.max(abs(deltas)) > 1 or values.shape != (9, 4):
        raise ValueError("Panel anchor mismatch")
    return values, blocks
