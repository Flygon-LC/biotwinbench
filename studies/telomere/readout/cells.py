"""Read the published Figure 5B–C in Ratts & Weng (2012), DOI 10.3389/fimmu.2012.00271.

Figure 5B and C pair CD4 and CD8 trajectories by the same marker within
each column. Six frequent donors contributed samples at uneven intervals
over 3–5 years. Axes span 0–60 months and 4–12 kb, converted by the authors
from fluorescence. The chart omits exact collection dates. We use the two
crowded open triangles near month 6 in plotted order and allow a 0.65
month horizontal discrepancy (about 4 pixels) for aligning visits.

The ±2 pixel diagnostic (~0.073 kb) explores reading uncertainty only.
This extrapolation of twin weights across cell types is exploratory.
"""

from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
from pypdf import PdfReader

URL = "https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2012.00271/pdf"
PDF_SHA256 = "2e0270a20bb52b0f8016e35be1cbd95613e12c5ee6ef56c45d839496c32f3d89"
IMAGE_SHA256 = "50759a3e099f246d481fae4467918b4b93c109137c9f33978aa02293ab20063c"

# Plot boxes in the embedded raster, coordinates from the upper left.
# Each entry holds paired B then C panels. Each panel specifies 0 and 60
# months, 12 and 4 kb, then x positions of the first two and last common
# markers. No y measurements are supplied. Matching uses horizontal position
# within corresponding axes, without interpolating any missing visits.
_PANELS = (
    ((163, 547, 542, 763, (163, 290, 476)), (164, 547, 1393, 1613, (164, 290, 476))),
    ((600, 981, 541, 762, (768, 782, 927)), (604, 985, 1394, 1614, (772, 785, 932))),
    ((165, 547, 795, 1014, (165, 382, 448)), (160, 541, 1645, 1864, (160, 377, 442))),
    ((602, 983, 796, 1015, (680, 693, 884)), (600, 982, 1644, 1863, (679, 692, 883))),
    ((168, 549, 1045, 1265, (168, 213, 423)), (163, 544, 1907, 2127, (163, 209, 419))),
    ((602, 983, 1046, 1267, (602, 641, 849)), (598, 980, 1906, 2126, (598, 640, 846))),
)


def _marker(shape, hollow):
    y, x = np.mgrid[-11:12, -11:12]
    distance = (
        np.maximum(abs(x), abs(y)) - 8,
        abs(x) + abs(y) - 8.5,
        np.maximum(y - 8, (2 * abs(x) - y - 9) / 2),
    )[shape]
    mask = abs(distance) <= 1 if hollow else distance <= 0
    return mask - mask.mean()


def _center(ink, x, top, bottom, template):
    # Compare the ideal marker with a vertical strip. Adjacent traces, the
    # vertical axis and box edges can obscure parts of the outline.
    strip = ink[top + 35 : bottom - 5, x - 13 : x + 14]
    patches = np.lib.stride_tricks.sliding_window_view(strip, template.shape)
    contrast = np.einsum("ijkl,kl->ij", patches, template)
    variance = patches.var(axis=(-2, -1)) * template.size
    score = contrast / np.sqrt(np.maximum(variance, 1) * np.sum(template**2))
    row, col = np.unravel_index(score.argmax(), score.shape)
    other = score[abs(np.arange(len(score)) - row) > 5]
    peak = score[row, col]
    if peak < 0.45 or peak - other.max() < 0.12 or row in (0, len(score) - 1):
        raise ValueError("Weak or ambiguous marker match")
    # Interpolate the local maximum of vertical contrast between pixel rows.
    before, after = score[row - 1, col], score[row + 1, col]
    offset = (after - before) / (2 * (2 * peak - before - after))
    return x + int(col) - 2, top + 35 + template.shape[0] // 2 + row + offset


def _tick(line, seed):
    """Center of a dark tick near an approximate coordinate."""
    hits = np.flatnonzero(line[seed - 4 : seed + 5] > 0.44)
    if len(hits) not in (3, 4) or np.any(np.diff(hits) != 1):
        raise ValueError("Unrecognized tick geometry")
    return seed - 4 + hits.mean()


def _extract(pdf):
    """Read kb and each panel’s vertical scale in kb per pixel."""
    if sha256(pdf).hexdigest() != PDF_SHA256:
        raise ValueError("Unexpected publisher PDF")
    page = PdfReader(BytesIO(pdf)).pages[5]
    data = page["/Resources"]["/XObject"]["/Im1"].get_data()
    if sha256(data).hexdigest() != IMAGE_SHA256:
        raise ValueError("Unexpected Figure 5 raster")
    with Image.open(BytesIO(data)) as image:
        if image.size != (1000, 2228):
            raise ValueError("Unexpected image dimensions")
        ink = 1 - np.asarray(image.convert("L"), dtype=float) / 255
    out = np.empty((6, 3, 2))
    scale = np.empty((6, 1, 2))
    for i, panels in enumerate(_PANELS):
        marker = _marker(i // 2, i % 2)
        times = []
        for j, (left, right, top, bottom, xs) in enumerate(panels):
            coords = np.array([_center(ink, x, top, bottom, marker) for x in xs])
            x, y = coords.T
            # Locate tick centers independently on each panel.
            x0 = _tick(ink[bottom + 3], left)
            x60 = _tick(ink[bottom + 3], right)
            y12 = _tick(ink[:, left - 6], top)
            y4 = _tick(ink[:, left + 25], bottom)
            times.append((x - x0) * 60 / (x60 - x0))
            scale[i, 0, j] = 8 / (y4 - y12)
            out[i, :, j] = 4 + (y4 - y) * scale[i, 0, j]
        if np.any(np.diff(times, axis=1) <= 0) or max(abs(times[0] - times[1])) > 0.65:
            raise ValueError("Non-ordered or unmatched visits")
    if not np.all((4 < out) & (out < 12)):
        raise ValueError("Marker outside plotted range")
    return out, scale


def reads(pdf: bytes) -> np.ndarray:
    """Return kb [six series, first two and last common visits, CD4 and CD8]."""
    return _extract(pdf)[0]


def _ridge_mse(x, y):
    """Leave one donor out. Batch axes keep cell types and refits separate."""
    n = y.shape[-1]
    loss = np.zeros(y.shape[:-1])
    for i in range(n):
        train = np.arange(n) != i
        a, b = x[..., train, :], y[..., train]
        mu, sd = a.mean(-2), a.std(-2)
        sd = np.where(sd < 1e-12, 1.0, sd)
        z = (a - mu[..., None, :]) / sd[..., None, :]
        zt = z.swapaxes(-1, -2)
        center = b.mean(-1)
        rhs = zt @ (b - center[..., None])[..., None]
        beta = np.linalg.solve(zt @ z + np.eye(x.shape[-1]), rhs)[..., 0]
        pred = center + (((x[..., i, :] - mu) / sd) * beta).sum(-1)
        loss += (pred - y[..., i]) ** 2
    return loss / n


def _losses(kb, own_weight):
    """Fit all five rules to log lengths. Average losses over donors only."""
    log = np.moveaxis(np.log(kb), -1, -3)  # [..., type, donor, visit]
    own = log[..., :2]
    other = own[..., ::-1, :, :]
    a, b = own.mean(-1, keepdims=True), other.mean(-1, keepdims=True)
    features = {
        "own_mean": a,
        "blend": own_weight * a + (1 - own_weight) * b,
        "equal_mix": (a + b) / 2,
        "own_free": own,
        "all_free": np.concatenate((own, other), axis=-1),
    }
    return {key: _ridge_mse(x, log[..., 2]) for key, x in features.items()}


def _gain(mse, base):
    """Positive means lower mean squared error for the fixed-weight blend."""
    if np.any(mse[base] <= 0):
        raise ValueError("Undefined relative gain against zero error")
    return 100 * (1 - mse["blend"] / mse[base])


_BASES = ("own_mean", "equal_mix")


def _summary(mse):
    return {
        "rmse_log_kb": {key: float(np.sqrt(v)) for key, v in mse.items()},
        "blend_gain_pct": {base: float(_gain(mse, base)) for base in _BASES},
    }


def _bounds(kb, own_weight, quantiles):
    """Each replicate refits all donor-out folds on the perturbed panel."""
    losses = _losses(kb, own_weight)
    mse = {key: v.mean(-1) for key, v in losses.items()}
    return {base: np.quantile(_gain(mse, base), quantiles).tolist() for base in _BASES}


def evaluate(pdf: bytes, own_weight: float) -> dict:
    """Return aggregate donor-out errors, equally weighting donors and cell types."""
    if not 0 <= own_weight <= 1:
        raise ValueError("Expected a blend weight in [0, 1]")
    kb, scale = _extract(pdf)
    losses = _losses(kb, own_weight)
    omitted = np.stack([np.delete(kb, i, axis=0) for i in range(len(kb))])
    seed, draws = 52012, 1000
    jitter = np.random.default_rng(seed).uniform(-2, 2, size=(draws, *kb.shape))
    return {
        "donors": len(kb),
        "own_weight": float(own_weight),
        **_summary({key: v.mean() for key, v in losses.items()}),
        "by_type": {
            name: _summary({key: v[i] for key, v in losses.items()})
            for i, name in enumerate(("CD4", "CD8"))
        },
        "omit_one_blend_gain_pct_range": _bounds(omitted, own_weight, [0, 1]),
        "vertical_jitter": {
            "draws": draws,
            "seed": seed,
            "independent_uniform_pixels": [-2, 2],
            "blend_gain_pct_p025_p975": _bounds(
                kb + jitter * scale, own_weight, [0.025, 0.975]
            ),
        },
    }
