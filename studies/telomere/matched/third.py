"""Independent digitization of the lower plot in Karimian et al. preprint Fig 3."""

import io
import json
from urllib.request import urlopen

import numpy as np
from pypdf import PdfReader

from .copies import prepare
from .study import HERE, LABELS, verify

LOCK = "4c2a2571974078a725303dc5b9eb70810efd7814bbbb3eab3a74f2edadbba9c7"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10769321.2/PMC10769321.2.pdf"
# Zero-based positions of paired dots, maternal first, paternal second.
# Skip singletons, sex chromosomes and acrocentric short arms.
BOTH = {
    "1p": 0,
    "1q": 2,
    "2q": 5,
    "3p": 7,
    "3q": 9,
    "4p": 11,
    "4q": 13,
    "5p": 15,
    "5q": 17,
    "6p": 19,
    "6q": 21,
    "7p": 23,
    "7q": 25,
    "8p": 27,
    "9p": 29,
    "9q": 31,
    "10q": 34,
    "11q": 36,
    "12p": 38,
    "13q": 42,
    "14q": 46,
    "15q": 49,
    "16p": 51,
    "16q": 53,
    "17p": 55,
    "17q": 57,
    "18p": 59,
    "19p": 61,
    "19q": 63,
    "21q": 69,
    "22q": 71,
}


def image_array(folder, download):
    f = folder / "karimian-v2.pdf"
    if not f.exists() and download:
        with urlopen(URL, timeout=80) as r:
            data = r.read()
    else:
        data = f.read_bytes()
    verify(data, "7a0813737e56f63fcebb0a58f7d3fc7e384570b56c282c9f0864143a4f6d7cb0")
    if not f.exists():
        f.write_bytes(data)
    fig = (
        PdfReader(io.BytesIO(data))
        .pages[34]["/Resources"]["/XObject"]["/Im0"]
        .get_object()
    )
    if (fig["/Height"], fig["/Width"]) != (934, 1429):
        raise ValueError("Wrong figure")
    return np.frombuffer(fig.get_data(), np.uint8).reshape(934, 1429, 3).max(2)


def pixels(folder, download):
    im = image_array(folder, download)
    ticks = np.flatnonzero(im[610:833, 90] < 150) + 610
    if not np.array_equal(ticks, [632, 633, 688, 689, 744, 745, 800, 801]):
        raise ValueError("Axis ticks")
    dots = []
    for x in np.arange(77) * 16.855 + 101.65:
        j = round(x)
        box = im[630:825, j - 6 : j + 7] < 120
        scores = np.lib.stride_tricks.sliding_window_view(box, (9, 9)).sum((-1, -2))
        if scores.max() < 60:
            raise ValueError("Missing dot")
        row = np.where(scores == scores.max())[0].mean() + 634
        dots.append(856.5 - row)
    return np.array(dots)


def inputs(pair, dist):
    x, levels, g = prepare(pair)
    labels = [
        key
        for key, a, b in zip(LABELS, *pair, strict=True)
        if min(map(len, a + b)) >= 5
    ]
    keep = np.array([key in BOTH for key in labels])
    loc = np.array([BOTH[key] for key in labels if key in BOTH])
    z = np.stack([x[keep, -1], levels[keep, 1, 0] - levels[keep, 1, 1]])
    return z, g[keep], dist[loc + 1], dist[loc], [k for k in labels if k not in BOTH]


def run(pair, dist):
    verify((HERE / "THIRD.md").read_bytes(), LOCK)
    z, g, p, m, dropped = inputs(pair, dist)
    y = np.log(p / m)
    keys = np.unique(g)
    w = np.random.default_rng(9511).multinomial(
        len(keys), np.ones(len(keys)) / len(keys), size=20000
    ) @ (keys[:, None] == g)
    v = {
        "n": len(g),
        "chromosomes": len(keys),
        "dropped": dropped,
        "zero_rmse": np.sqrt(np.mean(y * y)),
    }
    for name, x in [("both", z.mean(0)), ("schmidt", z[0]), ("sanchez", z[1])]:
        a = np.column_stack([np.ones(len(x)), x])
        fit = np.array(
            [
                a[i] @ np.linalg.lstsq(a[g != k], y[g != k], rcond=None)[0]
                for i, k in enumerate(g)
            ]
        )
        loss = (x - y) ** 2
        low = np.log((p - 2) / (m + 2))
        high = np.log((p + 2) / (m - 2))
        v[name] = {
            "correct": int((x * y > 0).sum()),
            "rmse": np.sqrt(loss.mean()),
            "gain_zero": 100 * (1 - loss.sum() / (y @ y)),
            "bounds_zero": np.percentile(
                100 * (1 - (w @ loss) / (w @ (y * y))), [2.5, 97.5]
            ).tolist(),
            "rmse_refit": np.sqrt(np.mean((fit - y) ** 2)),
            "sure_correct": int((np.minimum(low * x, high * x) > 0).sum()),
            "possible_correct": int((np.maximum(low * x, high * x) > 0).sum()),
            "rmse_upper": np.sqrt(np.mean(np.maximum((x - low) ** 2, (x - high) ** 2))),
        }
    return json.loads(
        json.dumps(v, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )


def other_panel(pair, folder):
    """Independent mark extraction on the violin plot, panel a of the same figure."""
    im = image_array(folder, False)
    a = np.full(77, np.nan)
    for i, x in enumerate(np.arange(77) * 16.855 + 101.65):
        j = round(x)
        mass = (im[70:450, j - 5 : j + 6] < 125).sum(1)
        rows = np.flatnonzero(mass >= 4)
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        if len(groups) == 3:
            a[i] = 460.5 - (70 + np.average(groups[1], weights=mass[groups[1]]))
    z, _, p, m, _ = inputs(pair, a)
    _, _, p2, m2, _ = inputs(pair, pixels(folder, False))
    labels = [
        key
        for key, left, right in zip(LABELS, *pair, strict=True)
        if min(map(len, left + right)) >= 5 and key in BOTH
    ]
    good = np.isfinite(p + m)
    x = z.mean(0)

    def where(mask):
        return [key for key, use in zip(labels, mask, strict=True) if use]

    delta = (p - m) * np.sign(x)
    second = (p2 - m2) * np.sign(x)
    conflict = good & (delta * second < 0)
    worst = np.argmax(abs(x - np.log(p2 / m2)))
    return {
        "paired": int(good.sum()),
        "missing": where(~good),
        "disagree": where(conflict),
        "tie_b": where(second == 0),
        "worst_b": labels[worst],
        "panel_a_correct": int((delta > 0).sum()),
        "rmse_a": round(
            float(np.mean((np.log(p[good] / m[good]) - x[good]) ** 2) ** 0.5), 9
        ),
        "both_correct": int(((delta > 0) & (second > 0)).sum()),
        "both_robust": int(((delta > 4) & (second > 4)).sum()),
    }
