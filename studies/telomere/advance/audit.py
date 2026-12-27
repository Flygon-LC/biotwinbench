"""Post-score chart alignment, source counts and limits on initial-state prediction."""

from hashlib import sha256
from itertools import product

import numpy as np

from biotwinbench.simulators import telomere_advance as m

from . import sources as s
from . import transition as t

PLAN = "2c6dcab2f2c204a413deeec85cbcb7ab18b27b778875593d52d90c12f9125b01"
SUPPLEMENT = "e66ee8dda87f1d0bfc56ef882e276b81ecee1f1ba2e3020b1434d9e65189796a"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9367055.1/13073_2022_1095_MOESM1_ESM.pdf"
PIN = "3d0620cb7ca4e441a1f2cb4f89e418a6a531075c59bd16141f0e9be3544c2c08"


def boundaries(labels, order):
    # Dynamic programming over a known sequence of four color runs.
    n = len(labels)
    paths = {0: (0, ())}
    for i, c in enumerate(order):
        errors = np.r_[0, np.cumsum(labels != c)]
        out = {}
        best = None
        for end in range(i + 1, n + 1):
            j = end - 1
            if j in paths:
                cost, row = paths[j]
                value = (cost - errors[j], row)
                best = value if best is None else min(value, best)
            out[end] = (best[0] + errors[end], (*best[1], end))
        paths = out
    err, edges = paths[n]
    if err > 4:
        raise ValueError("Ambiguous color run")
    return np.array(edges[:-1])


def strips(path):
    import pymupdf

    with pymupdf.open(path) as d:
        page = d[3]
        x = pymupdf.Pixmap(d, page.get_images()[0][0])
        a = (
            np.frombuffer(x.samples, np.uint8)
            .reshape(x.height, x.width, x.n)
            .astype(float)
        )
    if a.shape != (793, 1077, 4):
        raise ValueError("Changed S3 graphic")
    a = a[:, :, :3] + 255 - a[:, :, 3, None]
    rows = []
    for start, end, y, n, order in [
        (141, 560, 552, 119, [1, 0, 3, 2]),
        (164, 234, 205, 22, [3, 0, 2, 1]),
        (399, 830, 194, 128, [1, 0, 3, 2]),
    ]:
        q = np.median(a[y - 2 : y + 3, start:end], axis=0)
        labels = np.where(
            q.max(1) < 100,
            3,
            np.where(q[:, 0] - q[:, 2] > 70, 2, np.where(q[:, 2] - q[:, 0] > 90, 1, 0)),
        )
        edges = boundaries(labels, order)
        rows.append(
            (n, np.array(order), np.rint(n * edges / (end - start)).astype(int))
        )
    return rows


def matrix(rows, perturb=None):
    out = np.zeros((4, 4), int)
    if perturb is None:
        perturb = np.zeros((3, 3), int)
    for i, (n, order, b) in enumerate(rows):
        out[i, order] = np.diff(np.r_[0, b + perturb[i], n])
    if np.min(out) < 0:
        raise ValueError("Inverted boundary")
    return out


def bound(category, y):
    _, idx = np.unique(category, return_inverse=True)
    tab = np.bincount(idx * 4 + y, minlength=(idx.max() + 1) * 4).reshape(-1, 4)
    best = tab / tab.sum(1, keepdims=True)
    return {
        "categories": len(tab),
        "mixed": int(((tab > 0).sum(1) > 1).sum()),
        "mistakes": int(len(y) - tab.max(1).sum()),
        "brier": m.brier(m.encode(y, 4), best[idx]).mean(),
    }


def audit_reference(d, counts):
    hist, k, x, y = d[:, :4].T
    v = m.encode(x, 4)
    z = m.encode(y, 4)
    out = {}
    for name, p in zip(["global", "markers"], m.external(counts, k), strict=True):
        a = v - p
        b = z - p
        out[name + "_curve"] = [
            np.mean(np.sum(i * j, axis=1)) for i, j in [(b, b), (-2 * b, a), (a, a)]
        ]
        out[name + "_half"] = m.brier(z, p + 0.5 * a).mean()
        pred = np.zeros_like(z)
        for g in np.unique(hist):
            test = hist == g
            u = a[~test]
            w = np.clip(np.sum(u * b[~test]) / np.sum(u * u), 0, 1)
            pred[test] = p[test] + w * a[test]
        out[name + "_outside_histology"] = m.brier(z, pred).mean()
    return out


def sensitivity(d, matrices):
    _, k, x, y = d[:, :4].T
    v, z = m.encode(x, 4), m.encode(y, 4)
    ref = m.brier(z, m.by_state(x, y, np.ones(len(x)))).mean()
    records = []
    for counts in matrices:
        base, prior = m.external(counts, k)
        score = m.brier(z, m.retain(v, z, prior)[0]).mean()
        alt = m.brier(z, m.retain(v, z, base)[0]).mean()
        records.append(
            [
                counts.sum(),
                100 * (1 - score / m.brier(z, prior).mean()),
                100 * (1 - score / ref),
                100 * (1 - score / alt),
            ]
        )
    return {
        "settings": len(records),
        **{
            k: np.percentile(row, [0, 50, 100]).tolist()
            for k, row in zip(
                ["n", "markers", "state", "common"], np.array(records).T, strict=True
            )
        },
    }


def run(folder, download=False):
    for label, pin in [("AUDIT", PLAN), ("SUPPLEMENT", SUPPLEMENT)]:
        if sha256((s.HERE / (label + ".md")).read_bytes()).hexdigest() != pin:
            raise ValueError("Plan changed")
    pdf = s.verify(folder, download)
    d = s.longitudinal(s.image(pdf, 11))
    h, k, x, y = d[:, :4].T
    f = s.image(pdf, 5)
    a = s.diagnostic(f)
    rows = strips(s.verify(folder, download, "sup.pdf", URL, PIN))
    b = matrix(rows)
    configs = (
        s.diagnostic(f, p, q, c)
        for p, q, c in product(
            np.arange(-1, 1.1, 0.5), np.arange(-1, 1.1, 0.5), [225, 237, 249]
        )
    )
    variants = (
        matrix(rows, np.asarray(p).reshape(3, 3)) for p in product([-1, 0, 1], repeat=9)
    )
    return {
        "plan": PLAN,
        "supplement": SUPPLEMENT,
        "bounds": {
            "state": bound(x, y),
            "markers_hist": bound(k + 4 * h, y),
            "all": bound(x + 4 * k + 16 * h, y),
        },
        "figure1": audit_reference(d, a),
        "figure1_range": sensitivity(d, configs),
        "s3": audit_reference(d, b),
        "s3_range": sensitivity(d, variants),
        "s3_refit": t.resample(d, b),
    }
