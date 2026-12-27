"""Independent batched forecast check, chronology placebos and California replication."""

import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from . import target
from .evaluate import HERE, NAMES, band, model, read, weights
from .predict import fit, fold

PLAN = "2cf94758affe30709fa4deda3e31c849b0d31c884259046353f10f7b5b1bd84a"
BOOK = "0a5f575409b6637e9c4128d4e7e3f7400a23db67587ef3040d316372e9c8d194"
URL = "https://data.mendeley.com/public-api/zip/pfxd9j49xg/download/4"
PHYSICAL = ["grip", "lean", "fat"]


def rancho(folder, download):
    path = Path(folder).resolve() / "DIB4.xlsx"
    if path.is_symlink() or path.is_relative_to(HERE.parents[2]):
        raise ValueError("Private cache required")
    if not path.exists() and download:
        raw_zip = subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--retry",
                "2",
                "--proto",
                "=https",
                "--max-filesize",
                "2000000",
                "--max-time",
                "60",
                URL,
            ],
            capture_output=True,
            check=True,
            timeout=200,
        ).stdout
        with ZipFile(BytesIO(raw_zip)) as f:
            entries = [
                v
                for v in f.infolist()
                if v.filename.endswith("/DIB4.xlsx") and v.file_size < 2000000
            ]
            if len(entries) != 1:
                raise ValueError("Unexpected archive")
            raw = f.read(entries[0])
        if sha256(raw).hexdigest() != BOOK:
            raise ValueError("Workbook changed")
        with path.open("xb") as stream:
            stream.write(raw)
    if sha256(path.read_bytes()).hexdigest() != BOOK:
        raise ValueError("Wrong data")
    wb = load_workbook(path, read_only=True, data_only=True)
    seen = set()
    cases = []
    try:
        rows = wb["DIB4"].values
        keys = [v.strip() for v in next(rows)]
        for row in rows:
            r = dict(zip(keys, row, strict=True))
            if r["SubjNo"] in seen:
                raise ValueError("Duplicate participant")
            seen.add(r["SubjNo"])
            raw = [
                [r[f"v{i}grip"], r[f"stleanV{i}"], r[k]]
                for i, k in enumerate(
                    ["V7ST_FAT", "V8ST_FAT", "V9SBFAT", "V10ST_FAT"], 7
                )
            ]
            try:
                v = np.array(raw, float) / [1.0, 1000.0, 1000.0]
            except ValueError:
                continue
            if np.isfinite(v).all() and (v > 0).all():
                cases.append((r["v7age"], r["sex"], v))
    finally:
        wb.close()
    if len(seen) != 1466 or len(cases) != 321:
        raise ValueError("Unexpected study inventory")
    age, sex, a = map(np.asarray, zip(*cases, strict=True))
    if not np.isfinite(age).all() or not np.isin(sex, [1, 2]).all():
        raise ValueError("Missing age/sex")
    idx = np.arange(len(a))
    return [
        (
            idx,
            idx,
            age[:, None] + 4 * np.arange(4),
            np.tile(np.arange(7, 11), (len(a), 1)),
            sex,
            a[:, :, j],
        )
        for j in range(3)
    ]


def solve(x, y, xt):
    center = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-9] = 1
    a = (x - center) / sd
    b = (xt - center) / sd
    u, s, v = np.linalg.svd(a, full_matrices=False)
    q = (b @ v.T)[:, None, :] * (s / (s**2 + len(x) * np.logspace(-3, 2, 6)[:, None]))
    return np.concatenate(
        (q @ (u.T @ (y - y.mean(0))), np.zeros((len(xt), 1, y.shape[1]))), axis=1
    ) + y.mean(0)


def many(x, y, test, inner):
    z = np.zeros((7, y.shape[1]))
    for k in range(5):
        valid = (~test) & (inner == k)
        train = (~test) & (~valid)
        z += np.sum(
            (solve(x[train], y[train], x[valid]) - y[valid, None, :]) ** 2, axis=0
        )
    return solve(x[~test], y[~test], x)[:, z.argmin(0), np.arange(y.shape[1])]


def permutation(p, fam, order):
    ids, g, t, waves, sex, y = p
    x = model.block(t, sex, waves, 4)
    outer = fold(fam, 5890)[np.searchsorted(fam, g)]
    v = np.concatenate(
        [y[None, :, :], np.take_along_axis(y[None, :, :], order[:, ids, :], axis=2)]
    )
    d = np.diff(v, axis=2) / np.diff(t, axis=1)
    signals = np.concatenate([d[:, :, j].T for j in [2, 0, 1]], axis=1)
    loss = np.zeros((3, len(v)))
    for k in range(5):
        test = outer == k
        inner = fold(fam, 58900 + k)[np.searchsorted(fam, g)]
        r = signals - many(x, signals, test, inner)
        target_e, e1, e2 = np.split(r, 3, axis=1)
        loss[0] += (target_e[test] ** 2).sum(0)
        for j, e in enumerate([e1, e2], 1):
            scale = np.sqrt((target_e[~test] ** 2).sum(0) / (e[~test] ** 2).sum(0))
            loss[j] += np.square(
                target_e[test] - model.PUBLISHED * scale * e[test]
            ).sum(0)
    return 100 * (1 - loss[1:] / loss[0])


def compact(a):
    return [
        {
            "real": float(v[0]),
            "shuffle": band(np.r_[v[1:].mean(), v[1:]]),
            "positive": int((v[1:] > 0).sum()),
        }
        for v in a
    ]


def experiment(panels, labels):
    fam = np.unique(np.concatenate([p[1] for p in panels]))
    w = weights(fam, 500, 5883)
    order = (
        np.random.default_rng(5899)
        .random((199, 1 + max(max(p[0]) for p in panels), 4))
        .argsort(axis=2)
    )
    scores = []
    checks = []
    for p in panels:
        a = permutation(p, fam, order)
        results = target.compute(p, fam, w if labels == PHYSICAL else w[:1], 5890)
        np.testing.assert_allclose(
            a[:, 0], [results[k][0] for k in ("first_base", "middle_base")], atol=1e-7
        )
        scores.append(a)
        checks.append(results)
    out = {
        "metrics": {k: compact(v) for k, v in zip(labels, scores, strict=True)},
        "average": compact(np.mean(scores, axis=0)),
    }
    if labels == PHYSICAL:
        out["average_gains"] = {
            k: band(np.mean([a[k] for a in checks], axis=0)) for k in checks[0]
        }
        out["each"] = {
            k: {a: band(b) for a, b in z.items()}
            for k, z in zip(labels, checks, strict=True)
        }
    return out


def related(panels):
    n = len(panels[0][0])
    w = weights(np.arange(n), 500, 5883)
    outer = fold(np.arange(n), 5890)
    out = {}
    losses = []
    for j, (idx, _, t, waves, sex, y) in enumerate(panels):
        x = model.block(t, sex, waves, 4)
        base = np.column_stack((x, y[:, :3]))
        others = [p[5][:, :3] for i, p in enumerate(panels) if i != j]
        inputs = {
            "base": base,
            "both": np.column_stack([base, *others]),
            "latest": np.column_stack([base, *[z[:, 2] for z in others]]),
        }
        for i, label in enumerate(PHYSICAL):
            if i != j:
                inputs[label] = np.column_stack([base, panels[i][5][:, :3]])
        target_rate = (y[:, 3] - y[:, 2]) / 4
        loss = {k: np.zeros(len(w)) for k in inputs}
        for foldid in range(5):
            v = outer == foldid
            inner = fold(idx, 58900 + foldid)
            for k, a in inputs.items():
                for start in range(0, len(w), 40):
                    ids = slice(start, start + 40)
                    b = fit(a[~v], target_rate[~v], w[ids, ~v], inner[~v])
                    e = b[:, :1] + b[:, 1:] @ a[v].T - target_rate[v]
                    loss[k][ids] += (w[ids, v] * e**2).sum(1)
        changes = {
            k: 100 * (1 - z / loss["base"]) for k, z in loss.items() if k != "base"
        }
        out[PHYSICAL[j]] = {k: band(a) for k, a in changes.items()}
        losses.append(changes)
    out["average"] = {
        k: band(np.mean([a[k] for a in losses], axis=0)) for k in ("both", "latest")
    }
    return out


def run(folder, download=False):
    if sha256((HERE / "ORDER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data = read(folder, download)
    panels = [target.rows(data, j) for j in range(9)]
    ca = rancho(folder, download)
    return {
        "plan": PLAN,
        "sweden": experiment(panels, NAMES),
        "california": experiment(ca, PHYSICAL),
        "links": related(ca),
    }
