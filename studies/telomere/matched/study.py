"""Cross-tissue matching with nested refits and donor-level controls."""

import argparse
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators.telomere_matched import center, deviations, predict, slope
from studies.telomere.kinetics.sources import LABELS, others, verify

HERE = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11189511.1/41467_2024_49007_MOESM10_ESM.zip"
LOCK = {
    "PLAN.md": "ad20168ea62900ac19b11114f00a725da56ef646a4d2d6fa41bbe00fb708b784",
    "COUNTS.md": "e5cfe3f5c3a5e729a076f7648c38971a46e7696b55aaef44acdfab1c67b54897",
}


def sanchez(folder, download):
    f = folder / "sanchez.zip"
    if not f.exists() and download:
        folder.mkdir(exist_ok=True, parents=True)
        with urlopen(URL, timeout=90) as r:
            data = r.read()
    else:
        data = f.read_bytes()
    verify(data, "9526cdddcbbf793ba0e17fbc9007c82d2f50073e31b0e946e1de4e97c3e26c9b")
    if not f.exists():
        f.write_bytes(data)
    with ZipFile(io.BytesIO(data)) as z:
        book = load_workbook(
            io.BytesIO(z.read("Source Data File.xlsx")), read_only=True, data_only=True
        )
    return book


def load(folder, download):
    book = sanchez(folder, download)
    tables = []
    try:
        for tab in ["CRC_Normal", "CRC_Tumor"]:
            a = defaultdict(lambda: defaultdict(list))
            b = defaultdict(lambda: defaultdict(list))
            rows = book[tab].iter_rows(min_row=2, values_only=True)
            h = next(rows)
            if (h[0], h[1], h[3], h[7]) != (
                "chromosome",
                "telomere_length",
                "arm",
                "patient_id",
            ):
                raise ValueError("Wrong sheet")
            for row in rows:
                chrom, value, _, arm = row[:4]
                key = row[7]
                if not chrom:
                    continue
                alt = re.fullmatch(r"alt(\d+)_([pq])_\d+", chrom)
                if alt:
                    label = "".join(alt.groups())
                elif chrom.startswith("chr"):
                    label = chrom[3:] + arm
                else:
                    continue
                if label not in LABELS:
                    continue
                if not key or not np.isfinite(value) or value <= 0:
                    raise ValueError("Invalid length or match")
                if not alt:
                    a[key][label].append(value)
                b[key][label].append(value)
            tables.append((a, b))
    finally:
        book.close()

    def pair(a, b):
        if len(a) != 20 or a.keys() != b.keys():
            raise ValueError("Pair mismatch")
        return [
            tuple([np.asarray(table[k][j]) for j in LABELS] for table in [a, b])
            for k in sorted(a)
        ]

    return [pair(a, b) for a, b in zip(*tables, strict=True)]


def profile(data, depth=5, median=False, reverse=False):
    fn = np.median if median else np.mean
    p = [z[::-1] if reverse else z for z in data]
    counts = np.array([[[len(x) for x in side] for side in pair] for pair in p])
    values = np.array(
        [
            [[np.log(fn(x)) if len(x) >= depth else 0 for x in side] for side in pair]
            for pair in p
        ]
    )
    return values[:, 0], values[:, 1], counts[:, 0], counts.min(1) >= depth


def permutation(p):
    mask = np.broadcast_to(p[-1].all(0), p[-1].shape)
    base, dx = deviations(*p[:-1], mask)
    target = center(p[1], mask) - base
    cost = ((target[:, None, :] - dx[None, :, :]) ** 2).mean(axis=2)
    rng = np.random.default_rng(712009)
    orders = rng.permuted(np.tile(np.arange(len(cost)), (9999, 1)), axis=1)
    null = cost[np.arange(len(cost)), orders].mean(axis=1)
    true = np.diag(cost).mean()
    return {
        "ends": int(mask[0].sum()),
        "p": (np.sum(null <= true + 1e-14) + 1) / 10000,
        "gain": 100 * (1 - true / null.mean()),
    }


def loss(p, s):
    preds = predict(p, LABELS, s)
    target = center(p[1], p[-1])
    return {k: ((target - v) ** 2).sum(1) / p[-1].sum(1) for k, v in preds.items()}


def score(p, s, primary):
    errors = loss(p, s)
    n = len(p[0])
    out = {
        "pairs": n,
        "n": int(p[-1].sum()),
        "scale": s,
        "rmse": {k: np.sqrt(v.mean()) for k, v in errors.items()},
    }
    if not primary:
        return out
    out["shuffle"] = permutation(p)
    drops = [loss(tuple(np.delete(t, i, axis=0) for t in p), s) for i in range(n)]
    weights = np.random.default_rng(102434).multinomial(
        n, np.full(n, 1 / n), size=20000
    )
    for name in ("matched", "transfer"):
        stats = {}
        for k, e in errors.items():
            if name == k:
                continue
            gain = 100 * (1 - errors[name].mean() / e.mean())
            bounds = np.percentile(
                100 * (1 - (weights @ errors[name]) / (weights @ e)), [2.5, 97.5]
            )
            omit = [100 * (1 - z[name].mean() / z[k].mean()) for z in drops]
            wins = int((errors[name] < e).sum())
            stats[k] = {
                "gain": gain,
                "bounds": bounds.tolist(),
                "omit": [min(omit), max(omit)],
                "wins": wins,
                "pass": bool(
                    gain >= 5
                    and bounds[0] > 0
                    and min(omit) > 0
                    and wins > n / 2
                    and out["shuffle"]["p"] < 0.05
                ),
            }
        out[name] = stats
    return out


def run(a, b, d):
    for name, digest in LOCK.items():
        verify((HERE / name).read_bytes(), digest)
    result = {}
    for name, params in [
        ("primary", {}),
        ("median", {"median": True}),
        ("deep", {"depth": 10}),
        ("reverse", {"reverse": True}),
        ("alternate", {}),
    ]:
        x = profile(b if name == "alternate" else a, **params)
        y = profile(d, **params)
        part = {"colon": score(x, slope(*y), name == "primary")}
        if name != "alternate":
            part["skin"] = score(y, slope(*x), name == "primary")
        result[name] = part
    return json.loads(
        json.dumps(result, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use external storage")
    a, b = load(args.folder, args.download)
    _, d = others(args.folder, args.download)
    out = run(a, b, d)
    path = HERE / "results.json"
    if args.check:
        if out != json.loads(path.read_text()):
            raise ValueError("Score mismatch")
        print("Reproduced matched comparisons")
    else:
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
