"""Reproduce six main and genetic-control comparisons without importing BioTwinBench."""

import argparse
import ast
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILES = {
    "4_ESM.xlsx": (
        "PMC8492471.1/41588_2021_944_MOESM4_ESM.xlsx",
        "0bcec2537b7eea0a01e40c7b0b55a47e78d1b977b84793f827bed80cbd2b109f",
    ),
    "5_ESM.xlsx": (
        "PMC13083252.1/41588_2026_2567_MOESM5_ESM.xlsx",
        "de93789d572b2d2a89bf00a25d320a64a479cfc9cc5890ce64391cb409c4b891",
    ),
    "third.xlsx": (
        "PMC10199259.1/mmc2.xlsx",
        "b4b6f30ce6af3508533558d40dfdda992feebd9e97b3d18a8ff193a792b7677a",
    ),
}


def prepare(folder, download):
    for name, (url, digest) in FILES.items():
        path = folder / name
        if not path.exists() and download:
            folder.mkdir(exist_ok=True, parents=True)
            with urlopen(ROOT + url, timeout=90) as response:
                data = response.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(name)
            with path.open("xb") as f:
                f.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)


def sheet(path, index):
    with closing(load_workbook(path, read_only=True, data_only=True)) as book:
        return list(book.worksheets[index].values)


def compare(rows, expected):
    """Use augmented least squares, no shared solver or archived predictions."""
    g = np.array([r[0] for r in rows])
    d = np.array([r[1:] for r in rows], float)
    y, source, pgs, meta = d[:, 0], d[:, 1], d[:, 2], d[:, 3:]
    for extra, goal in zip((False, True), expected, strict=True):
        base = np.column_stack((meta, pgs)) if extra else meta
        errs = []
        for x in [base, np.column_stack((base, source))]:
            loss = []
            for category in np.unique(g):
                train = g != category
                a = x[train]
                sd = a.std(0)
                z = (x - a.mean(0)) / np.where(sd > 1e-12, sd, 1)
                c = y[train].mean()
                matrix = np.vstack(
                    [z[train], np.eye(z.shape[1]) * np.sqrt(0.1 * len(a))]
                )
                target = np.r_[y[train] - c, np.zeros(z.shape[1])]
                b = np.linalg.lstsq(matrix, target, rcond=None)[0]
                loss.append(np.mean((z[~train] @ b + c - y[~train]) ** 2))
            errs.append(np.mean(loss))
        score = 100 * (1 - errs[1] / errs[0])
        print(
            "  With genetic control" if extra else "  Original baseline",
            f"{score:.4f}% lower squared error",
        )
        np.testing.assert_allclose(score, goal, rtol=0, atol=1e-6)


def run(folder, download):
    prepare(folder, download)
    with closing(
        load_workbook(folder / "5_ESM.xlsx", read_only=True, data_only=True)
    ) as book:
        us = {r[0]: r for r in list(book["ST4.PheWAS"].values)[3:]}
    records = sheet(folder / "third.xlsx", 8)[4:]
    for i, key, expected in [
        (0, "Marshfield", (6.486555031, 3.650907191)),
        (1, "Vanderbilt", (29.512012353, 24.801954227)),
    ]:
        rows = []
        for r in records:
            u = us.get(r[1])
            if u is None or u[8] == "<21":
                continue
            n = [int(u[8].replace(",", "")), r[9], r[15]]
            if min(n) < 100:
                continue
            if (u[2].lower(), u[1].lower()) != (r[2].lower(), r[3].lower()):
                raise ValueError("Code mismatch")
            if not np.isclose(np.exp(r[11 + 6 * i]), r[13 + 6 * i]):
                raise ValueError("Odds mismatch")
            rows.append(
                (
                    r[3],
                    r[11 + 6 * i],
                    float(u[5]),
                    float(u[43]),
                    r[17 - 6 * i],
                    u[4] == "Non-Hematologic",
                    u[4] == "Hematologic",
                    *np.log(n),
                    *np.log([r[12], r[18], float(u[6])]),
                )
            )
        if len(rows) != 1006:
            raise ValueError("US case selection")
        print(key, len(rows))
        compare(rows, expected)

    codes = ast.literal_eval(
        next(
            v[6:]
            for v in (HERE / "ORGANS.md").read_text().splitlines()
            if v.startswith("CODES=")
        )
    )
    definitions = sheet(folder / "4_ESM.xlsx", 10)
    effects = sheet(folder / "4_ESM.xlsx", 11)
    rows = []
    for j, code in codes.items():
        # Independent join by category and unique incident case count.
        group, _, _, _, count = definitions[j][1:6]
        matches = [
            r
            for r in effects
            if r[8] and str(r[8]).split("/")[0] == str(count) and r[2] == group
        ]
        if len(matches) != 1:
            raise ValueError("UK case definition")
        u = us[code]
        rows.append(
            [
                group,
                np.log(float(matches[0][9].split()[0])),
                float(u[5]),
                float(u[43]),
                np.log(count),
                np.log(int(u[8].replace(",", ""))),
                j in (58, 61, 64, 65, 67),
            ]
        )
    if len(rows) != 62:
        raise ValueError("UK selection")
    print("UK Biobank", len(rows))
    compare(rows, (46.300385356, 28.812339334))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path.home() / ".cache" / "telo-associations"
    )
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.download)
