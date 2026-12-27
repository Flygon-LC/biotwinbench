"""Late-sample assay checks and paired resampling of both populations."""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clinical as sim

from . import rna
from .evaluate import HERE, clean, prepare, run_pair
from .sources import load, row, verify

PLAN = "699020c23e9ad7718b27d2bb364421251783f4f3acdfb6b5b1efb278d498d110"
F = "41467_2021_21247_MOESM5_ESM.xlsx"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7904810.1/" + F
DIGEST = "85e15eb37695e560512da71475e3371ef916c198c9cdc4a8f1e5cd250913cbbe"


def additional(folder, download):
    from openpyxl import load_workbook

    verify(folder / F, URL, DIGEST, download)
    with closing(load_workbook(folder / F, read_only=True, data_only=True)) as book:
        records = list(book["INFORM"].values)[3:43]
    if len({r[0] for r in records}) != 40:
        raise ValueError("Check registry")
    omit = {r[15].split("/")[1] for r in records if "/NBD" in str(r[15])}
    with closing(
        load_workbook(folder / "h6.xlsx", read_only=True, data_only=True)
    ) as book:
        training = np.array(
            [
                item
                for r in book.worksheets[0].iter_rows(min_row=4, values_only=True)
                if r[0] not in omit and (item := row(r, True)) is not None
            ],
            float,
        )

    def build(current=False, exclude=False):
        out = []
        for r in records:
            if exclude and r[15] is not None:
                continue
            amp = r[6 if current else 13]
            if amp == "n.e.":
                continue
            if (
                r[2] not in ("pos", "neg")
                or amp not in ("amp", "normal")
                or r[4] not in ("NA", "DEL", "DUP", "SNV", "-")
            ):
                raise ValueError("Registration")
            # No follow-up columns are available here. Use the assay only.
            out.append(
                [
                    r[12] == "≥ 18 months",
                    r[10] == "M",
                    r[11] == 4,
                    r[14] == "HR",
                    amp == "amp",
                    r[4] not in ("NA", "-"),
                    r[4] == "NA",
                    float(r[3]),
                    r[2] == "pos",
                    r[5] == "SV",
                    r[5] in ("SV", "-"),
                    False,
                ]
            )
        return np.array(out, float)

    return training, build(), build(exclude=True), build(current=True)


def refit(train, test, kind, features="ordinary"):
    def convert(data, idx):
        if kind == "rna":
            x, event, markers = data
            q = sim.percentiles(markers[idx, 0])
            y, w = sim.horizon(event[idx, 0], event[idx, 1], 5)
            use = w > 0
            return x[idx][use], q[use, None], y[use], w[use]
        z, y, w = prepare(data[idx], kind, 5, "main")
        base = z[:, :7]
        if features == "pairs":
            i, j = np.triu_indices(7, 1)
            base = np.c_[base, base[:, i] * base[:, j]]
        return base, z[:, 8 : 10 if kind == "assay" else 11], y, w

    rng = np.random.default_rng(941)
    size = lambda t: len(t[0]) if kind == "rna" else len(t)

    def errors(i, j):
        a, b, y, w = convert(train, i)
        x, z, u, v = convert(test, j)

        def loss(m, n):
            return np.average((u - sim.fit(m, y, w).probability(n)) ** 2, weights=v)

        link = loss(np.c_[a, b], np.c_[x, z])
        out = [100 * (1 - link / loss(a, x))]
        if kind == "assay" and features == "ordinary":
            out.append(100 * (1 - link / loss(b, z)))
        return out

    n, m = size(train), size(test)
    out = errors(np.arange(n), np.arange(m))
    ranges = np.quantile(
        [errors(rng.integers(n, size=n), rng.integers(m, size=m)) for _ in range(2000)],
        [0.025, 0.975],
        axis=0,
    )
    return {
        k: {"gain": v, "range": ranges[:, j].tolist()}
        for j, (v, k) in enumerate(zip(out, ["base", "rank_only"], strict=False))
    }


def run(folder, download=False):
    if sha256((HERE / "RELAPSE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    us, eu = load(folder, download)
    trimmed, late, unpaired, current = additional(folder, download)
    out = {"plan": PLAN}
    for key, a, b in [
        ("main", us, late),
        ("unpaired", us, unpaired),
        ("europe", trimmed, late),
        ("current", us, current),
        ("diagnosis", us, eu),
        ("reverse", eu, us),
    ]:
        r = run_pair([a, b], "assay", detail=True)
        if key != "reverse":
            r["threshold"] = sim.measure(
                b[:, 8], np.ones(len(b)), (b[:, 7] > 1).astype(float)
            )
        if key in ("main", "diagnosis", "reverse"):
            r["refit"] = refit(a, b, "assay")
            r["pair_products"] = refit(a, b, "assay", "pairs")
        out[key] = r
    out["tert"] = run_pair([us, late], "assay", mode="tert")
    out["mortality"] = refit(us, eu, "death")
    train, test, cog, _ = rna.load(folder, download)
    out["rna_validation"] = refit(train, test, "rna")
    out["rna_cog"] = refit(train, cog, "rna")
    r = out["main"]
    out["met"] = bool(
        r["comparison"]["gain"] > 10
        and r["refit"]["base"]["range"][0] > 0
        and r["scores"]["linked"]["auc"] > r["scores"]["base"]["auc"]
        and r["shuffle"]["tail"] < 0.025
        and min(out[k]["comparison"]["gain"] for k in ("unpaired", "europe")) > 0
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = (
        json.dumps(clean(run(args.directory, args.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "relapse.json"
    if args.check:
        if content != path.read_text():
            raise SystemExit("Relapse analysis changed")
        print("Relapse study and two-sample refits reproduced.")
    else:
        path.write_text(content)
