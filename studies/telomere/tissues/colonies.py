"""Frozen crypt-to-blood transfer and leave-donor-out refits on public aggregates."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .evaluate import BOOT, HERE, clean, interval
from .sources import verify

FILE = "colonies.csv"
SOURCE = (
    "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/3_mutation_telomere_analysis/input/Summary_cut.csv",
    "11b8660635df6d713c5333411fb8741bef550423193d2f870ab76ad3ad1cecfd",
)


def moments(rows, raw=False):
    counts = Counter(r["PDID"] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        if (
            counts[r["PDID"]] != 1
            or r["tel_length"] == "NA"
            or float(r["tel_length"]) <= 0
        ):
            continue
        key = tuple(
            r[k]
            for k in ("donor_id", "timepoint", "sample_type", "cell_type", "platform")
        )
        v = [float(r[k]) for k in ("sub_adj", "indel_adj", "tel_length", "mean_depth")]
        if raw:
            v[:2] = [1 + float(r[k]) for k in ("number_mutations", "number_indels")]
        if min(v) <= 0 or not np.all(np.isfinite(v)):
            raise ValueError("invalid signal")
        groups[key].append(np.log(v))
    donors = defaultdict(list)
    for (key, *_), values in groups.items():
        n = len(values)
        if n < 2:
            raise ValueError("singleton stratum")
        x = np.asarray(values)
        donors[key].extend((x - x.mean(axis=0)) * n / (n - 1))
    return sum(map(len, donors.values())), np.array(
        [np.asarray(x).T @ x / len(x) for x in donors.values()]
    )


def loss(train, test, inputs, j):
    coeff = np.zeros(len(test))
    coeff[j] = -1
    if inputs:
        x = train[np.ix_(inputs, inputs)]
        coeff[inputs] = np.linalg.solve(
            x + 0.1 * np.diag(x.diagonal()), train[inputs, j]
        )
    return coeff @ test @ coeff


def comparison(ref, linked, idx):
    def avg(x):
        return np.r_[np.mean(x), x[idx].mean(axis=1)]

    return {
        "gain": interval(100 * (1 - avg(linked) / avg(ref))),
        "wins": int(sum(linked < ref)),
        "reference_mse": ref.mean(),
        "linked_mse": linked.mean(),
    }


def score(data, crypt):
    idx = np.random.default_rng(2212).integers(len(data), size=(BOOT, len(data)))
    out = {}
    for name, j, inputs, base in (
        ("telomere", 2, [0, 1], []),
        ("indels", 1, [0, 2], [0]),
    ):

        def evaluate(cols, external=False, j=j):
            return np.array(
                [
                    loss(
                        crypt if external else np.delete(data, i, axis=0).mean(axis=0),
                        t,
                        cols,
                        j,
                    )
                    for i, t in enumerate(data)
                ]
            )

        item = {
            "refit": comparison(evaluate(base + [3]), evaluate(inputs + [3]), idx),
            "without_depth": comparison(evaluate(base), evaluate(inputs), idx),
        }
        if crypt is not None:
            item["frozen"] = comparison(evaluate([]), evaluate(inputs, True), idx)
        out[name] = item
    return out


def run(folder, download=False):
    folder = verify(folder, download, {FILE: SOURCE})
    with (folder / FILE).open() as f:
        rows = list(csv.DictReader(f))
    n, data = moments(rows)
    packet = (HERE.parents[2] / "evals/transfer_v3/packet.json").read_bytes()
    crypt = np.array(json.loads(packet)["crypt"]["moment"])
    return {
        "plan": hashlib.sha256((HERE / "COLONIES.md").read_bytes()).hexdigest(),
        "packet": hashlib.sha256(packet).hexdigest(),
        "samples": n,
        "donors": len(data),
        "adjusted": score(data, crypt),
        "raw": score(moments(rows, raw=True)[1], None),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    result = clean(run(args.directory, args.download))
    if args.check:
        if result != json.loads((HERE / "colonies.json").read_text()):
            raise SystemExit("Mismatch with the archive")
        print("Colony replay matches.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
