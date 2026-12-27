"""Stop before scoring if even the most favorable remaining batches cannot qualify."""

import argparse
import csv
import json
import os
from hashlib import sha256
from pathlib import Path

from .sources import FILES, SELECTED, download, model, verified

HERE = Path(__file__).resolve().parent
PLAN = "34ad93062d72abedaf38b594cbca44cb4d53a04bfa695a8fb3ff131ba73a231c"


def coverage(w, sets):
    sites = set(w).intersection(*sets)
    mass = sum(abs(v) for k, v in w.items() if k in sites) / sum(map(abs, w.values()))
    return {
        "sites_at_most": len(sites),
        "absolute_weight_at_most": round(mass, 7),
        "fails": len(sites) < 0.9 * len(w) or mass < 0.9,
    }


def count(rows):
    blocks = {}
    ages = {}
    wide = [set(), set()]
    positive = 0
    for r in rows:
        group, status, batch, _ = r["randID"].split("_")
        b = int(int(batch) > 4)
        d, h, t = map(
            float, (r["AgeDonorAtTX"], r["AgeRecipAtTX"], r["YrsAfterReceivingTX"])
        )
        if blocks.setdefault(group, b) != b or ages.setdefault((d, h), group) != group:
            raise ValueError("Cluster mismatch")
        if t <= 0:
            continue
        if status != "R" or abs(float(r["AgeCells"]) - d - t) > 1e-5:
            raise ValueError("Inconsistent clock")
        positive += 1
        if abs(d - h) >= 10:
            wide[b].add(group)
    return {
        "groups": len(blocks),
        "positive_time_rows": positive,
        "wide_groups": list(map(len, wide)),
    }


def check(folder):
    folder = Path(folder).expanduser()
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    _, w = model(folder / "lu3.xlsx")
    p = folder / "comRand.csv"
    verified(p, FILES[-1][2])
    with p.open() as f:
        meta = list(csv.DictReader(f))
    if len(meta) != 334 or len({r["randID"] for r in meta}) != 334:
        raise ValueError("Metadata count")
    info = count(meta)
    probes = []
    for name, digest in SELECTED.items():
        path = folder / (name + ".sel")
        verified(path, digest)
        with path.open() as f:
            reader = csv.reader(f)
            next(reader)
            probes.append({r[0] for r in reader})
        info[name] = coverage(w, probes[-1:])
    info["intersection"] = coverage(w, probes)
    if not info["intersection"]["fails"]:
        raise ValueError("Coverage exclusion not established")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.download:
        download(args.directory.expanduser())
    output = json.dumps(check(args.directory), indent=2) + "\n"
    if args.check:
        if output != (HERE / "coverage.json").read_text():
            raise SystemExit("Unexpected preflight result")
        print("Coverage exclusion reproduced. No outcome scored.")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
