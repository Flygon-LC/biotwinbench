"""Rebuild the two aggregate iPOP panels from public Stanford files.

See spec/v2_ipop.md for source URLs, units, selection and timing limits.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path
from statistics import fmean, pstdev

NAMES = ("A1C", "CR", "ALT", "HGB", "HDL", "WBC")
CLINICAL = "ipop_public.gbsc.os.scg.stanford.edu.txt"
VISITS = "visit.html"
DIGESTS = {
    CLINICAL: "5f233f117a24b2f72dceec6e6c70ec4bbf5196825043412787c4fb6707ef580f",
    VISITS: "7426ed6d44d8b21cf0b67cc08cdd3c512f95dc87e2a06002780f3372459f6d6c",
}


def _source(raw_dir, name):
    data = (raw_dir / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected iPOP source digest for {name}")
    return data.decode("utf-8")


def _metadata(html):
    """The pinned HTML has one flat table with plain-text cells."""
    headers = re.findall(r"<th>(.*?)</th>", html)
    visits = {}
    for row in re.findall(r"<tr>(.*?)</tr>", html)[1:]:
        entry = dict(zip(headers, re.findall(r"<td>(.*?)</td>", row), strict=True))
        key = entry["VisitID"]
        if key in visits:
            raise ValueError("Duplicate visit in Stanford visit table")
        visits[key] = entry
    return visits


def trajectories(visits, rows):
    """Select one complete, approximately semiannual series per participant."""
    counts = Counter(row["VisitID"] for row in rows)
    subjects = {}
    keys = {}
    eligible = defaultdict(dict)
    for row in rows:
        key = row["VisitID"]
        if key not in visits or counts[key] != 1:
            continue
        meta = visits[key]
        subject = meta["SubjectID"]
        alias = row["SubjectID"]
        # The portal and assay use distinct subject codes. Verify a bijection.
        if (
            subjects.setdefault(alias, subject) != subject
            or keys.setdefault(subject, alias) != alias
        ):
            raise ValueError("Ambiguous clinical to portal subject mapping")
        if row["CL4"] != "Healthy" or meta["Event"] != "Healthy":
            continue
        try:
            values = tuple(float(row[k]) for k in NAMES)
        except ValueError:
            continue
        if not all(map(math.isfinite, values)):
            continue
        day = int(meta["CollectionDate"])
        if day in eligible[subject]:
            raise ValueError("Duplicate complete healthy visit on one day")
        eligible[subject][day] = values

    series = {}
    for subject, events in eligible.items():
        candidates = []
        for days in combinations(sorted(events), 4):
            gaps = [b - a for a, b in pairwise(days)]
            if all(90 <= gap <= 270 for gap in gaps):
                candidates.append((sum((gap - 180) ** 2 for gap in gaps), days))
        if candidates:
            _, best = min(candidates)
            series[subject] = tuple(events[day] for day in best)
    return series


def split(series):
    """Split whole participants, independent of measured values."""
    ordered = sorted(series, key=lambda key: hashlib.sha256(key.encode()).digest())
    half = len(ordered) // 2
    return [series[k] for k in ordered[:half]], [series[k] for k in ordered[half:]]


def panels(train, test):
    """Share only development scaling, preserving joint cross-visit moments."""
    early = list(zip(*(v for trajectory in train for v in trajectory[:2]), strict=True))
    mean = [fmean(c) for c in early]
    sd = [pstdev(c) for c in early]
    if not all(s > 0 for s in sd):
        raise ValueError("Constant development channel")

    def summarize(group):
        vectors = [
            [1.0] + [(x - mean[j]) / sd[j] for v in trajectory for j, x in enumerate(v)]
            for trajectory in group
        ]
        columns = list(zip(*vectors, strict=True))
        moment = [
            [round(fmean(a * b for a, b in zip(x, y, strict=True)), 9) for y in columns]
            for x in columns
        ]
        return {
            "ipop": {
                "names": list(NAMES),
                "n": len(group),
                "mean": [round(x, 9) for x in mean],
                "sd": [round(x, 9) for x in sd],
                "moment": moment,
            }
        }

    return summarize(train), summarize(test)


def build(raw_dir: Path) -> tuple[dict, dict]:
    visits = _metadata(_source(raw_dir, VISITS))
    rows = list(csv.DictReader(io.StringIO(_source(raw_dir, CLINICAL)), delimiter="\t"))
    series = trajectories(visits, rows)
    if (len(visits), len(rows), len(series)) != (1416, 969, 54):
        raise ValueError("Unexpected Stanford visit, clinical or trajectory count")
    return panels(*split(series))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    train, test = build(args.raw_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for label, report in (("train", train), ("test", test)):
        path = args.out_dir / f"ipop_{label}.json"
        path.write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
