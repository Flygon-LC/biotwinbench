"""Four healthy visit panels from public Stanford iPOP tables."""

import csv
import re
from collections import Counter, defaultdict
from itertools import combinations, pairwise

import numpy as np

from studies.telomere.tissues.sources import verify

FILES = {
    "clinical.txt": (
        "http://ipop_public.gbsc.os.scg.stanford.edu/HMP/clinical_tests/clinical_tests.txt",
        "5f233f117a24b2f72dceec6e6c70ec4bbf5196825043412787c4fb6707ef580f",
    ),
    "visit": (
        "http://hmp2-data.stanford.edu/script.php?table=visit",
        "7426ed6d44d8b21cf0b67cc08cdd3c512f95dc87e2a06002780f3372459f6d6c",
    ),
}


def window(events):
    candidates = []
    for days in combinations(sorted(events), 4):
        gaps = [b - a for a, b in pairwise(days)]
        if all(90 <= d <= 270 for d in gaps):
            candidates.append((sum((d - 180) ** 2 for d in gaps), days))
    return min(candidates)[1] if candidates else None


def stanford(folder, download=False):
    root = verify(folder, download, FILES)
    page = (root / "visit").read_text()
    headers = re.findall(r"<th>(.*?)</th>", page)
    visits = {}
    for row in re.findall(r"<tr>(.*?)</tr>", page)[1:]:
        m = dict(zip(headers, re.findall(r"<td>(.*?)</td>", row), strict=True))
        if m["VisitID"] in visits:
            raise ValueError("Duplicate visit key")
        visits[m["VisitID"]] = m
    with (root / "clinical.txt").open() as f:
        tab = list(csv.DictReader(f, delimiter="\t"))
    counts = Counter(r["VisitID"] for r in tab)
    data = defaultdict(dict)
    aliases, subjects = {}, {}
    for row in tab:
        key = row["VisitID"]
        if counts[key] != 1 or key not in visits:
            continue
        m = visits[key]
        a, b = m["SubjectID"], row["SubjectID"]
        if aliases.setdefault(a, b) != b or subjects.setdefault(b, a) != a:
            raise ValueError("Unmatched study keys")
        if m["Event"] != "Healthy" or row["CL4"] != "Healthy":
            continue
        try:
            hb, tg, tc, hdl = [float(row[k]) for k in ["A1C", "TGL", "CHOL", "HDL"]]
        except ValueError:
            continue
        if not np.isfinite([hb, tg, tc, hdl]).all() or min(hb, tg, tc, hdl) <= 0:
            continue
        day = int(m["CollectionDate"])
        if day in data[a]:
            raise ValueError("Duplicate day")
        data[a][day] = np.log([hb, tg, tc / hdl])
    panels = []
    for events in data.values():
        dates = window(events)
        if dates:
            panels.append([events[d] for d in dates])
    if len(panels) != 56:
        raise ValueError("Changed eligible count")
    return np.array(panels).transpose(1, 0, 2)
