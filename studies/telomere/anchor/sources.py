"""Public clinical table and previously pinned reference workbook. Do not export rows."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import numpy as np

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC11265777.1/PMC11265777.1.xml"
HASH = "9363f0363bc2977903ae4609fc1bba68526694a54421e61bfbdf2d2e9001b6c9"
PLAN = "eb452645aeb27b55db48f1c5fe55124f0ce0533a483b7c96276b6707dddd148b"


def clinical(raw):
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("clinical XML changed")
    table = ET.fromstring(raw).findall(".//table-wrap")[1]
    cols = [" ".join(c.itertext()) for c in table.findall(".//th")]
    if cols[1::2] != [
        "Lymphocytes",
        "Granulocytes",
        "Naive T cells",
        "Memory T cells",
        "B cells",
        "NK/NKT cells",
        "Average deltaTL (kb)",
    ]:
        raise ValueError("table headers changed")
    rows = []
    for tr in table.findall(".//tbody/tr"):
        row = tr.findall("td")
        if len(row) == 1:
            continue
        if len(row) != 14:
            raise ValueError("unexpected cell count")
        values = np.array([float(c.text) if c.text else np.nan for c in row[2::2]])
        if abs(np.nanmean(values) - float(row[-1].text)) > 0.011:
            raise ValueError("printed mean mismatch")
        rows.append(values[[2, 3, 4, 5, 1]])
    x = np.array(rows)
    ok = np.isfinite(x).all(1)
    if len(x) != 22 or ok.sum() != 20:
        raise ValueError("external coverage changed")
    return x[ok]


def load(folder, download=False):
    from studies.telomere.hematology.sources import load as blood

    if sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan changed")
    ss = []
    for x, sex in blood(folder, download).values():
        y = np.column_stack([x[:, [2, 3, 4, 6, 5, 0]], sex])
        ss.append(y[(x[:, 0] >= 18) & np.isfinite(x).all(1)])
    if list(map(len, ss)) != [75, 270]:
        raise ValueError("healthy coverage changed")
    path = folder / "11265777.xml"
    if download and not path.exists():
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        clinical(raw)
        with path.open("xb") as f:
            f.write(raw)
    return ss, clinical(path.read_bytes())
