"""Check the twin observations directly in the published workbook using Python alone."""

import json
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

DIGEST = "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269"
COLUMNS = {
    "telomere": "G",
    "physiological": "L",
    "cognition": "M",
    "functional": "N",
    "frailty": "O",
}


def two_sided(d):
    """Exact probability under exchange of the two scores within each family."""
    ways = Counter({0: 1})
    for delta in d:
        new = Counter()
        for offset, n in ways.items():
            new[offset + delta] += n
            new[offset - delta] += n
        ways = new
    return sum(v for k, v in ways.items() if abs(k) >= abs(sum(d))) / 2 ** len(d)


def order(a, b):
    if None in (*a, *b):
        return None
    prod = (a[0] - b[0]) * (a[1] - b[1])
    return 2 if prod > 0 else 0 if prod < 0 else 1


def run(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("expected pinned workbook")
    with ZipFile(path) as z:
        xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    family = defaultdict(lambda: defaultdict(list))
    for row in xml.findall(".//{*}row")[1:]:
        fields = {c.get("r")[0]: c.findtext("{*}v") for c in row}
        data = {k: Decimal(fields[k]) if fields.get(k) else None for k in "FGLMNO"}
        if data["G"] is not None:
            family[fields["C"]][fields["B"]].append(data)
    results = []
    for members in family.values():
        if len(members) != 2:
            continue
        a, b = [sorted(z, key=lambda d: d["F"]) for z in members.values()]
        if abs(a[0]["F"] - b[0]["F"]) > 1:
            continue
        threshold = max(a[0]["F"], b[0]["F"]) + 5
        later = [next((q for q in v if q["F"] >= threshold), None) for v in (a, b)]
        if None in later or abs(later[0]["F"] - later[1]["F"]) > 1:
            continue
        results.append(
            {
                k: order((a[0][col], later[0][col]), (b[0][col], later[1][col]))
                for k, col in COLUMNS.items()
            }
        )
    out = {}
    for k in COLUMNS:
        complete = [r for r in results if r[k] is not None]
        differences = [r[k] - r["telomere"] for r in complete]
        out[k] = {
            "n": len(complete),
            "same": sum(r[k] == 2 for r in complete),
            "ties": sum(r[k] == 1 for r in complete),
            "telomere_same": sum(r["telomere"] == 2 for r in complete),
            "wins": sum(d > 0 for d in differences),
            "losses": sum(d < 0 for d in differences),
            "swap_p": two_sided(differences),
        }
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2))
