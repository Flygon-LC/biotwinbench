"""Recheck the fixed sequencing map in three published imaging tables."""

import argparse
import html
import json
import re
import urllib.request
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import gain, shortest
from studies.telomere.inheritance.evaluate import clean

from .paired import rank
from .sources import ARMS, HERE, verify
from .transfer import analyze, load

PLAN = "ff0a836438f1082b2ef0b3d19a657f5635389bfc09587517620b948400bb0045"
URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3114248/"
HASH = "2f7e0434c5c72f8756e261a5a4b9dceb51df84699f383ef50887e7b276c3fe33"
PDF = "aging-12-103453-s001..pdf"
FILE = {
    PDF: (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC7343506.1/" + PDF,
        "9a6d7ac9c4c5713ecc637d461dd9d4d2963a743990b8c43a0b2a2787b20d106b",
    )
}


def check_plan():
    if sha256((HERE / "TAIL.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed tail plan")


def table(text):
    # Hash the canonical cells, excluding the changing markup around Table 1.
    t = re.search(r"<table\b[^>]*>(.*?)</table>", text, re.DOTALL)
    if not t:
        raise ValueError("No imaging table")
    data = [
        [
            html.unescape(re.sub("<[^>]+>", "", c)).strip()
            for c in re.findall("<t[hd][^>]*>(.*?)</t[hd]>", r, re.DOTALL)
        ]
        for r in re.findall("<tr.*?>(.*?)</tr>", t[1], re.DOTALL)
    ]
    return json.dumps(data, separators=(",", ":")).encode()


def tissue(folder, download):
    dest = folder / "PMC3114248-table1.json"
    if download and not dest.exists():
        with urllib.request.urlopen(URL, timeout=60) as f:
            b = table(f.read().decode())
        if sha256(b).hexdigest() != HASH:
            raise ValueError("Unexpected Table 1")
        with dest.open("xb") as f:
            f.write(b)
    raw = dest.read_bytes()
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("Invalid Table 1")
    rows = json.loads(raw)
    by_arm = {
        "chr" + r[i]: (float(r[i + 1]), float(r[i + 3]))
        for r in rows[3:]
        for i in (0, 6)
    }
    return np.array([by_arm[a] for a in ARMS]).T


def single(path):
    from pypdf import PdfReader

    page = PdfReader(path).pages[5].extract_text().split("Supplementary Table 6")[0]
    m = re.findall(
        r"(?m)^(\d+)\s+([\d.]+)\s*\(±[\d.]+\)\s+([\d.]+)\s*\(±[\d.]+\)", page
    )
    if [int(x[0]) for x in m] != list(range(1, 23)):
        raise ValueError("Invalid Table 5")
    return np.array([float(a) for r in m for a in r[1:]])


def study(folder, download=False):
    check_plan()
    a, r, ids, sets = load(folder, download)
    verify(folder, download, FILE)
    healthy, cml = tissue(folder, download)
    med = single(folder / PDF)
    out = {}
    wise = rank(sets["fish"][0])
    for k, y in (("healthy", healthy[ids]), ("cml", cml[ids]), ("line", med[ids])):
        d = analyze(a, r, ids, y)
        obs = np.array([row[2] for row in d.pop("display")])
        d["wise_mse"] = np.mean((obs - wise) ** 2)
        d["wise_recall"] = shortest(y) @ shortest(wise) / (len(y) // 3)
        d["vs_wise"] = gain(np.array([d["mse"]["fixed"]]), (obs - wise) ** 2)
        out[k] = d
    return {"plan": PLAN, "results": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = (
        json.dumps(clean(study(o.directory, o.download)), indent=2, allow_nan=False)
        + "\n"
    )
    path = HERE / "imaging.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Imaging comparison changed")
        print("Imaging comparison matches.")
    else:
        path.write_text(body)
