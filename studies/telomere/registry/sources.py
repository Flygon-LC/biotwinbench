"""Optional online source audit. Inspect pinned figures manually for transcribed counts."""

import argparse
import functools
import html
import json
import operator
import re
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10695771.1/"
FILES = {
    "PMC10695771.1.xml": "e46a3237be43ea6874a3d3dab0b3c92b74aef94de03f51f70f60e4ef32dda3bb",
    "ERJ-00441-2023.02.jpg": "1d65c9f962714890837fb7809014f9727ffba9c836ba1f7a6d36688c5b2ddff3",
    "ERJ-00441-2023.03.jpg": "14b7352b4a90f23592c04b00e79c29149f24909e1ca9c0ffa0f79d1f07039143",
    "ERJ-00441-2023.Supplement.pdf": "0f067ee3e31eababcb22325bbcebe6ebbc6404d064278b27a946b4560e959346",
}


def audit_zhang(raw, z):
    root = ET.fromstring(raw)

    def text(cell):
        return " ".join("".join(cell.itertext()).split())

    for k, t in enumerate(list(root.iter("table-wrap"))[:2]):
        rows = {
            text(e[0]): [text(v) for v in e[1:3]] for e in t.iter("tr") if len(e) > 2
        }
        for j in (0, 1):
            for label, expected in [
                ("UIP", [[54, 78], [8, 38]]),
                ("Honeycombing", [[75, 121], [22, 56]]),
                ("CTD-ILD", [[114, 119], [18, 18]]),
            ]:
                if (
                    int(
                        next(v for l, v in rows.items() if l.startswith(label))[
                            j
                        ].split()[0]
                    )
                    != expected[k][j]
                ):
                    raise ValueError("scan count")
            found = [int(rows[d][j].split()[0]) for d in ["fHP", "uILD"]]
            if found != z["cohort_by_diagnosis_size"][j][k]:
                raise ValueError("wrong diagnosis count")
            if (
                int(rows["LTL <10th percentile"][j].split()[0])
                != [[57, 65], [21, 63]][k][j]
            ):
                raise ValueError("wrong cutoff count")
        if (
            int(
                next(v for label, v in rows.items() if label.startswith("CTD-ILD"))[
                    0
                ].split()[0]
            )
            != [114, 18][k]
        ):
            raise ValueError("CTD count")
    for expected in ["uILD (33%)", "fHP (28%)", "CTD-ILD (12%)"]:
        if expected not in text(root):
            raise ValueError("printed prevalence changed")


def audit_newton(raw, d):
    tables = re.findall(r"<table\b[^>]*>(.*?)</table>", raw.decode(), re.DOTALL)
    if len(tables) != 5:
        raise ValueError("Newton tables unavailable")
    for i, name in [(0, "PANTHER"), (2, "ACE")]:
        s = " ".join(html.unescape(re.sub("<[^>]*>", " ", tables[i])).split())
        n = list(map(int, re.findall(r"LTL [<≥] ?10th %ile \( n = (\d+) \)", s)))
        e = list(map(int, re.findall(r"(\d+) \(\d+\)", s.split("Composite")[-1])[:4]))
        if [list(v) for v in zip(n, e, strict=True)] != functools.reduce(
            operator.iadd, d[name], []
        ):
            raise ValueError(f"{name} table changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    data = json.loads(Path(__file__).with_name("counts.json").read_text())
    for name, h in FILES.items():
        f = cache / name
        if f.exists():
            raw = f.read_bytes()
        else:
            with urlopen(BASE + name, timeout=45) as stream:
                raw = stream.read(2000000)
        if sha256(raw).hexdigest() != h:
            raise ValueError(name)
        if name.endswith(".xml"):
            audit_zhang(raw, data["zhang"])
        if not f.exists():
            f.write_bytes(raw)
    print(
        "Zhang tables and source hashes verified. Inspect the two JPEG files and Supplement Table E1 and Figure E6 against the transcription."
    )
    with urlopen(
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC6680304/", timeout=45
    ) as stream:
        audit_newton(stream.read(2000000), data["newton"])
    print("Newton composite counts and denominators match.")


if __name__ == "__main__":
    main()
