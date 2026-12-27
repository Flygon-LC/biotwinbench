"""Optional independent htslib check against downloaded BGZF ranges."""

import json
import sys
import tempfile
from pathlib import Path

import pysam

ROOT = Path(__file__).resolve().parent


def check(folder):
    pc = json.loads((ROOT.parent / "genetics/summary.json").read_text())
    main = {
        r[3]: (r[1], r[2], r[4], r[5], r[8])
        for r in pc["uk"]
        if r[0] == "PC1" and r[1] <= 22
    }
    usa = {
        k: (*k.split(":"), v[0])
        for k, v in json.loads((ROOT / "usa.json").read_text()).items()
    }
    fresh = {
        k: (*v[0].split(":"), v[1])
        for k, v in json.loads((ROOT / "fresh.json").read_text())["markers"].items()
    }
    screen = {
        k: (*k.split(":"), v[0])
        for k, v in json.loads((ROOT / "screen.json").read_text())["markers"].items()
    }
    for id, label in [
        (90984755, "susceptibility"),
        (90399720, "ehr"),
        (90258669, "fvc"),
        (90258670, "dlco"),
        (90295971, "survival"),
    ]:
        panels = [(label, main)]
        if label in ["susceptibility", "ehr"]:
            dest = "clinical" if label == "susceptibility" else "ehr"
            panels.extend(
                [
                    ("usa_" + dest, usa),
                    ("fresh_" + dest, fresh),
                    ("screen_" + dest, screen),
                ]
            )
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "study.gz"
            with file.open("wb") as f:
                for chunk in folder.glob(f"{id}-*.bgz"):
                    f.seek(int(chunk.name.split("-")[1]))
                    f.write(chunk.read_bytes())
            with pysam.TabixFile(str(file), index=str(folder / f"{id}.tbi")) as data:
                for name, rows in panels:
                    result = json.loads((ROOT / (name + ".json")).read_text())
                    if result["source"] != id:
                        raise ValueError("Wrong accession")
                    matched = {}
                    for key, (ch, pos, a, b, af) in rows.items():
                        if max(len(a), len(b)) > 1 or not 0.01 <= af <= 0.99:
                            continue
                        for line in data.fetch(str(ch), int(pos) - 1, int(pos)):
                            fields = line.split("\t")
                            if int(fields[1]) != int(pos) or sorted(
                                fields[2:4]
                            ) != sorted([a, b]):
                                continue
                            if rows is fresh and fields[8] != key:
                                continue
                            v, se, f = map(float, fields[4:7])
                            if fields[2] == a:
                                v, f = -v, 1 - f
                            if 0.01 <= f <= 0.99 and abs(f - af) <= 0.1 and se > 0:
                                if key in matched:
                                    raise ValueError("Ambiguous allele")
                                matched[key] = [v, se, f]
                    if matched != result["aligned"]:
                        raise ValueError(
                            f"Check {name} {set(matched) ^ set(result['aligned'])}"
                        )
                    print(name, len(matched))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
