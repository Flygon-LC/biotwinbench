"""Public variant summary statistics only. Never read participant files."""

import gzip
import hashlib
import math
from collections import Counter
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import openpyxl

ST5 = "41588_2024_1884_MOESM4_ESM.xlsx"
ST7 = "41588_2026_2567_MOESM5_ESM.xlsx"
UK = "LTL_ukb_EUR_hg38_sumstats.txt.gz"
US = "LTL_aou_EUR_hg38_sumstats.txt.gz"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
ZEN = "https://zenodo.org/api/records/16689623/files/"
ZEN_AFR = "LTL_aou_AFR_hg38_sumstats.txt.gz"
ZEN_AMR = "LTL_aou_AMR_hg38_sumstats.txt.gz"
FILES = {
    ZEN_AFR: (
        ZEN + ZEN_AFR + "/content",
        "26d02c859e977da008fa8b3ee785a4f8e5b9f62173c7fde376065ae031e88333",
    ),
    ZEN_AMR: (
        ZEN + ZEN_AMR + "/content",
        "ed89ba877108f04827686ac03bcc707e0c993d278a6836776deb16132e6a4e0d",
    ),
    ST5: (
        PMC + "PMC11387196.1/" + ST5,
        "06a184d1ce1ad1d913afe58160086e8c2ae295c4ab4d84d51778cc34875545ee",
    ),
    ST7: (
        PMC + "PMC13083252.1/" + ST7,
        "de93789d572b2d2a89bf00a25d320a64a479cfc9cc5890ce64391cb409c4b891",
    ),
    UK: (
        ZEN + UK + "/content",
        "32570b60a49d33679ed8e8e3447e921496ce349b3c1ab6db940065cf0ac7b2ad",
    ),
    US: (
        ZEN + US + "/content",
        "39b8accf944ae03f303e9b7600560d6338ee2592dba18356010c20d696f1d566",
    ),
}
GROUPS = ("AFR", "AMR", "ASJ", "EAS", "SAS")


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected source bytes in {path.name}")


def inputs(folder, download=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = folder / name
        if download and not path.exists():
            tmp = folder / (name + ".partial")
            with urlopen(url, timeout=180) as f, tmp.open("wb") as out:
                copyfileobj(f, out)
            verify(tmp, digest)
            tmp.replace(path)
        verify(path, digest)


def table(path, index):
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return list(w.worksheets[index].values)
    finally:
        w.close()


def candidates(rows, trait):
    pool = [r for r in rows if r[0] == trait]
    selected = {}
    for r in sorted(pool, key=lambda r: (r[12], r[2])):
        if 1 <= r[1] <= 22:
            selected.setdefault(r[6], r)
    return list(selected.values()), {
        "source": len(pool),
        "autosomal": sum(r[1] <= 22 for r in pool),
        "unique": len(selected),
    }


def summary(path, keys):
    keys = {s.encode() for s in keys}
    out = {}
    with gzip.open(path) as f:
        if f.readline().split() != b"UID EAF BETA SE LOG10P N".split():
            raise ValueError("Unexpected schema")
        for line in f:
            name, _, tail = line.partition(b"\t")
            if name in keys:
                uid = name.decode()
                if uid in out:
                    raise ValueError("Duplicate variant")
                out[uid] = tuple(map(float, tail.split()[:3]))
    return out


def keys(r):
    return [f"{r[1]}:{r[2]}:{a}:{b}" for a, b in [r[4:6], r[4:6][::-1]]]


def align(row, data):
    # Both deposited files follow REF:ALT. ST7 names the fourth field explicitly.
    match = [k for k in keys(row) if k in data]
    if len(match) > 1:
        raise ValueError("Multiple orientations")
    if not match:
        return None
    k = match[0]
    f, b, s = data[k]
    if not all(map(math.isfinite, (f, b, s))) or s <= 0 or not 0 <= f <= 1:
        return None
    return (f, b, s) if k.endswith(":" + row[5]) else (1 - f, -b, s)


def build(folder):
    folder = Path(folder)
    rows = table(folder / ST5, 5)
    gold = {
        r[2][3:]: (r[4], float(r[5]), float(r[6]))
        for r in table(folder / ST7, 7)
        if r[:2] == ("AoU", "EUR")
    }
    need = {k for r in rows[1:] for k in keys(r)}
    uk = summary(folder / UK, need)
    us = summary(folder / US, need | set(gold))
    agree = sum(
        k.split(":")[-1] == a
        and k in us
        and abs(us[k][0] - f) < 0.011
        and us[k][1] * b > 0
        for k, (a, f, b) in gold.items()
    )
    ref = [(r, align(r, uk)) for r in rows[1:] if r[0] == "qPCR"]
    valid = [
        b * r[10] > 0 for r, v in ref if v for f, b, s in [v] if abs(f - r[8]) <= 0.1
    ]
    if (
        agree != 76
        or any(k not in us for k in gold if not k.startswith("X:"))
        or len(gold) != 80
        or len(valid) < 80
        or sum(valid) < 0.95 * len(valid)
    ):
        raise ValueError("Effect orientation failed source checks")
    return (
        rows,
        uk,
        us,
        {
            "us_checks": len(gold),
            "us_pass": agree,
            "uk_checks": len(valid),
            "uk_pass": sum(valid),
        },
    )


def panel(data, trait):
    rows, uk, us, _ = data
    selected, audit = candidates(rows, trait)
    losses = Counter()
    panel = []
    for r in selected:
        if any(all(k in source for k in keys(r)) for source in (uk, us)):
            losses["ambiguous"] += 1
            continue
        left, right = align(r, uk), align(r, us)
        if not left or not right:
            losses["no_pair"] += 1
            continue
        if max(abs(left[0] - r[8]), abs(right[0] - r[8])) > 0.1:
            losses["frequency"] += 1
            continue
        seq = r[10] if trait == "TelSeq" else 2 * math.sqrt(0.77) * r[10] - left[1]
        panel.append(
            {
                "chrom": r[1],
                "locus": r[6],
                "gene": r[13],
                "distance": r[14],
                "seq": seq,
                "pcr": left[1],
                "y": right[1],
                "se": right[2],
                "z": abs(r[10] / r[11]),
                "groups": dict(
                    zip(GROUPS, [r[i + 1 : i + 3] for i in range(16, 36, 4)])
                ),
            }
        )
    return panel, {**audit, **losses, "paired": len(panel)}
