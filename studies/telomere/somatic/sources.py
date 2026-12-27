"""Local, hash-pinned study table readers. Keep individual observations in memory."""

import re
import time
import warnings
from collections import defaultdict
from hashlib import sha256
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators.telomere_somatic import Series

FILES = {
    "forward": (
        "hg19",
        "hg19ToHg38.over.chain.gz",
        "3830230bea2d5850e61b088edb25ec667eeb08df555a53ec3ac25c2a3542302d",
    ),
    "reverse": (
        "hg38",
        "hg38ToHg19.over.chain.gz",
        "14a712e8e147d9fc8e9d87d51977b46f6f8ddb93efbe5d0843d86b6205f587b1",
    ),
    "later": (
        "PMC9177423.1",
        "41586_2022_4785_MOESM7_ESM.xlsx",
        "56365b4a44bbf46a7f2ade47e1d25573faa227ccaf2d2fcca3e2d56d9b3530f0",
    ),
    "sardinia": (
        "PMC9177423.1",
        "41586_2022_4785_MOESM5_ESM.xlsx",
        "302e01e3fee1abc42de8af66bf2230b1460d20b3b9962797293b31604e84e1ba",
    ),
    "whi": (
        "PMC9128083.1",
        "12979_2022_278_MOESM2_ESM.xlsx",
        "f7d459b6594976699788a50e2ed80dbedfe438b0f57efe6444f26d40ede2c74a",
    ),
    "association": (
        "PMC12425810.1",
        "41588_2025_2296_MOESM4_ESM.xlsx",
        "4943836bd8bae0348ae4d23356a6dacdcd4b67bbd9627e9fca7865ad08dcdfcc",
    ),
}


def fetch(folder, download=False):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    files = {}
    for k, (article, f, digest) in FILES.items():
        path = folder / f
        if not path.exists() and download:
            for i in range(3):
                try:
                    with urlopen(
                        f"https://pmc-oa-opendata.s3.amazonaws.com/{article}/{f}"
                        if article.startswith("PMC")
                        else f"https://hgdownload.soe.ucsc.edu/goldenPath/{article}/liftOver/{f}",
                        timeout=60,
                    ) as response:
                        data = response.read(5000000)
                    break
                except OSError:
                    if i == 2:
                        raise
                    time.sleep(3)
            if sha256(data).hexdigest() != digest:
                raise ValueError("Source changed " + f)
            with path.open("xb") as out:
                out.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong checksum " + f)
        files[k] = path
    return files


def association(file):
    book = load_workbook(file, read_only=True, data_only=True)
    try:

        def table(n):
            sheet = book[f"SupplementaryTable{n}"]
            return {
                k: v for k, v, *rest in list(sheet.values)[2:] if k and v is not None
            }

        uk, us, measured = table(1), table(5), table(7)
        keys = tuple(sorted(set(uk) - {"All CH", "autosomal mCA", "LOY", "LOX"}))
        if len(keys) != 14 or not set(keys) <= measured.keys():
            raise ValueError("Unexpected groups")
        proxy = -np.log(np.array([uk[k] for k in keys])) / 0.1
        other = -np.array([measured[k] for k in keys]) / 0.1
        mean = proxy.copy()
        m = [i for i, k in enumerate(keys) if k.startswith("DNMT3A")]
        mean[m] = mean[m].mean()
        covered = np.array([k.split("_")[0] in us for k in keys])
        alt = -np.log([us.get(k.split("_")[0], 1.0) for k in keys]) / 0.1
        return keys, {"uk": proxy, "measured": other, "mean": mean, "us": alt}, covered
    finally:
        book.close()


def records(file, whi):
    book = load_workbook(file, read_only=True, data_only=True)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unknown extension is not supported.*",
                module="openpyxl.*",
            )
            rows = list(book.worksheets[0].values)
    finally:
        book.close()
    j = next(i for i, r in enumerate(rows) if "Sample ID" in r)
    header = rows[j]
    ans = defaultdict(dict)
    for r in rows[j + 1 :]:
        d = dict(zip(header, r, strict=False))
        age = d.get("Age (Blood Draw)" if whi else "Age")
        if age is None:
            continue
        g = d["Gene"]
        if g == "DNMT3A":
            p = d["Protein Change" if whi else "Protein"]
            g = (
                "DNMT3A_R882"
                if re.search("R882|Arg882", str(p), re.IGNORECASE)
                else "DNMT3A_other"
            )
        # Variant metadata are used only to match repeated measurements in one study.
        person = d["Sample ID"]
        fields = (
            ("CHR", "Position (hg19)", "REF", "ALT")
            if whi
            else ("Chromosome", "Start", "WT", "MT")
        )
        key = (g, *(d[name] for name in fields))
        runs = ans[person].setdefault(key, {})
        if age in runs:
            raise ValueError("Duplicate age within trajectory")
        v = d["VAF"]
        depth = d["Total Depth"] if whi else None
        counts = d["ALT_Count"] / depth if whi else v
        if not 0 <= v <= 1 or not 0 <= counts <= 1:
            raise ValueError("Fraction out of range")
        runs[age] = (v, depth, counts)
    return list(ans.values())


def select(people, keys, lo=0.02, hi=0.20, first=False, depth=False, recount=False):
    out = []
    for i, variants in enumerate(people):
        start = min(min(a) for a in variants.values())
        for (gene, *_), v in variants.items():
            if gene not in keys or start not in v:
                continue
            t = [k for k in v if k - start >= 2]
            if not t:
                continue
            stop = min(t) if first else max(t)
            if depth and any(
                v[k][1] is not None and v[k][1] < 200 for k in [start, stop]
            ):
                continue
            col = 2 if recount else 0
            f = v[start][col]
            if lo <= f <= hi:
                out.append((i, start, stop - start, keys.index(gene), f, v[stop][col]))
    return Series(*map(np.array, zip(*out, strict=True)))


def inventory(people):
    n = 0
    for variants in people:
        start = min(min(a) for a in variants.values())
        n += any(start in v and v[start][0] >= 0.02 for v in variants.values())
    return {
        "individuals": len(people),
        "variants": sum(len(z) for z in people),
        "baseline_ge_2": int(n),
        "measurements": sum(len(v) for z in people for v in z.values()),
    }
