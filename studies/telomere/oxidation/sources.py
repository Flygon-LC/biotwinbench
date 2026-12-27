"""Join public WASH Benefits analysis files by the published study key only."""

import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from biotwinbench.simulators.telomere_oxidation import Panel

HERE = Path(__file__).resolve().parent
PLAN = "c6c8850305b37094e66c293a5e96a2b46977d919e9610e3d5cded5206b372cb0"
HASHES = {
    "xhsgw": "860515233cbad326a387760c58c514e4b3cf9761cd01ccdd3aa01f06db4d6e76",
    "nfyh8": "17efee1004136f99af9608f61b843ee229dcef5772c7988a9d6531f0134fdfa2",
    "84dhz": "76facdf7e1465d250dd8362b2eb10b32e7aa7c7f10b718952686afd39661df2b",
}
COMMON = "dataid clusterid block tr sex"
BODY = ("laz", "waz", "hcz")
STOOL = ("ln_mpo", "ln_neo", "ln_aat")
OX = ("t2_f2_8ip", "t2_f2_23d", "t2_f2_VI", "t2_f2_12i")
SUGAR = ("ln_L_conc_t2", "ln_M_conc_t2")
FIELDS = {
    "xhsgw": (
        "momage",
        "momheight",
        "month_ht2",
        "ageday_ht2",
        "ageday_ht3",
        "ageday_at2",
        "ageday_at3",
    )
    + tuple(s + "_t" + i for i in "23" for s in ("TS", *BODY)),
    "nfyh8": ("ageday_ut2", "month_ut2", *OX),
    "84dhz": ("ageday_ut2", "month_ut2", "ageday_st2", "ageday_st3", *SUGAR)
    + tuple(s + i for i in "23" for s in STOOL),
}
MISSING = {"", "NA", "."}


def check():
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")


def read(stream, code):
    reader = csv.DictReader(stream)
    fields = (*COMMON.split(), *FIELDS[code])
    if (
        not reader.fieldnames
        or len(set(reader.fieldnames)) != len(reader.fieldnames)
        or not set(fields) <= set(reader.fieldnames)
    ):
        raise ValueError("Unexpected source columns")
    rows = [{f: r[f] for f in fields} for r in reader]
    counts = Counter(r["dataid"] for r in rows)
    return {
        r["dataid"]: r
        for r in rows
        if counts[r["dataid"]] == 1 and r["dataid"] not in MISSING
    }


def parse(tables):
    body, stress, gut = (tables[k] for k in HASHES)
    common = sorted(body.keys() & stress.keys() & gut.keys())
    rows = []
    clusters = {}
    for key in common:
        a, b, c = body[key], stress[key], gut[key]
        if (
            b["sex"] not in ("0", "1")
            or ("male" if b["sex"] == "1" else "female") != a["sex"]
            or c["sex"] != a["sex"]
        ):
            raise ValueError("Sex coding disagreement")
        if any(
            len({a[v], b[v], c[v]}) != 1 for v in ("clusterid", "block", "tr")
        ) or any(b[v] != c[v] for v in ("ageday_ut2", "month_ut2")):
            raise ValueError("Conflicting links")
        allcols = {**a, **b, **c}
        if any(v in MISSING for v in allcols.values()):
            continue
        if clusters.setdefault(a["clusterid"], a["block"]) != a["block"] or a[
            "tr"
        ] not in ("Nutrition + WSH", "Control"):
            raise ValueError("Unexpected assignment")
        r = {k: float(v) for k, v in allcols.items() if k not in COMMON.split()}
        if not np.isfinite(list(r.values())).all():
            raise ValueError("Invalid measurements")
        gap = min(r[k] for k in ("ageday_ht3", "ageday_at3", "ageday_st3")) - max(
            r[k] for k in ("ageday_ht2", "ageday_at2", "ageday_ut2", "ageday_st2")
        )
        if min(r["TS_t2"], r["TS_t3"], gap) <= 0:
            continue
        angle = 2 * np.pi * r["month_ht2"] / 12
        ctx = [
            r["ageday_ht2"],
            int(b["sex"]),
            np.sin(angle),
            np.cos(angle),
            int(a["tr"] == "Nutrition + WSH"),
            r["momage"],
            r["momheight"],
        ]

        def visit(i, r=r):
            return np.array(
                [
                    np.log(r["TS_t" + i]),
                    *(r[k + "_t" + i] for k in BODY),
                    *(r[k + i] for k in STOOL),
                ]
            )

        start = visit("2")
        rows.append(
            (
                ctx,
                start,
                [r[k] for k in OX],
                [r[k] for k in SUGAR],
                visit("3") - start,
                a["block"],
                a["clusterid"],
                gap,
            )
        )
    if not rows:
        raise ValueError("No matches")
    ctx, start, ox, sugar, change, blocks, cluster, gaps = map(
        np.asarray, zip(*rows, strict=True)
    )
    block, labels = np.unique(blocks, return_inverse=True)
    meta = {
        "common": len(common),
        "complete": len(ctx),
        "blocks": len(block),
        "clusters": len(np.unique(cluster)),
        "gap_days": np.percentile(gaps, [0, 50, 100]).tolist(),
        "assigned": int(ctx[:, 4].sum()),
    }
    return Panel(ctx, start, ox, sugar, change, labels), meta


def load(folder, download=False):
    check()
    folder = Path(folder).expanduser().resolve()
    if folder.is_relative_to(HERE.parents[2]):
        raise ValueError("Use an external private cache")
    tables = {}
    for code, digest in HASHES.items():
        path = folder / code
        if download and not path.exists():
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with urlopen(f"https://osf.io/download/{code}/", timeout=120) as response:
                data = response.read(2_000_000)
            if sha256(data).hexdigest() != digest:
                raise ValueError("Changed download")
            with path.open("xb") as output:
                path.chmod(0o600)
                output.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed source")
        with path.open(encoding="utf-8-sig", newline="") as fp:
            tables[code] = read(fp, code)
    return parse(tables)
