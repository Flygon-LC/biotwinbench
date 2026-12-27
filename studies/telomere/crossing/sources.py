"""Build two disjoint national samples without exporting survey identifiers."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyreadstat as ps


def verify(folder, download=False, inventory="inputs.json"):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    for name, (link, digest) in json.loads(
        Path(__file__).with_name(inventory).read_text()
    ).items():
        f = folder / name
        if f.is_file():
            d = f.read_bytes()
        elif download:
            with urlopen(link, timeout=90) as response:
                d = response.read()
        else:
            raise FileNotFoundError(f)
        if hashlib.sha256(d).hexdigest() != digest:
            raise ValueError("Input changed: " + name)
        if not f.exists():
            with f.open("xb") as out:
                f.chmod(0o600)
                out.write(d)
    return folder


def records(filename):
    data, _ = ps.read_xport(filename, encoding="LATIN1", output_format="dict")
    cols = {k.upper(): v for k, v in data.items()}
    ids = cols.pop("SEQN")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate survey key")
    return {
        i: dict(zip(cols, row, strict=True))
        for i, row in zip(ids, zip(*cols.values(), strict=True), strict=True)
    }


def activity(code, unable, *, us=False, inclusive=False):
    if unable:
        return 1
    if us:
        if code in (1, 2, 3, 4):
            return int(code > 1)
    else:
        if code == 2:
            return 0
        if code in (1, 3) or (code == 4 and inclusive):
            return 1
    return np.nan


def eligible(row):
    v = np.asarray(row, float)
    return np.all(np.isfinite(v)) and v[0] >= 61 and 1 <= v[4] <= 5 and min(v[7:11]) > 0


def usa(folder, year):
    old = year == 1999
    later = year >= 2003
    suffix = "" if old else "_" + chr(65 + (year - 1999) // 2)
    data = records(folder / f"DEMO{suffix}.xpt")
    tests = (
        ["TELO_A", "LAB18", "LAB11"]
        if old
        else ["TELO_B", "L40_B", "L11_B"]
        if not later
        else [
            f + suffix for f in (["L40", "L11"] if year == 2003 else ["BIOPRO", "CRP"])
        ]
    )
    for table in tests + ["SMQ" + suffix, "HUQ" + suffix, "PFQ" + suffix]:
        for i, d in records(folder / f"{table}.xpt").items():
            data[i].update(d)
    for line in (
        (folder / f"NHANES_{year}_{year + 1}_MORT_2019_PUBLIC.dat")
        .read_text()
        .splitlines()
    ):
        if line[14] != "1" or not line[45:48].strip().isdigit():
            continue
        d = data[int(line[:6])]
        g = d.get
        age = g("RIDAGEYR")
        if age < 61 or g("WTMEC2YR") <= 0 or (not later and not g("TELOMEAN")):
            continue
        dead = line[15] == "1"
        months = int(line[45:48])
        if not dead and months < 60:
            continue
        if not (g("SMQ020") == 2 or (g("SMQ020") == 1 and g("SMQ040") in (1, 2, 3))):
            continue
        unable = g("PFQ054" if later else "PFQ055") == 1
        crp = g("LBXCRP")
        cr = g("LBXSCR" if old or later else "LBDSCR")
        if crp is None or cr is None:
            continue
        row = [
            age,
            g("RIAGENDR") == 1,
            g("SMQ040") == 3,
            g("SMQ040") in (1, 2),
            g("HUQ010"),
            *(
                activity(g(("PFQ061" if later else "PFQ060") + k), unable, us=True)
                for k in "BC"
            ),
            10 * crp,
            1.013 * cr + 0.147 if old else 0.978 * cr - 0.016 if year == 2005 else cr,
            g("LBXSGL"),
            1.0 if later else g("TELOMEAN"),  # placeholder only in T/S-free comparisons
            dead and months <= 60,
            year * 1000 + g("SDMVSTRA"),
            g("SDMVPSU"),
        ]
        if eligible(row):
            yield row


def costa(folder, inclusive):
    data, _ = ps.read_dta(folder / "pone.0152486.s003.dta", output_format="dict")
    for i, values in enumerate(zip(*data.values(), strict=True)):
        d = dict(zip(data, values, strict=True))
        death = d["DIED5"]
        if death not in (0, 1) or (not death and d["exp5"] < 5):
            continue
        if d["EV10"] not in (1, 2) or (d["EV10"] == 2 and d["EV8"] not in (1, 2)):
            continue
        row = [
            d["age"],
            d["SEX"] == 1,
            d["EV8"] == 1 and d["EV10"] == 2,
            d["EV10"] == 1,
            d["C1"],
            *(activity(d[k], d["D1"] == 2, inclusive=inclusive) for k in ["D2", "D3"]),
            d["PCRCENAHC"],
            d["CRS"],
            d["GLUCAJU"],
            d["ts_adj2"],
            death,
            0,
            i,
        ]
        if eligible(row):
            yield row


def load(folder, download=False):
    folder = verify(folder, download)
    return (
        np.array([r for y in (1999, 2001) for r in usa(folder, y)], float),
        *(np.array(list(costa(folder, i)), float) for i in [False, True]),
    )
