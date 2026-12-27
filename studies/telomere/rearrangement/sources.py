"""Load only published summary features for each specimen. Emit no identifiers."""

import csv
import time
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook

XENA = "https://pcawg.xenahubs.net/download/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7002710.1/"
U = "41588_2022_1211_MOESM18_ESM.xlsx"
B = "41588_2022_1211_MOESM4_ESM.xlsx"
ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"

FILES = {
    "uk": (U, "cdadb356ff8295ac43636f0fdddb8ddf94173f7d91edae95dcc4b8708edae452"),
    "clinical": (B, "4a967e17e5e92aa220d77f12cabe85e1519bc783586ef9d19a66ee4c33f3d022"),
    "assay": (
        "41467_2019_13824_MOESM3_ESM.xlsx",
        "2f8df7587bda93f12caa1a1020bdeb52240e80e7a88b855d764dad2fd3b99f68",
    ),
    "surv": (
        "survival_sp",
        "ca0408b1306f688b1518f2c7796edfdcf7d5eefec052e4a6b3db2018aa59d5ad",
    ),
    "person": (
        "pcawg_donor_clinical_August2016_v9_sp",
        "61d8b6df21f3caa33649eb513717d744777bad4ec3c551c705b9fe6b47b55594",
    ),
    "hist": (
        "pcawg_specimen_histology_August2016_v9",
        "9f836b68f209d6bf314e20cde05ba42565d35f48623cc28bad42bd6be431dd74",
    ),
    "spec": (
        "sp_specimen_type",
        "f0ff27c1fd847d9e967caee3d346652cce54852e0b5d594e3006165a83888c2a",
    ),
    "pur": (
        "consensus.20170217.purity.ploidy_sp",
        "96d002c8559c4c63e3e1f2d993330f4386f333020dd73171bf88b56c1fb52b5a",
    ),
    "proj": (
        "project_code_sp",
        "5488328e6b3a15bf3bf7acbc421898ad0b5bc228034313af174cdb051f96a798",
    ),
    "sig": (
        "PCAWG_sub_signatures_in_samples_beta2.20170320.txt",
        "26ec953145e76eb6469c030613c9472730b5e36f2bca4e8120330aeda1d1aa3d",
    ),
}


def fetch(folder, download=False):
    folder = Path(folder)
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    paths = {}
    for k, (name, digest) in FILES.items():
        f = folder / name
        if not f.exists() and download:
            for j in range(3):
                try:
                    with urlopen(
                        (
                            PMC
                            if k == "assay"
                            else ROOT + "PMC9649442.1/"
                            if k in ("uk", "clinical")
                            else XENA
                        )
                        + name,
                        timeout=60,
                    ) as stream:
                        b = stream.read(3000000)
                    break
                except OSError:
                    if j == 2:
                        raise
                    time.sleep(2)
            if sha256(b).hexdigest() != digest:
                raise ValueError("Downloaded file changed: " + name)
            with f.open("xb") as out:
                out.write(b)
        if sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed file: " + name)
        paths[k] = f
    return paths


def table(f, spec=False):
    out = {}
    with f.open() as data:
        rows = csv.reader(data, delimiter="\t")
        next(rows)
        for key, *values in rows:
            if key in out and (
                not spec
                or values[0].startswith("Primary")
                or out[key][0].startswith("Primary")
            ):
                raise ValueError("Ambiguous specimen")
            out[key] = values
    return out


HERE = Path(__file__).resolve().parent
LOCK = "b2fe93d2d15133686d0f444abde1ca4c20a8e01057b3dcfd4c338bdc58fa4f19"


def sheet(file, name, start=2, stop=None):
    wb = load_workbook(file, read_only=True, data_only=True)
    try:
        data = [
            r
            for r in wb[name].iter_rows(min_row=start, max_row=stop, values_only=True)
            if r[0]
        ]
        if len({r[0] for r in data}) != len(data):
            raise ValueError("Duplicate sample")
        return {r[0]: r for r in data}
    finally:
        wb.close()


def uk(paths):
    tel = sheet(paths["uk"], "EDfig8a")
    a, b, g = [
        sheet(paths["clinical"], "Table S" + i, 3, 487) for i in ("2", "3", "26")
    ]
    if len(tel) != 485 or not tel.keys() == a.keys() == b.keys() == g.keys():
        raise ValueError("UK joins")
    rows = []
    for i, t in sorted(tel.items()):
        if b[i][15] == "NA":
            continue
        if g[i][1] not in ("Mutated", "Unmutated"):
            raise ValueError("Unexpected IGHV")
        rows.append(
            [
                b[i][15],
                b[i][1],
                g[i][5],
                t[4],
                t[5],
                b[i][3],
                *[np.nan if x == "NA" else x for x in [t[1], t[3]]],
                g[i][1] == "Mutated",
                *[a[i][j] for j in (9, 6, 7, 22, 19, 20)],
            ]
        )
    v = np.array(rows, float)
    if len(v) != 460 or not np.isfinite(np.delete(v, [6, 7], axis=1)).all():
        raise ValueError("UK coverage")
    return v


def spain(paths):
    data = sheet(paths["assay"], "Supplementary_Table_1.txt")
    d = {
        k: table(p, k == "spec")
        for k, p in paths.items()
        if k not in ("assay", "uk", "clinical")
    }
    with paths["sig"].open() as fh:
        j = fh.readline().strip().split("\t").index("Signature_9") - 1
    people = set()
    rows = []
    for i, r in sorted(data.items()):
        if r[1] != "Lymph-CLL":
            continue
        patient = d["person"][i]
        status, death, follow, event, time = d["surv"][i]
        if (
            r[3] != "yes"
            or patient[0] in people
            or d["proj"][i][0] != "CLLE-ES"
            or not d["spec"][i][0].startswith("Primary")
            or not status == event == patient[2]
            or not death == follow == time
        ):
            raise ValueError("Spanish matching")
        people.add(patient[0])
        sig = np.array(d["sig"][i], float)
        if len(sig) != 48 or min(sig) < 0 or sig.sum() <= 0:
            raise ValueError("Signature exposure")
        stage = d["hist"][i][8]
        if stage not in ("A", "B", "C"):
            raise ValueError("Stage")
        rows.append(
            [
                r[13],
                sig.sum(),
                sig[j] / sig.sum(),
                r[9],
                r[10],
                time,
                {"": -1, "alive": 0, "deceased": 1}[event],
                patient[6],
                {"male": 1, "female": 0}[patient[1]],
                stage == "B",
                stage == "C",
                *d["pur"][i][:2],
            ]
        )
    v = np.asarray(rows, float)
    if (
        len(v) != 90
        or not np.isfinite(v).all()
        or np.sum(v[:, 6] == 1) != 29
        or (v[:, 5] <= 0).any()
    ):
        raise ValueError("Spanish coverage")
    return v


def load(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed plan")
    if Path(folder).resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use an external private cache")
    files = fetch(folder, download)
    return uk(files), spain(files)
