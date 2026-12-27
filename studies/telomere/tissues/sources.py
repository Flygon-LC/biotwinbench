"""Load only the two pinned, open GTEx files. No individual rows are exported."""

import csv
import hashlib
import math
import urllib.request
from pathlib import Path

from biotwinbench.simulators.tissue_telomeres import Donor

FILES = {
    "tissues.csv": (
        "https://storage.googleapis.com/egtex/telomeres/telomere-length-data/GTEX_TL_visualization_data_10-15-2019.csv",
        "d5d041afaa54659833556c13881e395144da59e7fd537127dc17143acbcc85b0",
    ),
    "v8.txt": (
        "https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt",
        "821bdaff39e7a9a1d166919b3c786724c2b79c2861aeb936a2537a0f59b066f7",
    ),
}
LABELS = {
    "Whole Blood": "blood",
    "Skin - Sun Exposed (Lower leg)": "leg",
    "Skin - Not Sun Exposed (Suprapubic)": "suprapubic",
    "Pancreas": "pancreas",
    "Stomach": "stomach",
    "Lung": "lung",
    "Colon - Transverse": "colon",
    "Esophagus - Mucosa": "esophagus",
}


def verify(folder, download, files=FILES):
    folder = Path(folder).expanduser()
    for name, (url, digest) in files.items():
        path = folder / name
        if download and not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("download mismatch")
            with path.open("xb") as stream:
                stream.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source mismatch {name}")
    return folder


def load(folder, download=False, labels=LABELS, with_keys=False):
    folder = verify(folder, download)
    with (folder / "v8.txt").open() as stream:
        meta = {r["SUBJID"]: r for r in csv.DictReader(stream, delimiter="\t")}
    people = {}
    with (folder / "tissues.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["CollaboratorParticipantID"]
            info = meta[key]
            if (k := labels.get(row["TissueSiteDetail"])) is None:
                continue
            if key not in people:
                people[key] = Donor(
                    int(info["AGE"][0]), int(info["SEX"]), info["DTHHRDY"], {}
                )
            if k in people[key].readings:
                raise ValueError("duplicate tissue")
            people[key].readings[k] = (
                row["Container"],
                math.log(float(row["TQImean"])),
            )
    train, test, folds = [], [], []
    test_keys = []
    for key, d in sorted(people.items()):
        digest = hashlib.sha256(("telo-pair-1/" + key).encode()).digest()
        if digest[0] < 128:
            test.append(d)
            test_keys.append(key)
        else:
            train.append(d)
            folds.append(int.from_bytes(digest[1:5], "big") % 5)
    if with_keys:
        return train, folds, test, test_keys
    return train, folds, test
