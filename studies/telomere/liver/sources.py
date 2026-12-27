"""Load only public measurements and covariates used for aggregate evaluation."""

from hashlib import sha256
from urllib.request import urlopen

import numpy as np
import pyreadstat

from biotwinbench.simulators.telomere_liver import Cohort

ROOT = "https://pmc-oa-opendata.s3.amazonaws.com/"
FILE = "pone.0166828.s001.sas7bdat"
FILES = {
    FILE: (
        "PMC5120796.1/" + FILE,
        "27d7a2b6b0799b0ff5ef811e8cb5470ff1cd5062da49a66cde7b2868d04ade99",
    ),
    "table.jpg": (
        "PMC5293416.1/medi-96-e5766-g005.jpg",
        "f89f28899c65e4f090c390e601a5ee894a7ac7ac4e82b8ad2fd84e00e6959958",
    ),
    "paper.xml": (
        "PMC5293416.1/PMC5293416.1.xml",
        "afe0e91cb8674d5148043796279fb1a7d426bdf20df754bd3ac230868522496b",
    ),
}


def load(folder, download=False):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for k, (url, digest) in FILES.items():
        p = folder / k
        if download and not p.exists():
            with urlopen(ROOT + url, timeout=75) as f:
                buf = f.read()
            if sha256(buf).hexdigest() != digest:
                raise ValueError("Download mismatch")
            with p.open("xb") as f:
                f.write(buf)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed source " + k)
    d, _ = pyreadstat.read_sas7bdat(
        folder / FILE,
        output_format="dict",
        usecols=[
            "ID",
            "Plate",
            "Age",
            "sex",
            "Size",
            "study",
            "grade2",
            "stagecat",
            "comparison",
            "dead",
            "Survtime",
            "D_Ct_Tumorx",
            "D_Ct_Normalx",
        ],
    )
    if len(set(d["ID"])) != 126 or len(d.pop("ID")) != 126:
        raise ValueError("Unexpected records")
    use = np.isfinite(np.asarray(d["Survtime"], float))

    def col(k):
        return np.asarray(d[k], float)[use]

    size = col("Size")
    grade = col("grade2")
    stage = col("stagecat")
    study = col("study")
    clinical = np.c_[
        (col("Age") - 60) / 10,
        col("sex") == 2,
        stage == 2,
        stage == 3,
        np.log(np.nan_to_num(size, nan=50) / 50),
        np.isnan(size),
        grade == 2,
        grade == 3,
        grade == 9,
        study == 2,
        study == 3,
    ]
    a = Cohort(
        col("Survtime"),
        col("dead"),
        col("Plate"),
        clinical,
        np.log(col("D_Ct_Tumorx")),
        np.log(col("D_Ct_Normalx")),
        col("comparison"),
    )
    if (
        len(a.time) != 114
        or a.status.sum() != 79
        or round(a.time.mean() / 12, 1) != 6
        or np.sum(np.abs(np.log(a.ratio) - a.tumor + a.nearby) > 1e-4) != 1
    ):
        raise ValueError("Cannot reconcile the analysis set")
    return a
