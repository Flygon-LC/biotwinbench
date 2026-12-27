"""Pin public study materials. Only aggregates leave the local replay."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
import openpyxl
import xlrd

from .lawal import LAWAL_HASH, LAWAL_URL

ORIGIN = "https://pmc-oa-opendata.s3.amazonaws.com/PMC"
FILES = {
    "jci-135-181659-s298.xlsx": (
        ORIGIN + "11996883.1/jci-135-181659-s298.xlsx",
        "21de6bdbff04683d21e531b52d23b58ccfe1cd6f893bdfa706a8a8cf63a47a95",
    ),
    "lawal.pdf": (LAWAL_URL, LAWAL_HASH),
    "13639019.xml": (
        ORIGIN + "13639019.1/PMC13639019.1.xml",
        "a7d377aafaa08edf16c96ac7ca8e4d2f982c7f407b1a343d48c27fcd27739ed7",
    ),
    "plasma.zip": (
        ORIGIN + "13639019.1/41467_2026_77352_MOESM4_ESM.zip",
        "6a370a5d23e29b284f6eb7fb22dc48298b5bf97a27722559c2f74db44ddebd5f",
    ),
    "5790533.xml": (
        ORIGIN + "5790533.1/PMC5790533.1.xml",
        "db15582a201b0cb3e02e9dcd591ed435e17a8af374167346266e844a70309e18",
    ),
    "5790533.pdf": (
        ORIGIN + "5790533.1/oncotarget-09-4214-s001.pdf",
        "11e32de2cd33926e807abdef00d79bbe9bbb1d44725117bd979a44f343b61bbd",
    ),
    "mmc2.xlsx": (
        ORIGIN + "12341624.1/mmc2.xlsx",
        "c31ee2b2a9ba40b2584ceaf90ce44babaed59bd562afca2f4f6b7b97dbf21ae0",
    ),
    "mmc3.xlsx": (
        ORIGIN + "12341624.1/mmc3.xlsx",
        "519ae0113d48f1e72eb083b1e2c126b0e2c27b17ac4ba5ffbdaf1b530aa1e907",
    ),
    "elife-111391-supp1.xlsx": (
        ORIGIN + "13781446.1/elife-111391-supp1.xlsx",
        "c1c55b6d4b121d5ae79e574b8e03d89dfacc3d94cb8a726b229a7df978b8c299",
    ),
    "aub.xls": (
        ORIGIN + "3355073.1/pgen.1002696.s005.xls",
        "271fa74a4b4e17ce9f97ed7c028544e5505bd47102980891e5392555de2128fc",
    ),
}


def verify(folder, download=False, files=FILES):
    root = Path(folder).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Cache must be outside the checkout")
    if download:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("Use a private, mode 0700 cache directory")
    for name, (url, expected) in files.items():
        path = root / name
        if path.is_symlink():
            raise ValueError("Cache entry is a symlink")
        if not path.exists() and download:
            with urlopen(
                Request(
                    url,
                    headers={
                        "User-Agent": "BioTwinBench public research replay (+https://github.com/Flygon-LC/biotwinbench)"
                    },
                ),
                timeout=150,
            ) as response:
                content = response.read(24000000)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Download changed for {name}")
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cache checksum mismatch for {name}")
    return root


def reference(root):
    # Aubert Table S1. Same preparation names as the hematology study.
    b = xlrd.open_workbook(file_contents=(root / "aub.xls").read_bytes())
    result = {}
    for j, (k, n, total) in enumerate([("fresh", 391, 391), ("frozen", 445, 418)], 1):
        sh = b.sheet_by_name(f"Data Set {j}")
        if sh.nrows != n + 1 or sh.row_values(0)[:4] != [
            "age",
            "gender",
            "Lympho",
            "Granulo",
        ]:
            raise ValueError("Reference structure")
        rows = []
        for i in range(1, n + 1):
            a, sex, lymph, gran = sh.row_values(i)[:4]
            if "" not in [a, sex, lymph, gran]:
                rows.append([a, {"M": 0, "F": 1}[sex.strip().upper()], gran, lymph])
        result[k] = validate(rows, total)
    return result


def validate(rows, n):
    a = np.asarray(rows, float)
    if (
        a.shape != (n, 4)
        or not np.isfinite(a).all()
        or np.any(a[:, 0] < 0)
        or (a[:, 2:] <= 0).any()
    ):
        raise ValueError("Invalid paired length measurements")
    return a


def belgium(root):
    b = openpyxl.load_workbook(
        root / "elife-111391-supp1.xlsx", read_only=True, data_only=True
    )
    try:
        data = list(b["Feuil1"].values)
        if data[2] != ("Age (Years)", "Lymphocytes (kb)", "Granulocytes (kb)"):
            raise ValueError("Reference headings")
        return validate([[age, 0, g, lymph] for age, lymph, g in data[3:]], 491)
    finally:
        b.close()


def sande(root, single=False):
    book = openpyxl.load_workbook(
        root / "jci-135-181659-s298.xlsx", read_only=True, data_only=True
    )
    try:
        rows = list(book["Figure 1"].values)
        if len(rows) != 71 or rows[0] != (
            "Patient Age",
            "Patient Lymphocyte TL",
            "Patient Granulocyte Telomere Length",
        ):
            raise ValueError("Unexpected JCI data")
        ages = [r[0] for r in rows[1:]]
        return validate(
            [
                [a, 0, g, y]
                for a, y, g in rows[1:]
                if g is not None and (not single or ages.count(a) == 1)
            ],
            29 if single else 66,
        )
    finally:
        book.close()
