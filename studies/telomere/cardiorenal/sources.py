"""Digest-pinned public survey inputs. Link locally, return identifier-free arrays."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np

YEARS = (1999, 2001, 2003)
TABLES = (
    ("DEMO", "TELO_A", "SMQ", "BMX", "LAB25", "LAB18", "LAB11"),
    ("DEMO_B", "TELO_B", "SMQ_B", "BMX_B", "L25_B", "L40_B", "L11_B"),
    ("DEMO_C", "SMQ_C", "BMX_C", "L25_C", "L40_C", "L11_C"),
)
MARKERS = {
    "SSCARD_A": ["SSCYST"],
    "SSBNP_A": ["SSBNP"],
    "SSTROP_A": ["SSTNT", "SSTNIA"],
}


def mortality(y):
    return f"NHANES_{y}_{y + 1}_MORT_2019_PUBLIC.dat"


FILES = {
    "DEMO.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/DEMO.xpt",
        "a17bd1ebfd6007b8dc93f16259cb090678eb6c467a39363b7e932bba15febf89",
    ),
    "TELO_A.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/TELO_A.xpt",
        "bec51976c0a481f5f7bb1a27a16a08a8e89233bde4bd7d86c3d049b20ce51590",
    ),
    "SMQ.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SMQ.xpt",
        "fb1505ea08e310a5cb703ccae0e220aede3da812674e9e53f832fe76e31c2ce3",
    ),
    "BMX.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/BMX.xpt",
        "6b9bc4d998c0004fc42b213cc7f5bf347df937707f46d6d25fab926723a60500",
    ),
    "LAB25.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB25.xpt",
        "f69ef53e50fb3eea6a9e03b0e1167f201ecdb6ad485793002f4f7bee100fbd45",
    ),
    "LAB18.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB18.xpt",
        "36dc6f02045ceb61e146885bb04400fd580c9c35cc3bfc4269e314f0e06fe9c0",
    ),
    "LAB11.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB11.xpt",
        "9ed9904dfc804b50c2c08b763b43d7df702913fc010c0f877e10f9f195ee183a",
    ),
    "NHANES_1999_2000_MORT_2019_PUBLIC.dat": (
        "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_1999_2000_MORT_2019_PUBLIC.dat",
        "562bd367107add0b2b40fed36a062d8b194fca31e11aab897a0efad4bebc8b26",
    ),
    "DEMO_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/DEMO_B.xpt",
        "6458dc2307cee244ab6ba26f70ec78c7b842ffc68e668bc43f0ab6b9737937d9",
    ),
    "TELO_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/TELO_B.xpt",
        "7ba268a802a923df845c0c2947b3acedac9dc23f793ad6196c3c92f02ae2484e",
    ),
    "SMQ_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/SMQ_B.xpt",
        "179d7ad46de9478824d475de0e6425f474b34dd4798066a552acd31b89f07fde",
    ),
    "BMX_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/BMX_B.xpt",
        "55715d4387960f88e48a2adf44da0b270a83290b1edf7c8e4ecc0eb2c29c59cf",
    ),
    "L25_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L25_B.xpt",
        "4bce7e5622c4b79b9965d7869875e05dae547c4b222fd89db47b8efb430b85f3",
    ),
    "L40_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L40_B.xpt",
        "16f907f3a945cc24d053a9492a3f90edd3e0335f70ba047bbd9952ba6a00e182",
    ),
    "L11_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L11_B.xpt",
        "1a78e83a59aaa4a04aeb8ed7abeaeb4b87e9950601ac428c52fae9ce53e9bbbc",
    ),
    "NHANES_2001_2002_MORT_2019_PUBLIC.dat": (
        "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2001_2002_MORT_2019_PUBLIC.dat",
        "2788c8c8a02995ea5686882b5fe65b4b9cd415016031525f8a3c1a3646c47f1b",
    ),
    "DEMO_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/DEMO_C.xpt",
        "2a2fdb88263337bfa06f0516bfb419631595f0a0ee88fb96069bed13d1857c6f",
    ),
    "SMQ_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/SMQ_C.xpt",
        "fbfe1e4b286ab43fdc3fd84c3830bb241b8b5ca84b3ab5902b8808e4136efc2c",
    ),
    "BMX_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/BMX_C.xpt",
        "b3d3e431b5964ea8b5807035044322fcf32f3878d814d4a844204e51c793f090",
    ),
    "L25_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/L25_C.xpt",
        "3231a8c24179b37014ddb7b6ec1afaa30295dcb14a917af30666be1e8ad9fb6e",
    ),
    "L40_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/L40_C.xpt",
        "a5642b8aa6e90ee0961562572f7152d47df67a318dd41cb164e3a2fe4aaaae4d",
    ),
    "L11_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/L11_C.xpt",
        "f8941c4561d166fe68c16194108269ba00b4bfbe2aa10b20d5bfbc0c7e521760",
    ),
    "NHANES_2003_2004_MORT_2019_PUBLIC.dat": (
        "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2003_2004_MORT_2019_PUBLIC.dat",
        "639f6b3292a55b112fbfc842954af3d8d32bcce287cd8ae49319e5aca1c033c0",
    ),
    "SSBNP_A.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SSBNP_A.xpt",
        "2d3a4ff657d70ecd3b55c626f02a0fab28da400efbc9cec8210247e601e79897",
    ),
    "SSCARD_A.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SSCARD_A.xpt",
        "63c8342280dee3bd67c1322141ef42bc6a350e479cbaeb69fc4474a67b14796d",
    ),
    "SSTROP_A.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/SSTROP_A.xpt",
        "ced6b9101648d07bf7314d9393284d812f0d0b2c8226a0eca1a113cabd2c7a5b",
    ),
}


EXTRA = [
    ["BPX", "MCQ", "BPQ", "DIQ", "LAB10", "LAB13", "LAB16"],
    ["BPX_B", "MCQ_B", "BPQ_B", "DIQ_B", "L10_B", "L13_B", "L16_B"],
    ["BPX_C", "MCQ_C", "BPQ_C", "DIQ_C", "L10_C", "L13_C", "L16_C"],
]
CHALLENGE = {
    "BPX.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/BPX.xpt",
        "ab99dc870f4d5fbec80642ad4b72bde73cb50d0ae630f01c9e74de5a309759f4",
    ),
    "MCQ.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/MCQ.xpt",
        "3bf45a296282a80baa23b4651c655cf422a235a08a142aa2ab5dd7ca963a2e5a",
    ),
    "BPQ.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/BPQ.xpt",
        "38d0e06bfbe8d01b2fe7af8d18622960fe7a21dd78312bbee7123df21af8c574",
    ),
    "DIQ.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/DIQ.xpt",
        "85f1816a9d1809290012c2e58741f266ef811a63e51f75f7856538593c89cf7d",
    ),
    "LAB10.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB10.xpt",
        "af0f1ef9c342f085e9b699115f92745f70e9cee1a0142fbc968d806d7656a553",
    ),
    "LAB13.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB13.xpt",
        "45fb87d575f6a16d52dbfc59d70fe7ad95bded2e96262b4c768a7ccdf736b096",
    ),
    "LAB16.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/LAB16.xpt",
        "93e47660c2c647d368549b1ff940eee4aa12015906395cfa432721fc4c00feea",
    ),
    "BPX_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/BPX_B.xpt",
        "d4214e708ccd12816a00e681f310e1e0eca14ac933c3b1cab21b1e000b871ad8",
    ),
    "MCQ_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/MCQ_B.xpt",
        "6e31c8d78e1ab0d1aaa8f012411641d6b51bc9601c2237d999d0acdddd04de01",
    ),
    "BPQ_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/BPQ_B.xpt",
        "c11d1a051c6a9da5f57ed946ea1a3636640eddf7efcbcf73283081f76e3fea63",
    ),
    "DIQ_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/DIQ_B.xpt",
        "795aece6fa9a755744a4c1171cfce827fc3798ac4a4a04c894facac8176efb61",
    ),
    "L10_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L10_B.xpt",
        "39ce5bbda8caed4246c89687b7e0f2853c8311274e301821593d631308108fd3",
    ),
    "L13_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L13_B.xpt",
        "28b32f39fdfc2a2b6d48fbaf62415ff70ef55ee3c28ec930679b0040e2f6481b",
    ),
    "L16_B.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/L16_B.xpt",
        "730e2cf809f940ef7240187006bc11542996692305ce1ae27cc6471f1369167e",
    ),
    "BPX_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/BPX_C.xpt",
        "4df5a7dbd9e3b882b34ad516e80d09abbd0688a46d011711e7f9cdecf53ece36",
    ),
    "MCQ_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/MCQ_C.xpt",
        "42487737067c5dbdf533bb91b5f752d1fff1dfa9eed91c7ae54ab5e49b65b019",
    ),
    "BPQ_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/BPQ_C.xpt",
        "b31db89674d59073106581ed41c265c387a70000dce0cb984a865e82cd9b63a0",
    ),
    "DIQ_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/DIQ_C.xpt",
        "e64a1db590d733c812359abb0da6fdc3f20860ec3f89aec24442df994e90befe",
    ),
    "L10_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/L10_C.xpt",
        "423d73cdd3d37e07b6bbd506bd3d2f39ce5700eebd495fc59e57337a07e122b3",
    ),
    "L13_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/L13_C.xpt",
        "d62321a2f8b5b949a4898e89d4010c67c0425ecd5fb2632c0d56999ae8bbdb69",
    ),
    "L16_C.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/L16_C.xpt",
        "577f7ca1af1b146c9eba640b8a5a2b33de731d97cb40de91d07b49df9b1545b4",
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


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    unit: np.ndarray
    weight: np.ndarray
    eligible: int
    cause: np.ndarray | None = None


def added(read, names):
    import pandas as pd

    bp, mcq, bpq, diq, gh, lipids, urine = map(read, names)
    bp_average = bp[[f"BPXSY{i}" for i in range(1, 5)]].mean(axis=1)
    hdl = lipids["LBDHDL"] if "LBDHDL" in lipids else lipids["LBXHDD"]
    acr = 100 * urine.URXUMA / urine.URXUCR
    dx = mcq[[f"MCQ160{k}" for k in "BCDEF"]]
    known = dx.isin([1, 2]).all(axis=1)
    treated = (
        bpq.BPQ050A.eq(1)
        .astype(float)
        .where(bpq.BPQ050A.isin([1, 2]) | bpq.BPQ020.eq(2) | bpq.BPQ040A.eq(2))
    )
    diabetes = diq.DIQ010.eq(1).astype(float).where(diq.DIQ010.isin([1, 2, 3]))
    return pd.DataFrame(
        {
            "sbp": bp_average,
            "total": lipids.LBXTC,
            "hdl": hdl,
            "hba1c": gh.LBXGH,
            "acr": acr,
            "medication": treated,
            "diabetes": diabetes,
            "history": dx.eq(1).any(axis=1).astype(float).where(known),
        }
    )


def load(folder, download=False, *, extended=False, older=False, screening=False):
    import pandas as pd

    root = verify(folder, download)
    if extended:
        verify(root, download, CHALLENGE)

    def read(name):
        table = pd.read_sas(root / (name + ".xpt"), format="xport")
        table.columns = table.columns.str.upper()
        return table.set_index("SEQN", verify_integrity=True)

    markers = pd.concat(
        [
            read(name)[cols + ["WTSSCB2Y"]].rename(columns={"WTSSCB2Y": name})
            for name, cols in MARKERS.items()
        ],
        axis=1,
        verify_integrity=True,
    )
    panels = []
    seen = set()
    for y, files in zip(YEARS, TABLES, strict=True):
        tables = [read(name) for name in files]
        ids = tables[0].index
        if seen.intersection(ids):
            raise ValueError("Cycle overlap")
        seen.update(ids)
        rows = []
        for line in (root / mortality(y)).read_text().splitlines():
            if line[14] == "1":
                rows.append(
                    (
                        int(line[:6]),
                        int(line[15]),
                        line[16:19],
                        int(line[45:48]) if line[45:48].strip().isdigit() else np.nan,
                    )
                )
        link = pd.DataFrame(
            rows, columns=["SEQN", "status", "cause", "months"]
        ).set_index("SEQN", verify_integrity=True)
        if not link.index.isin(ids).all():
            raise ValueError("Unmatched mortality linkage")
        d = pd.concat(
            [*tables, link, markers.reindex(ids)], axis=1, verify_integrity=True
        )
        d = d.copy()
        # Exam age in completed years. NCHS suppresses months at 85+.
        d["age"] = (
            d.RIDAGEYR
            if screening
            else (d.RIDAGEEX // 12).clip(upper=85).mask(d.RIDAGEYR.ge(85), 85)
        )
        d = d[
            (d.age.ge(80) if older else d.age.between(40, 79))
            & (d.WTMEC2YR > 0)
            & d.status.notna()
        ].copy()
        eligible = len(d)
        d = d[
            (d.SMQ020.eq(2) | (d.SMQ020.eq(1) & d.SMQ040.isin([1, 2, 3])))
            & ((d.months >= 180) | (d.status.eq(1) & d.months.notna()))
            & (d[list(MARKERS)] > 0).all(axis=1)
        ].copy()
        d["former"] = d.SMQ020.eq(1) & d.SMQ040.eq(3)
        d["current"] = d.SMQ020.eq(1) & d.SMQ040.isin([1, 2])
        d["creatinine"] = (
            1.013 * d.LBXSCR + 0.147
            if y == 1999
            else d.LBDSCR
            if y == 2001
            else d.LBXSCR
        )
        if y == 2003:
            d["TELOMEAN"] = np.nan
        columns = [
            "age",
            "RIAGENDR",
            "BMXBMI",
            "former",
            "current",
            "LBXHGB",
            "LBXRDW",
            "LBXPLTSI",
            "LBXWBCSI",
            "LBXLYPCT",
            "LBXMOPCT",
            "LBXSAL",
            "LBXSGL",
            "LBXCRP",
            "creatinine",
            "LBXSBU",
            "LBXSGTSI",
            "SSCYST",
            "SSBNP",
            "SSTNT",
            "TELOMEAN",
            "SSTNIA",
        ]
        x = d[columns].to_numpy(float, copy=True)
        x[:, 1] -= 1
        stop = 20 if y == 2003 else 21
        ok = np.isfinite(x[:, :stop]).all(1) & (x[:, 5:stop] > 0).all(1) & (x[:, 2] > 0)
        if extended:
            other = added(read, EXTRA[YEARS.index(y)]).reindex(d.index).to_numpy(float)
            ok &= np.isfinite(other).all(1) & (other[:, :5] > 0).all(1)
            x = np.column_stack([x, other])
        dead = d.status.to_numpy()[:, None]
        unit = d[["SDMVSTRA", "SDMVPSU"]].to_numpy()
        if (
            not np.isin(dead, [0, 1]).all()
            or not np.isfinite(unit).all()
            or not np.isin(x[:, 1], [0, 1]).all()
        ):
            raise ValueError("Unexpected coding")
        event = (d.months.to_numpy()[:, None] <= [60, 120, 180]) * dead
        cause = d.cause.to_numpy()
        if not np.isin(cause[dead[:, 0] == 1], [f"{i:03}" for i in range(1, 11)]).all():
            raise ValueError("Unknown cause coding")
        panels.append(
            Panel(
                x[ok],
                event[ok],
                unit[ok].astype(int),
                d.SSBNP_A.to_numpy()[ok],
                eligible,
                cause[ok],
            )
        )
    if not markers.index.isin(list(seen)).all():
        raise ValueError("Unmatched assays")
    return panels
