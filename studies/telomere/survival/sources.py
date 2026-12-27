"""Local reader for two NHANES cycles. Return only modeling arrays, without identifiers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from studies.telomere.tissues.sources import verify

CYCLES = (1999, 2001)
TABLES = (
    ("DEMO", "TELO_A", "SMQ", "BMX", "LAB25", "LAB18", "LAB11"),
    ("DEMO_B", "TELO_B", "SMQ_B", "BMX_B", "L25_B", "L40_B", "L11_B"),
)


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
}


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    unit: np.ndarray
    weight: np.ndarray
    eligible: int

    def subset(self, i):
        return Panel(self.x[i], self.y[i], self.unit[i], self.weight[i], len(i))


LATER = (2003, 2005, 2007)
LATER_TABLES = tuple(
    tuple(
        x + "_" + suffix
        for x in [
            "DEMO",
            "SMQ",
            "BMX",
            *(["L25", "L40", "L11"] if year == 2003 else ["CBC", "BIOPRO", "CRP"]),
        ]
    )
    for year, suffix in zip(LATER, "CDE")
)
LATER_FILES = {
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
    "DEMO_D.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/DEMO_D.xpt",
        "bf9cc79cce501b2fbe5aa8d5b403b618548d02d4aefeb528335cdd9f4c40a3af",
    ),
    "SMQ_D.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/SMQ_D.xpt",
        "ef82433aca1a36ba2310a624ccdbaf195e2a258a88af0f284ef2a58d36be3011",
    ),
    "BMX_D.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/BMX_D.xpt",
        "a52909be94cf825ba8a65477a9528603576fd5fbf3abadd72549a3f15c88566e",
    ),
    "CBC_D.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/CBC_D.xpt",
        "06c68d5d40146dd606ffeb038dee1295f9a9f63009033bd78a14e0636717aad7",
    ),
    "BIOPRO_D.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/BIOPRO_D.xpt",
        "6de916025812b78db1b81e62f77d94d83ed8b046d9d5c8a9d584f7caec120310",
    ),
    "CRP_D.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/CRP_D.xpt",
        "4afe7cc036d3268601dc77ba1d3d9b85bbec80c2bc0670ec554550001aa0498b",
    ),
    "NHANES_2005_2006_MORT_2019_PUBLIC.dat": (
        "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2005_2006_MORT_2019_PUBLIC.dat",
        "69388ea13a4f395f29d9d21bc51941b9759003490d4b00f6ff12a1bc5f8dba5c",
    ),
    "DEMO_E.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/DEMO_E.xpt",
        "02b8e97703d04bc99769c751881bece51ac9ba68cf18a2992a45d3bdfb856147",
    ),
    "SMQ_E.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SMQ_E.xpt",
        "881865ee05f4b2be0c03c761f00ad8e355f2cc5e7d3be41666edef6f3dca5862",
    ),
    "BMX_E.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/BMX_E.xpt",
        "b67b50dbd12c9510b49b6348b595b9fd073c422c0c6eac182f90ac57b491a97d",
    ),
    "CBC_E.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/CBC_E.xpt",
        "e83558b948eaf1b002e029d69731c01c81935ebf85013358d59d2aa95ad38a26",
    ),
    "BIOPRO_E.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/BIOPRO_E.xpt",
        "6c2cec1e790c09e0319bf5a576a2ab64861d4270679c8113663f83a6b7087ced",
    ),
    "CRP_E.xpt": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/CRP_E.xpt",
        "5cf3fc87d8c5eb8b8c053e5a8ea183b62dd29b417c4aeaaa53dc4b354ef611ab",
    ),
    "NHANES_2007_2008_MORT_2019_PUBLIC.dat": (
        "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_2007_2008_MORT_2019_PUBLIC.dat",
        "75f89bd545a13ba726a7eb56de4d62f6dfc8f0f76d505dc18ced9752d5e2c77d",
    ),
}


def load(folder, download=False, *, later=False):
    import pandas as pd

    folder = verify(Path(folder), download, LATER_FILES if later else FILES)

    def cycle(y, files):
        tables = []
        for f in files:
            d = pd.read_sas(folder / (f + ".xpt"), format="xport", encoding=None)
            d.columns = d.columns.str.upper()
            tables.append(d.set_index("SEQN", verify_integrity=True))
        rows = []
        for line in (folder / mortality(y)).read_text().splitlines():
            if line[14] == "1":
                rows.append(
                    (
                        int(line[:6]),
                        int(line[15]),
                        int(line[45:48]) if line[45:48].strip().isdigit() else np.nan,
                    )
                )
        link = pd.DataFrame(rows, columns=["SEQN", "status", "months"]).set_index(
            "SEQN", verify_integrity=True
        )
        if not link.index.isin(tables[0].index).all():
            raise ValueError("Unmatched linkage")
        d = pd.concat([*tables, link], axis=1, verify_integrity=True)
        d = d[
            d.RIDAGEYR.between(40, 79)
            & (d.WTMEC2YR > 0)
            & ((d.TELOMEAN > 0) if not later else True)
            & d.status.notna()
        ].copy()
        eligible = len(d)
        d = d[
            (d.SMQ020.eq(2) | (d.SMQ020.eq(1) & d.SMQ040.isin([1, 2, 3])))
            & (
                (d.months >= (120 if later else 180))
                | (d.status.eq(1) & d.months.notna())
            )
        ].copy()
        d["former"] = d.SMQ020.eq(1) & d.SMQ040.eq(3)
        d["current"] = d.SMQ020.eq(1) & d.SMQ040.isin([1, 2])
        d["creatinine"] = (
            1.013 * d.LBXSCR + 0.147
            if y == 1999
            else d.LBDSCR
            if y == 2001
            else 0.978 * d.LBXSCR - 0.016
            if y == 2005
            else d.LBXSCR
        )
        columns = [
            "RIDAGEYR",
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
        ]
        x = d[columns if later else columns + ["TELOMEAN"]].to_numpy(float, copy=True)
        x[:, 1] -= 1
        ok = np.isfinite(x).all(1) & (x[:, 5:] > 0).all(1) & (x[:, 2] > 0)
        times = d.months.to_numpy()[:, None]
        dead = d.status.to_numpy()[:, None]
        events = np.column_stack(
            [(times <= np.array([60, 120] if later else [60, 120, 180])) * dead, dead]
        )
        unit = d[["SDMVSTRA", "SDMVPSU"]].to_numpy()
        if (
            not np.isin(dead, [0, 1]).all()
            or not np.isfinite(unit).all()
            or not np.isin(x[:, 1], [0, 1]).all()
        ):
            raise ValueError("Unexpected coding")
        return Panel(
            x[ok], events[ok], unit[ok].astype(int), d.WTMEC2YR.to_numpy()[ok], eligible
        )

    return [
        cycle(y, f)
        for y, f in (zip(LATER, LATER_TABLES) if later else zip(CYCLES, TABLES))
    ]
