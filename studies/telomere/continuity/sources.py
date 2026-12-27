"""Build baseline-only predictors from two public supplements. No row output."""

import warnings
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from pypdf import PdfReader

FILES = {
    "nypum.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC4264694.1/pone.0113387.s001.pdf",
        "41807bc2a0434a08c9b32dafcd7d50db937b21e0ecbabd70f192c1a4c2badd95",
    ),
    "panelli.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9063069.1/12884_2022_4693_MOESM1_ESM.xlsx",
        "98d08583debb98c38eb165859a8a430fd6c439afb189a498838a0213a1fc3dc3",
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
            with urlopen(url, timeout=90) as response:
                content = response.read(4000000)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Download changed for {name}")
            with NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cache checksum mismatch for {name}")
    return root


def extract(doc):
    for page, p in enumerate(doc.pages):
        fonts = p["/Resources"]["/Font"]

        rec = []

        def before(op, args, cm, tm, fonts=fonts, page=page, rec=rec):
            nonlocal f
            if op == b"Tf":
                f = args[0]
            if op not in (b"TJ", b"Tj") or f != "/TT5" and page == 0 and tm[4] > 98:
                return
            if op == b"Tj":
                arr = args
            else:
                arr = args[0]
            font = fonts[f]
            pos = tm[5]
            if "/Widths" not in font:
                return
            for elem in arr:
                if isinstance(elem, (str, bytes)):
                    word = elem.decode() if isinstance(elem, bytes) else elem
                    end = (
                        pos
                        + sum(
                            font["/Widths"][ord(c) - font["/FirstChar"]] for c in word
                        )
                        * tm[1]
                        / 1000
                    )
                    rec.append((round(tm[4], 1), pos, end, word))
                    pos = end
                else:
                    pos -= float(elem) * tm[1] / 1000

        f = None
        p.extract_text(visitor_operand_before=before)
        yield rec


def rows(doc):
    # S1 is rotated. Each TJ can contain a whole row with variable blank cells.
    centers = np.array(
        [
            63,
            87,
            114,
            139,
            163,
            187,
            211,
            235,
            259,
            288,
            319,
            350,
            380,
            413,
            450,
            482,
            511,
            542,
            571,
            600,
            635,
        ]
    )
    for idx, records in enumerate(extract(doc)):
        lines = defaultdict(lambda: [""] * 21)
        last = {}
        for y, a, b, w in records:
            if idx == 0 and y < 99:
                continue
            col = bisect_left(
                [
                    73,
                    103,
                    126,
                    150,
                    174,
                    198,
                    222,
                    246,
                    270,
                    302,
                    332,
                    363,
                    394,
                    432,
                    467,
                    497,
                    527,
                    557,
                    587,
                    617,
                ],
                (a + b) / 2,
            )
            if abs(centers[col] - (a + b) / 2) > 4 or (
                (y, col) in last and abs(last[y, col] - a) > 0.25
            ):
                raise ValueError("S1 layout changed")
            last[y, col] = b
            lines[y][col] += w
        if len(lines) != (63, 69, 66)[idx]:
            raise ValueError("S1 page changed")
        yield from lines.values()


@dataclass(frozen=True, repr=False)
class Panel:
    diagnosis: np.ndarray
    age: np.ndarray
    length: np.ndarray
    stage: np.ndarray
    cognition: np.ndarray
    event: np.ndarray


def sweden(root):
    data = list(rows(PdfReader(root / "nypum.pdf")))
    if len({x[0] for x in data}) != 198 or Counter(x[1] for x in data) != {
        "PD": 136,
        "control": 30,
        "PSP": 17,
        "MSA": 15,
    }:
        raise ValueError("Unexpected population")

    def block(i, j):
        return np.array([[float(x or "nan") for x in r[i:j]] for r in data])

    dx = np.array([r[1] for r in data])
    t = block(3, 9)
    pd = t[dx == "PD"]
    if (
        np.isfinite(t).sum() != 740
        or list(np.isfinite(pd).sum(0)) != [124, 124, 114, 88, 62, 47]
        or not np.allclose(
            np.nanmean(pd, 0), [0.77, 0.74, 0.72, 0.71, 0.70, 0.71], atol=0.00501
        )
    ):
        raise ValueError("Table 2 mismatch")
    categories = {"Normal": 0, "MCI": 1, "Dementia": 2, "": np.nan}
    cog = np.array([[categories[v] for v in r[14:20]] for r in data], float)
    endpoint = np.array([{"Yes": 1, "No": 0}[r[20]] for r in data])
    if not np.array_equal(cog[:, 3] == 2, endpoint):
        raise ValueError("Cognitive status coding changed")
    return Panel(dx, block(2, 3)[:, 0], t, block(9, 13), cog, endpoint)


def maternal(root):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        book = load_workbook(root / "panelli.xlsx", read_only=True, data_only=True)
    try:
        sheet = book.worksheets[0]
        sheet.reset_dimensions()
        header, *data = sheet.iter_rows(min_row=2, max_col=10, values_only=True)
    finally:
        book.close()
    if header[3::2] != ("gdm", "ts_sample1", "ts_sample2", "ts_sample3"):
        raise ValueError("Unexpected maternal layout")
    data = [r for r in data if r[0] is not None]
    t = np.array(
        [
            [float(x) if x not in (None, ".", "") else np.nan for x in r[5::2]]
            for r in data
        ]
    )
    if (
        len(data) != 60
        or len({r[0] for r in data}) != 60
        or list(np.isfinite(t).sum(0)) != [54, 51, 44]
        or np.nanmin(t) <= 0
    ):
        raise ValueError("Unexpected maternal cohort")
    return t, np.array([str(r[3]).strip().lower() == "no" for r in data])


EXTRA = {
    "bee.xlsx": (
        "https://ndownloader.figshare.com/files/57487375",
        "be0be89c89dba7f8f98354131558cbce449f1fc2a44e155b0ca4694a755c4100",
    ),
    "satsa.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC7012595.1/elife-51507-supp2.xlsx",
        "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269",
    ),
}


def excel(path, cols):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.active
        sheet.reset_dimensions()
        return list(sheet.iter_rows(max_col=cols, values_only=True))
    finally:
        book.close()


def bee(root, pairs=False):
    header, *data = excel(root / "bee.xlsx", 44)
    indices = [header.index(f"aTL_T{k}") for k in (0, 6, 36)]
    triples = np.array(
        [
            [
                r[i] if isinstance(r[i], int | float) and r[i] > 0 else np.nan
                for i in indices
            ]
            for r in data
            if all(
                isinstance(r[i], int | float) and r[i] > 0
                for i in indices[: 2 if pairs else 3]
            )
        ]
    )
    if np.isfinite(triples).all(1).sum() != 45:
        raise ValueError("BEE rows changed")
    return triples


def twins(root, pairs=False):
    header, *data = excel(root / "satsa.xlsx", 7)
    if header[1:3] != ("id", "twin_pair_id") or header[5:7] != ("age", "telomere"):
        raise ValueError("SATSA columns changed")
    by_person = defaultdict(list)
    for r in data:
        if isinstance(r[6], int | float) and r[6] > 0:
            by_person[r[1]].append((r[5], r[6], r[2]))
    sets = []
    for visits in by_person.values():
        if len(visits) < (2 if pairs else 3):
            continue
        times, t, f = zip(*sorted(visits)[:3], strict=True)
        if len(set(f)) != 1 or f[0] is None or min(np.diff(times)) <= 0:
            raise ValueError("Family or time mismatch")
        sets.append(((*t, np.nan) if len(t) == 2 else t, f[0]))
    t, groups = zip(*sets, strict=True)
    if np.isfinite(t).all(1).sum() != 303 or (not pairs and len(set(groups)) != 216):
        raise ValueError("Unexpected twin totals")
    return np.array(t), np.unique(groups, return_inverse=True)[1]


PRAGUE = {
    "prague.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9530927.1/Table_1.pdf",
        "aec137298d6b1e2f2fb17a66d631b9c28d9c6317162c69be7ff11770ca23f769",
    )
}


def prague(root):
    # The source joins multiple columns into single TJ commands. Track advances
    # in PDF text units before decoding characters in the assay region only.
    data = []
    for page, p in enumerate(PdfReader(root / "prague.pdf").pages):
        widths = {}
        for key, v in p["/Resources"]["/Font"].items():
            w = v.get_object()["/DescendantFonts"][0].get_object()["/W"]
            widths[key] = {
                i: z
                for a, b, z in zip(w[0::3], w[1::3], w[2::3], strict=True)
                for i in range(a, b + 1)
            }
        values = defaultdict(lambda: [""] * 7)
        for args, op in p.get_contents().operations:
            if op == b"Tf":
                font, size = args
            if op == b"Tm":
                x, y = args[-2:]
            if op != b"TJ" or (page == 0 and y < 140):
                continue
            for token in args[0]:
                if isinstance(token, int | float):
                    x -= token * size / 1000
                    continue
                raw = token.original_bytes
                for k in range(0, len(raw), 2):
                    glyph = int.from_bytes(raw[k : k + 2], "big")
                    if x >= 796 and glyph != 3:
                        j = round((x - 814) / 40.8)
                        if not 0 <= j < 7 or glyph not in (15, *range(19, 29)):
                            raise ValueError("Unexpected Prague glyph")
                        values[round(y, 1)][j] += (
                            "." if glyph == 15 else str(glyph - 19)
                        )
                    x += widths[font][glyph] * size / 1000
        data.extend(values.values())
    a = np.array([[float(v) if v else np.nan for v in row] for row in data])
    if (
        a.shape != (198, 7)
        or list(np.isfinite(a).sum(0)) != [137, 156, 135, 50, 9, 2, 2]
        or np.sum(np.isfinite(a[:, :3]).all(1)) != 49
        or np.nanmin(a) <= 0
    ):
        raise ValueError("Prague coverage mismatch")
    return a
