"""Read printed public measurements only. No participant rows are exported."""

import re

import numpy as np

from studies.telomere.tissues.sources import verify

FILE = {
    "hct-pairs.pdf": (
        "https://haematologica.org/article/download/14602/81285",
        "fd0204535dd6b5b4ae2115d5b68e02e8ccc95b463109c4beb592e957abf63a21",
    )
}


def parse(meta, measurements):
    people = re.findall(
        r"(\d+) (\d+) (\d+) (\d+) ([MF]) [A-Z]+ (?:Yes|No) (?:BM|PB) (\d+) (\d+) ([MF])",
        meta,
    )
    table = {p[0]: p[1:] for p in people}
    pattern = r"(?<![\d.])(\d+)([DR]?) (D age|\d+) ((?:(?:[0-9]+(?:\.\d+)? ){2}(?:VL|N|H|L) ){5})"
    rows = re.findall(pattern, measurements.split("Supplemental Table 2.")[0] + " ")
    if (
        len(people) != 30
        or len(table) != 30
        or len(rows) != 90
        or {r[0] for r in rows[::3]} != set(table)
    ):
        raise ValueError("Missing or duplicate pair")
    history, donor, recipient, dnorm, rnorm, repeat = [], [], [], [], [], []
    flags = []
    for j in range(30):
        a, b, c = rows[3 * j : 3 * j + 3]
        if (
            not a[0] == b[0] == c[0]
            or a[1] != c[1]
            or a[1] == "D"
            or b[1] != "D"
            or c[2] != "D age"
        ):
            raise ValueError("Unexpected donor/recipient order")
        years, r0, ra, rs, d0, da, ds = table[a[0]]
        history.append(
            [
                int(da),
                int(ra),
                int(years),
                float(ds == "M"),
                float(rs == "M"),
                int(d0),
                int(r0),
            ]
        )
        repeated_reference = []
        for row, values, expected in [
            (a, recipient, rnorm),
            (b, donor, dnorm),
            (c, repeat, repeated_reference),
        ]:
            cells = row[-1].split()
            values.append(list(map(float, cells[::3])))
            expected.append(list(map(float, cells[1::3])))
        # Supplemental pair 13 (one-based) is plotted 28th in Figure 1.
        flags.append(
            [
                int(ra) != int(a[2]) or int(da) != int(b[2]),
                recipient[-1] != repeat[-1],
                dnorm[-1] != repeated_reference[0],
                j == 12,
            ]
        )
    panel = tuple(np.array(x, float) for x in (history, donor, recipient, dnorm, rnorm))
    return panel, np.array(repeat, float), np.array(flags, bool)


def load(folder, download=False):
    from pypdf import PdfReader

    folder = verify(folder, download, FILE)
    pdf = PdfReader(folder / "hct-pairs.pdf")

    def extract(pages):
        return " ".join(" ".join(pdf.pages[i].extract_text().split()) for i in pages)

    return parse(extract([18]), extract(range(26, 32)))
