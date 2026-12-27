"""Decode the vector rank grids from Martin et al. without digitizing identities."""

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from pypdf import PdfReader

from .sources import verify

FILES = {
    "pot1-ranks.pdf": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC13669393.1/PMC13669393.1.pdf",
        "db116ece54356a27f7c1642a23bf6dc124b8ab66437e1770fab1c545810d67e9",
    )
}
# In this PDF each solid point is a translated circle of eight cubic segments.
DOT = re.compile(r"1 0 0 1 ([.\d]+) ([.\d]+) cm\s+0 0 m\s+((?:[^\n]* c\s+){8})f")
PALETTE = {
    ".84375 .48047 .058594 0": 1,
    "0 .61719 1 0": 2,
    ".35 1 .35 .1": 3,
    ".79688 .10938 1 .011719": 4,
    "0 .9 .85 0": 5,
}


@dataclass(frozen=True)
class Pair:
    family: int
    child: int
    maternal: bool
    parent_carrier: bool
    child_carrier: bool
    parent: np.ndarray
    target: np.ndarray

    @property
    def both(self):
        return self.parent_carrier and self.child_carrier


def grid(values):
    a = np.array(values)
    if not np.isfinite(a).all() or a.size < 2 or np.ptp(a) <= 0:
        raise ValueError("Invalid axis")
    coordinate = (a - a.min()) * (len(a) - 1) / np.ptp(a)
    rank = np.argsort(np.argsort(a))
    if np.max(np.abs(coordinate - rank)) > 0.002:
        raise ValueError("Point outside rank grid")
    return rank


def panels(raw, figure):
    groups = defaultdict(list)
    for match in DOT.finditer(raw):
        x, y = map(float, match.groups()[:2])
        radius = float(match[3].splitlines()[1].split()[4])
        k = raw.rfind(" k\n", 0, match.start())
        colour = raw[raw.rfind("\n", 0, k) + 1 : k]
        if figure == 3 and x > 220 and 1.1 < radius < 1.3:
            maternal = x < 370
            if colour != (
                ".74609 .41797 .10156 0" if maternal else ".21094 .98047 1 .125"
            ):
                raise ValueError("Unexpected parent colour")
            key = (1 if y > 285 else 2, 1, maternal, not maternal, True)
        elif figure == 4 and 1.4 < radius < 1.5:
            child = PALETTE[colour]
            if (child in (3, 5)) != (x > 218):
                raise ValueError("Sibling colour disagrees with panel")
            key = (3, child, y > 540, y > 540, x > 218)
        else:
            continue
        groups[key].append((x, y))
    return [
        Pair(*key, grid(y), grid(x))
        for key, marks in sorted(groups.items())
        for x, y in [zip(*marks)]
    ]


def load_pairs(directory, download=False):
    path = verify(directory, download, FILES)
    pdf = PdfReader(path / "pot1-ranks.pdf")
    pairs = []
    for figure, page in ((3, 5), (4, 7)):
        raw = pdf.pages[page].get_contents().get_data().decode("latin1")
        pairs.extend(panels(raw, figure))
    if [len(p.target) for p in pairs] != [
        34,
        43,
        30,
        33,
        40,
        40,
        36,
        41,
        41,
        39,
        38,
        41,
        40,
        40,
    ]:
        raise ValueError("Unexpected grid counts")
    checks = {}
    for panel, mom, child, printed in zip(
        "ABCD",
        (True, True, False, False),
        (False, True, False, True),
        (0.38, 0.0027, 0.20, 0.11),
    ):
        keep = [
            p
            for p in pairs
            if p.family == 3 and p.maternal == mom and p.child_carrier == child
        ]
        x = np.concatenate([p.parent for p in keep])
        y = np.concatenate([p.target for p in keep])
        adjusted = 1 - (1 - np.corrcoef(x, y)[0, 1] ** 2) * (len(x) - 1) / (len(x) - 2)
        if abs(adjusted - printed) > (0.00005 if panel == "B" else 0.005):
            raise ValueError(f"Panel {panel}, adjusted R² {adjusted}")
        checks[panel] = adjusted
    return pairs, checks
