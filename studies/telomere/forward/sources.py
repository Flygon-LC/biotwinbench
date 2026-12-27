"""Read only the open SATSA supplementary workbook. Never serialize study rows."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from urllib.request import urlopen

import numpy as np

FILE = "elife-51507-supp2.xlsx"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7012595.1/" + FILE
DIGEST = "eb2ce18467693d27338f215c3b81609e62a0f222e87c6f11b679320aa3db6269"
PLAN = "8cc33517b2976476b1011daf266f2db76e155ff99aa419b9b6043acf58adc67a"


@dataclass(frozen=True)
class Panel:
    family: np.ndarray
    trend: np.ndarray
    markers: np.ndarray
    past: np.ndarray
    target: np.ndarray
    gap: np.ndarray


def visit_rows(folder, download=False):
    from openpyxl import load_workbook

    if sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan changed")
    path = folder / FILE
    if download and not path.exists():
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with urlopen(URL, timeout=60) as src:
            raw = src.read()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("unexpected workbook")
        with path.open("xb") as out:
            out.write(raw)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("workbook changed")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        book.active.reset_dimensions()
        it = book.active.iter_rows(max_col=15, values_only=True)
        if list(next(it))[1:] != [
            "id",
            "twin_pair_id",
            "measurement",
            "sex",
            "age",
            "telomere",
            "dnamage_horvath",
            "dnamage_hannum",
            "dnamage_pheno",
            "dnamage_grim",
            "physio_age",
            "cognition",
            "fai",
            "fi",
        ]:
            raise ValueError("unexpected header")
        data = defaultdict(lambda: defaultdict(list))
        for row in it:
            _, person, pair, wave, sex, age, ts, *_ = row
            data[int(pair)][int(person)].append(
                np.asarray(
                    [age, {"women": 1, "men": 0}[sex], wave, ts, *row[-4:]], float
                )
            )
    finally:
        book.close()
    people = [p for f in data.values() for p in f]
    if (len(data), len(people), len(set(people))) != (445, 845, 845) or sum(
        len(v) for g in data.values() for v in g.values()
    ) != 3973:
        raise ValueError("unexpected coverage")
    for g in data.values():
        if len(g) > 2 or len({r[1] for v in g.values() for r in v}) != 1:
            raise ValueError("family mismatch")
        for person, v in g.items():
            a = np.array(sorted(v, key=lambda r: r[0]))
            if np.any(np.diff(a[:, [0, 2]], axis=0) <= 0) or np.any(a[:, 3] <= 0):
                raise ValueError("visit order or ratio invalid")
            g[person] = a
    return data


def build(data, function=False, horizon=5):
    rows = []
    for family, people in sorted(data.items()):
        for a, b in permutations(people.values(), 2):
            at = a[np.isfinite(a[:, 3])]
            bt = b[np.isfinite(b[:, 3])]
            if not len(at) or not len(bt):
                continue
            i, j = at[0], bt[0]
            lag = round(j[0] - i[0], 3)
            if abs(lag) > 1:
                continue
            if function and not np.isfinite(i[4:]).all():
                continue
            start = max(i[0], j[0])
            pool = a[np.isfinite(a[:, 4:]).all(1)] if function else at
            eligible = pool[np.round(pool[:, 0] - start, 3) >= horizon]
            if not len(eligible):
                continue
            target = eligible[0]
            age = (i[0] - 65) / 10
            t = round(target[0] - i[0], 3)
            trend = [1.0, age, age * age, i[1], age * i[1], t / 10, lag, i[2] / 5]
            rows.append(
                (
                    family,
                    trend,
                    np.log([i[3], j[3]]),
                    i[4:] if function else [],
                    target[4:] if function else np.log(target[3]),
                    round(target[0] - start, 3),
                )
            )
    return Panel(*(np.asarray(col) for col in zip(*rows, strict=True)))


def load(folder, download=False):
    data = visit_rows(folder, download)
    a, b = build(data), build(data, True)
    if len(a.family) != 210:
        raise ValueError("unexpected long follow-up count")
    return a, b
