"""Use only three hash-checked published supplements. No specimen export."""

import time
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from biotwinbench.simulators.telomere_bridge import Panel
from studies.telomere.somatic import sources


def read(folder, download=False):
    folder = Path(folder).expanduser().resolve()
    if folder.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Choose a cache outside this checkout")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    docs = {}
    for key in ("association", "sardinia", "whi"):
        prefix, name, digest = sources.FILES[key]
        p = folder / name
        if p.is_symlink():
            raise ValueError("No linked files")
        if download and not p.exists():
            for attempt in range(3):
                try:
                    with urlopen(
                        f"https://pmc-oa-opendata.s3.amazonaws.com/{prefix}/{name}",
                        timeout=60,
                    ) as f:
                        data = f.read(5000000)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(3)
            if sha256(data).hexdigest() != digest:
                raise ValueError("Source changed")
            with p.open("xb") as file:
                file.write(data)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong input")
        docs[key] = p
    keys, proxy, _ = sources.association(docs["association"])
    people = [sources.records(docs[k], k == "whi") for k in ("sardinia", "whi")]
    return keys, proxy["uk"], people


def panel(people, keys, floor=0.005, recount=False):
    rows = []
    for i, p in enumerate(people):
        visits = sorted(set.union(*(set(r) for r in p.values())))
        if len(visits) < 4:
            continue
        a, b, c, d = visits[0], visits[1], visits[-2], visits[-1]
        eligible = {
            k: r
            for k, r in p.items()
            if a in r and b in r and floor <= max(r[a][0], r[b][0]) < 0.4
        }
        for k, r in eligible.items():
            if k[0] not in keys or c not in r or d not in r:
                continue
            others = [v for j, v in eligible.items() if k != j]
            extra = [
                len(others),
                sum(v[b][0] for v in others),
                sum((v[b][0] - v[a][0]) / (b - a) for v in others),
            ]
            rows.append(
                (
                    i,
                    keys.index(k[0]),
                    [a, b, c, d],
                    [r[j][2 if recount else 0] for j in (a, b, c, d)],
                    extra,
                )
            )
    i, k, t, y, e = map(np.asarray, zip(*rows, strict=True))
    return Panel(np.unique(i, return_inverse=True)[1], k, t, y, e)
