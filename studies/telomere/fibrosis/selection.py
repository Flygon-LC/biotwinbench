"""Identify US-only lead loci using the publication and full blood summary statistics."""

import json

from .blocks import ROOT


def rebuild(folder):
    from studies.telomere.genetics import sources as s

    for file in [s.ST7, s.US]:
        s.verify(folder / file, s.FILES[file][1])
    selected = {}
    for r in s.table(folder / s.ST7, 7)[3:]:
        if r[:2] != ("AoU", "EUR"):
            continue
        uid = r[2][3:]
        c, pos, ref, alt = uid.split(":")
        if (
            not c.isdigit()
            or int(c) > 22
            or len(ref) != 1
            or len(alt) != 1
            or alt != r[4]
        ):
            continue
        candidate = (float(r[8]), int(pos), uid)
        selected[r[3]] = min(selected.get(r[3], candidate), candidate)
    table = s.summary(folder / s.US, [r[2] for r in selected.values()])
    if len(table) != len(selected):
        raise ValueError("Unavailable USA lead")
    return {k: list(v) for k, v in sorted(table.items())}


def panel():
    out = []
    for uid, (f, b, se) in json.loads((ROOT / "usa.json").read_text()).items():
        c, pos, a0, a1 = uid.split(":")
        out.append(["US", int(c), int(pos), uid, a0, a1, uid, None, f, None, b, se])
    return out
