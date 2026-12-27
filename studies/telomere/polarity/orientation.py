"""Check archived harmonized signs using the supplied, unharmonized effect columns."""

import gzip
import math
from collections import Counter

from .sources import panels


def verify(path, archive):
    target = {
        str(r[1]) + ":" + str(r[2]): r
        for panel in panels()
        for r in panel
        if isinstance(archive[r[3]], list)
    }
    if len(target) != sum(isinstance(x, list) for x in archive.values()):
        raise ValueError("Ambiguous positions")
    counts = Counter()
    with gzip.open(path) as f:
        fields = f.readline().decode().split()
        if fields[19:24] != [
            "beta",
            "standard_error",
            "effect_allele",
            "other_allele",
            "effect_allele_frequency",
        ]:
            raise ValueError("Unexpected raw columns")
        for line in f:
            marker = line.partition(b"\t")[0].split(b"_")
            if len(marker) != 4:
                continue
            key = (marker[0] + b":" + marker[1]).decode()
            if key not in target:
                continue
            v = line.decode().split()
            r = target[key]
            if set(v[4:6]) != set(r[4:6]):
                continue
            ea, oa = v[21:23]
            if {ea, oa} != set(r[4:6]):
                raise ValueError("Check strand")
            signed = 1 if ea == r[5] else -1
            beta, se, freq = archive[r[3]]
            raw_af = float(v[23])
            checks = [
                (beta, signed * float(v[19])),
                (se, float(v[20])),
                (freq, raw_af if signed == 1 else 1 - raw_af),
            ]
            if not all(
                math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10) for a, b in checks
            ):
                raise ValueError(f"Raw discrepancy {r[3]}")
            counts["same" if signed == 1 else "reversed"] += 1
            del target[key]
    if target:
        raise ValueError("Some harmonized markers lack original allele check")
    return dict(counts)
