"""Post-score coordinate check. No fractions or effect sizes are used for linkage."""

import gzip
from collections import defaultdict


def project(points, path):
    # UCSC chain blocks are zero-based, half-open. Only same-chromosome plus
    # strand blocks are candidates for the single-base records in these tables.
    out = defaultdict(dict)
    for chrom, pos in points:
        out[chrom][pos] = set()
    active = None
    with gzip.open(path, "rt") as stream:
        for line in stream:
            t = line.split()
            if not t:
                continue
            if t[0] == "chain":
                active = out.get(t[2]) if t[2] == t[7] and t[4] == t[9] == "+" else None
                a, b = int(t[5]), int(t[10])
            elif active:
                length = int(t[0])
                for pos, placements in active.items():
                    if a <= pos < a + length:
                        placements.add(b + pos - a)
                if len(t) == 3:
                    a += length + int(t[1])
                    b += length + int(t[2])
    return {(c, p): v for c, d in out.items() for p, v in d.items()}


def validate(prior, last, files):
    def pos(r):
        return ("chr" + str(int(r["Chromosome"])), int(r["Start"]) - 1)

    def key(r):
        return tuple(r[k] for k in ("Sample ID", "Gene", "Chromosome", "WT", "MT"))

    sites = defaultdict(set)
    for r in prior:
        if key(r) in {key(z) for z in last}:
            sites[key(r)].add(pos(r))
    if len(sites) != len(last) or any(len(v) != 1 for v in sites.values()):
        raise ValueError("Unresolved earlier coordinates")
    pairs = []
    for r in last:
        if len(r["WT"]) != 1 or len(r["MT"]) != 1:
            raise ValueError("Only single positions are checked")
        pairs.append((next(iter(sites[key(r)])), pos(r)))
    fw = project([x for x, y in pairs], files["forward"])
    rv = project([y for x, y in pairs], files["reverse"])
    if any(fw[x] != {y[1]} or rv[y] != {x[1]} for x, y in pairs):
        raise ValueError("Inconsistent crosswalk")
    return {"direct": sum(x == y for x, y in pairs), "reciprocal": len(pairs)}
