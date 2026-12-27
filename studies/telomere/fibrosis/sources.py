"""Join autosomal PC1 sentinels to four GRCh38 lung summary studies."""

import json
import math
from collections import Counter

from .blocks import ROOT, Fetch, decode, digest, index, intervals


def checked(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Changed input {path}")


def candidates():
    file = ROOT.parent / "genetics/summary.json"
    checked(file, "63f463bba835fc041040538b071d2f542b911d526b76b434a08c6414d2e4ed95")
    blood = json.loads(file.read_text())
    rows = [r for r in blood["uk"] if r[0] == "PC1" and 1 <= r[1] <= 22]
    if len({r[6] for r in rows}) != len(rows) or len(rows) != 183:
        raise ValueError("Check loci")
    return blood, rows


def compatible(af, b, se, ref):
    return (
        all(map(math.isfinite, (af, b, se)))
        and se > 0
        and 0.01 <= af <= 0.99
        and abs(af - ref) <= 0.1
    )


def alt(r, study):
    c, pos, other, allele = r[1], r[2], r[4], r[5]
    q = []
    for a, b, u in ((other, allele, 1), (allele, other, -1)):
        match = study.get(f"{c}:{pos}:{a}:{b}")
        if match:
            f, v, s = match
            if compatible(f if u == 1 else 1 - f, v, s, r[8]):
                q.append(u * v)
    if len(q) > 1:
        raise ValueError("Ambiguous matching")
    return q[0] if q else None


def align(r, items):
    a, b = r[4:6]
    if a not in set("ACGT") or b not in set("ACGT"):
        return "not_snp"
    if not 0.01 <= r[8] <= 0.99:
        return "blood_frequency"
    if not compatible(r[8], r[10], r[11], r[8]):
        return "blood_invalid"
    pairs = [t for t in items if set(t[2:4]) == {a, b}]
    if not pairs:
        return "no_allele_match"
    if len(pairs) != 1:
        return "multiple"
    row = pairs[0]
    direction = 1 if row[2] == b else -1
    try:
        coef, se, f = map(float, row[4:7])
    except ValueError:
        return "missing_value"
    f = f if direction == 1 else 1 - f
    if not compatible(f, coef, se, r[8]):
        return "lung_frequency_or_invalid"
    return [direction * coef, se, f]


def extract(folder, id, download=False, us=False, fresh=False, screen=False):
    if screen:
        from .direction import panel

        rows = panel()
    elif fresh:
        from .holdout import panel

        rows = panel()
    elif us:
        from .selection import panel

        rows = panel()
    else:
        _, rows = candidates()
    coords = {(r[1], r[2]): set() for r in rows}
    f = Fetch(folder)
    manifest = {}

    def get(span=None):
        if (
            not download
            and not (
                f.folder
                / (str(id) + (".tbi" if not span else f"-{span[0]}-{span[1]}.bgz"))
            ).is_file()
        ):
            raise FileNotFoundError("Missing slice. Use --download.")
        raw = f.get(id, span)
        manifest[str(span)] = digest(raw)
        return raw

    try:
        idx = index(get())
        bounds = []
        for span in intervals(idx, coords):
            lines = decode(get(span))
            if (
                span[0] == 0
                and lines[0].split()[:7]
                != b"chromosome base_pair_location effect_allele other_allele beta standard_error effect_allele_frequency".split()
            ):
                raise ValueError("Column names changed")
            locs = []
            for line in lines:
                t = line.strip().split(b"\t")
                if (
                    len(t) != (21 if id == 90399720 else 12)
                    or not t[0].isdigit()
                    or not t[1].isdigit()
                ):
                    continue
                loc = (int(t[0]), int(t[1]))
                locs.append(loc)
                if loc in coords:
                    coords[loc].add(tuple(v.decode() for v in t))
            if locs:
                bounds.append((min(locs), max(locs)))
    finally:
        f.close()
    excluded = Counter()
    out = {}
    for r in rows:
        loc = (r[1], r[2])
        if not any(a <= loc <= b for a, b in bounds) and loc[1] < (
            len(idx[str(loc[0])]) << 14
        ):
            raise ValueError(f"No blocks enclosing {loc}")
        matches = coords[loc]
        if fresh:
            matches = [v for v in matches if v[8] == r[3]]
        hit = align(r, matches)
        if type(hit) == str:
            excluded[hit] += 1
            continue
        out[r[3]] = hit
    return {
        "source": id,
        "hash": digest(json.dumps(manifest, sort_keys=True).encode()),
        "excluded": dict(excluded),
        "aligned": out,
    }
