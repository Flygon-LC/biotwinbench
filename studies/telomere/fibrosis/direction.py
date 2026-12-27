"""Previously unseen positions, selected using two blood measurements only."""

import gzip
import json
from collections import defaultdict

from . import holdout, selection
from .sources import ROOT, candidates, checked

LOCK = "66de3a84d774a82e0493bf6a0a7248a0e0a0293471e16c6f2dc37101f82d1c56"


def screen(file, match=None):
    with gzip.open(file) as f:
        if f.readline().split() != b"UID EAF BETA SE LOG10P N".split():
            raise ValueError("Columns")
        for line in f:
            key, _, fields = line.partition(b"\t")
            if match is not None and key not in match:
                continue
            freq, b, se = map(float, fields.split()[:3])
            if not 0.05 <= freq <= 0.95 or se <= 0 or abs(b) < 2 * se:
                continue
            parts = key.split(b":")
            if len(parts) != 4:
                continue
            ch, _pos, a, h = parts
            if (
                not ch.isdigit()
                or not 1 <= int(ch) <= 22
                or len(a) != 1
                or len(h) != 1
                or set(a + h) not in (set(b"AC"), set(b"AG"), set(b"TC"), set(b"TG"))
            ):
                continue
            yield key, (freq, b, se)


def rebuild(folder):
    from studies.telomere.genetics import sources as g

    checked(ROOT / "DIRECTION.md", LOCK)
    for file in (g.UK, g.US):
        g.verify(folder / file, g.FILES[file][1])
    found = defaultdict(list)
    for r in candidates()[1] + selection.panel() + holdout.panel():
        found[r[1]].append(r[2])
    us = dict(screen(folder / g.US))
    pool = []
    for k, (freq, b, se) in screen(folder / g.UK, us):
        f, v, s = us[k]
        if abs(freq - f) > 0.1 or v * b <= 0:
            continue
        z = (b / se**2 + v / s**2) / (se**-2 + s**-2) ** 0.5
        if abs(z) >= 3.5:
            pool.append((-abs(z), k.decode(), f, v, s, freq, b, se))
    selected = {}
    for neg, uid, *values in sorted(pool):
        c, p = map(int, uid.split(":")[:2])
        if c == 6 and 25000000 <= p <= 34000000:
            continue
        if any(abs(p - l) <= 1000000 for l in found[c]):
            continue
        selected[uid] = [*values, round(-neg, 9)]
        found[c].append(p)
        if len(selected) == 250:
            break
    return {"candidates": len(pool), "markers": selected}


def panel():
    rows = []
    for uid, (f, b, se, _, _, _, z) in json.loads((ROOT / "screen.json").read_text())[
        "markers"
    ].items():
        c, pos, a0, a1 = uid.split(":")
        rows.append(
            ["screen", int(c), int(pos), uid, a0, a1, uid, None, f, None, b, se, z]
        )
    return rows


def study(clinical=True):
    import numpy as np

    from .audit import audit
    from .evaluate import clean

    checked(ROOT / "DIRECTION.md", LOCK)
    a, b = [
        json.loads((ROOT / (label + ".json")).read_text())["aligned"]
        for label in ("screen_ehr", "screen_clinical")
    ]
    if not clinical:
        a, b = b, a
    label = "clinical" if clinical else "ehr"
    coefficients = audit(clinical)
    from .replication import pair

    tr = pair(False)
    tr_b, src, tar, err = (
        (tr[0], tr[3], tr[1], tr[2]) if clinical else (tr[0], tr[1], tr[3], tr[4])
    )
    coeff = np.linalg.lstsq(
        np.column_stack([src, tr_b]) / err[:, None], tar / err, rcond=None
    )[0]
    np.testing.assert_allclose(coeff, coefficients["joint"], atol=1e-6)
    subset = [r for r in panel() if r[3] in a and r[3] in b]
    c, x, s, y, se, z = [
        np.array(q)
        for q in zip(
            *[(r[1], -r[10], a[r[3]][0], b[r[3]][0], b[r[3]][1], r[12]) for r in subset]
        )
    ]
    joint = coeff[0] * s + coeff[1] * x
    scores = {
        "blood": (x * y > 0).astype(float),
        "source": (s * y > 0).astype(float),
        "joint": (joint * y > 0).astype(float),
        "chance": np.full(len(x), 0.5),
    }
    groups = np.unique(c)
    rng = np.random.default_rng(51224)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    flips = rng.integers(0, 2, size=(9999, len(groups))) * 2 - 1
    n = np.array([(c == g).sum() for g in groups])
    results = {}
    for name in ["source", "chance", "joint"]:
        v = scores["blood"] - scores[name]
        d = np.array([v[c == g].sum() for g in groups])
        results[name] = {
            "gain": float(100 * v.mean()),
            "range": np.quantile(
                100 * d[draws].sum(axis=1) / n[draws].sum(axis=1), [0.025, 0.975]
            ).tolist(),
            "min_delete": 100 * min((d.sum() - d) / (len(v) - n)),
            "p": float((1 + np.count_nonzero(flips @ d >= d.sum())) / 10000),
        }
    passing = (
        len(x) >= 100
        and len(groups) >= 15
        and scores["blood"].mean() >= 0.6
        and results["source"]["gain"] >= 5
        and all(
            results[k]["range"][0] > 0
            and results[k]["min_delete"] > 0
            and results[k]["p"] < 0.05
            for k in ["source", "chance"]
        )
    )
    top = np.argsort(-z)[: len(z) // 2]
    return clean(
        {
            "target": label,
            "n": len(x),
            "chromosomes": len(groups),
            "correct": {k: int(v.sum()) for k, v in scores.items() if k != "chance"},
            "top_n": len(top),
            "top": {k: int(v[top].sum()) for k, v in scores.items() if k != "chance"},
            "comparisons": results,
            "mse": {
                "joint": np.mean(((joint - y) / se) ** 2),
                "lung": np.mean(
                    (
                        (np.sum(src * tar / err**2) / np.sum((src / err) ** 2) * s - y)
                        / se
                    )
                    ** 2
                ),
                "zero": np.mean((y / se) ** 2),
            },
            "passed": passing,
        }
    )
