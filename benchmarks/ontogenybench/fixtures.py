"""Deterministic fixture factory. No generator state belongs in the blind packet."""

from __future__ import annotations

import hashlib
import math
import random
from itertools import product

import compute_gold as cg

VERSION = "0.5.0"
CALIBRATED = (5, 6, 11, 18, 23, 24)
# Rejection indices are frozen before calibration. Calibration has a separate namespace.
RELEASE = {15: 18, 16: 1}


def digest(n, fixture, case, purpose, path=""):
    key = f"ontogenybench|{VERSION}|ont_{n:02}|{fixture}|{case}|{purpose}|{path}"
    return hashlib.sha256(key.encode()).hexdigest()


def rng(n, fixture, case, purpose="parameters", path=""):
    return random.Random(int(digest(n, fixture, case, purpose, path), 16))


def case_inputs(n, case=None):
    case = case or f"release/{RELEASE.get(n, 0)}"
    files = cg.filenames(n)
    R = rng(n, files[0], case)
    p, t = {}, {}

    def table(name, header, rows, idcol=None):
        filename = f"{n:02}_{name}.tsv"
        assert filename in files
        # Input keys are assigned before any outcome computation. No latent row fields.
        order = sorted(range(len(rows)), key=lambda j: digest(n, filename, case, "order", j))
        out = []
        for k, j in enumerate(order):
            x = dict(zip(header.split(), map(str, rows[j]), strict=True))
            if idcol:
                x = {idcol: digest(n, filename, case, "id", k)[:10], **x}
            out.append(x)
        t[name] = out

    markers = ["000000"] * 2 + ["111111"] * 2
    if n in (1, 24):
        if n == 1:
            p = dict(m_slot=1, p_slot=2)
            table(
                "markers",
                "parent slot ancestry",
                [(a, i, b) for a in "mp" for i, b in enumerate(markers)],
            )
            events = [
                [(2, 1, 3), (4, 0, 2), (5, 1, 2), (3, 1, 3)],
                [(1, 0, 2), (3, 1, 2), (5, 0, 3), (4, 0, 2)],
            ]
        else:
            p = dict(m_slot=1, p_slot=3, markers=[list(map(int, x)) for x in markers])
            events = [[(2, 1, 3), (3, 0, 2), (4, 1, 3)], [(1, 0, 3), (2, 1, 2), (3, 0, 3)]]
        # Randomize the two homolog labels together, preserving reciprocal dosage in 24.
        if R.random() < 0.5:
            p["m_slot"] ^= 2
            p["p_slot"] ^= 2
            events = [[(cut, i ^ 2, j ^ 2) for cut, i, j in e] for e in events]
        table(
            "exchanges" if n == 1 else "events",
            "parent seq cut i j",
            [(a, i, *e) for a, rows in zip("mp", events) for i, e in enumerate(rows)],
        )
    if n == 2:
        table(
            "germline",
            "track initial loss write loss_epochs write_epochs",
            [
                (name, x, round(R.uniform(0.41, 0.58), 3), w, 5, 4)
                for name, x, w in [
                    ("m_icr", 0.79, 0.022),
                    ("p_icr", 0.16, 0.613),
                    ("m_bg", 0.53, 0.225),
                    ("p_bg", 0.64, 0.207),
                ]
            ],
        )
    if n == 3:
        p = dict(hours=4, ticks_per_hour=128)
        cuts = [0, 68, 119, 166, 225, 291, 356, 414, 467, 512]
        U = rng(n, files[1], case)
        table(
            "drive",
            "start_tick end_tick u",
            [
                (a, b, round(U.uniform(1.12, 1.89), 4) if j % 2 == 0 else 0)
                for j, (a, b) in enumerate(zip(cuts, cuts[1:]))
            ],
        )
    if n == 4:
        p = dict(
            gap=0.55,
            envelope=0.42,
            replication=0.88,
            activation=2,
            cleavage=19,
            routing={a: ["AB"] * 23 for a in "mp"},
        )
        p["routing"]["m"][R.randrange(23)] = "AX"
        p["routing"]["p"][R.randrange(23)] = "BB"
        U = rng(n, files[1], case)
        table(
            "tracks",
            "tick mx my mz px py pz mr pr me pe ms ps",
            [
                (
                    i,
                    0.06 * i,
                    0.3,
                    0.1,
                    0.06 * i + max(2.35, 5.22 - 0.36 * i),
                    0.5,
                    U.uniform(0.1, 0.3),
                    1.05,
                    1.12,
                    max(0.05, 1 - 0.069 * max(0, i - 4)),
                    max(0.03, 1 - 0.081 * max(0, i - 5)),
                    min(1, 0.092 * i),
                    min(1, 0.079 * i),
                )
                for i in range(20)
            ],
        )
    if n == 5:
        p = dict(
            base=[38, 42, 49, 51, 57],
            fixed=[1, 1, 1, 1, 1],
            shift=[1, 1, 3, 4, 5],
            arrest=[0, 0, 5.5, 9.5, 13.5],
            threshold=2.7,
        )
        rows = []
        for g in range(1, 6):
            for bits in product("01", repeat=g):
                path = "".join(bits)
                shared = rng(n, files[1], case, "siblings", path[:-1]).randint(-4, 4)
                u = rng(n, files[1], case, "innovations", path)
                rows.append(
                    (
                        path,
                        shared,
                        u.randint(-3, 3),
                        u.randrange(100),
                        u.choice(["9/20", "11/20", "12/25", "13/25"]),
                    )
                )
        table("innovations", "path shared jitter draw f", rows)
    if n == 6:
        p = dict(
            d=[0.027, 0.041],
            a=[0.003, 0.009],
            b=[0.068, 0.098],
            s=[256, 320],
            k=0.39,
            q=0.018,
            sd_total=0.0014,
            sd_nascent=0.00055,
            queries=[480, 768],
        )
        states = list(cg.rna_states(p, R.choice(cg.candidates(p))))
        obs = []
        for tick in [32, 96, 144, 208, 272, 304, 352, 392, 432, 480, 768]:
            cells = 1 if tick < 96 else 2 if tick < 200 else 4 if tick < 480 else 8 if tick == 480 else 16
            M, N, Z = states[tick]
            u = rng(n, files[1], case, "noise", tick)
            obs.append(
                (
                    tick,
                    cells,
                    "" if tick in (144, 304, 480, 768) else (M + Z) / cells + u.gauss(0, p["sd_total"]),
                    "" if tick in (32, 208, 392, 480, 768) else N / cells + u.gauss(0, p["sd_nascent"]),
                )
            )
        table("rna", "tick cells total nascent", obs)
    if n == 7:
        table(
            "marks",
            "track initial maintenance oxidation",
            [
                (
                    label,
                    x,
                    y,
                    round(R.uniform(0.01, 0.035) if label.endswith("icr") else R.uniform(0.1, 0.21), 4),
                )
                for label, x, y in [
                    ("m_icr", 0.133, 0.931),
                    ("p_icr", 0.918, 0.979),
                    ("m_bg", 0.674, 0.33),
                    ("p_bg", 0.518, 0.27),
                ]
            ],
        )
    if n == 8:
        p = dict(orientation="ab is as supplied")
        table(
            "pairs",
            "m_bit p_bit m_mark p_mark",
            [(i, 1 - i, 0.087 + 0.107 * i, 0.827 - 0.131 * i) for i in range(2)],
            "pair",
        )
    if n == 9:
        p = dict(nodes=14)
        u = rng(n, files[1], case)
        table(
            "cells",
            "node exposure weight",
            [(i, round(u.uniform(0.08, 1.2), 3), round(u.uniform(0.5, 1.6), 3)) for i in range(14)],
        )
        order = list(range(14))
        rng(n, files[2], case).shuffle(order)
        table(
            "edges",
            "arm i j",
            [
                (arm, i, j)
                for arm, ids in (("base", list(range(14))), ("rewired", order))
                for i, j in zip(ids, ids[1:] + ids[:1])
            ],
        )
    if n == 10:
        v = [0.52, 0.27, 0.11, 0.034, 0.024, 0.017]
        table(
            "history",
            "start end early late",
            [(2 * i, 2 * i + 2, a, b) for i, (a, b) in enumerate(zip(v, v[::-1]))],
        )
    if n == 11:
        p = dict(escape=str(R.randint(11, 27) / 100))
        u = rng(n, files[1], case)
        table(
            "clones",
            "a b p",
            [(u.randint(1, 9), u.randint(1, 10), f"{u.randint(3, 16)}/20") for _ in range(9)],
            "founder",
        )
    if n == 12:
        p = dict(T=round(R.uniform(7.2, 8.1), 4), K=47.7)
    if n == 13:
        p = dict(gain=1.29)
        table("source", "site rate", [(0, 0.633), (1, 0.633)])
    if n == 14:
        weights = [R.uniform(0.6, 1.6) for _ in range(32)]
        p = dict(
            weights=[w / math.fsum(weights) for w in weights],
            mass=19.4,
            reserve=0.37,
            gates=[0.24, 0.73, 0.62, 0.31],
            gain=1.193,
            source=[0.47, 0.86, 0.36, 0.57],
        )
        rows = []
        for w in range(4):
            for i in range(32):
                j = i + (1 if (i == 0 or (i < 31 and w % 2)) else -1)
                rows.extend([(w, i, i, 0.72), (w, i, j, 0.28)])
        table("migration", "window i j weight", rows)
    if n == 15:
        p = dict(central=23, shifted=14, delta=0.94, persistence=3, observe=[95, 187], stop=1200)
        u = rng(n, files[1], case)
        # Keep the rest geometry and bend fixed. Three stiffness bands separate
        # the response times without putting sites on a sampled threshold.
        ks = [u.choice((1.75, 2.75, 3.6)) + u.uniform(-0.04, 0.04) for _ in range(48)]
        table(
            "folds",
            "site gap stiffness preferred bend",
            [(i, 1, k, 1.005, 0.01) for i, k in enumerate(ks)],
        )
    if n == 16:
        p = dict(offset=round(R.uniform(0.06, 0.1), 4))
        table("front", "site slow fast", [(i, (i + 1) * 68, (i + 1) * 49) for i in range(24)])
    if n == 17:
        p = dict(F=5.8, S=8.7, K=31.2)
        table(
            "recruitment",
            "start end rf rs kf ka kv",
            [
                (0, 2, 0.18, 0.23, 0.17, 0, 0),
                (2, 4, 0.16, 0.21, 0.29, 0.09, 0),
                (4, 5, 0.16, 0.21, 0.29, 0.09, 0.031),
                (5, 9, 0.1, 0.15, 0.21, 0.17, 0.085),
                (9, 12, 0.08, 0.11, 0.1, 0.13, 0.104),
            ],
        )
    if n == 18:
        u = rng(n, files[1], case)
        rows = [
            (f"{u.randint(1, 5)}/20", f"{u.randint(1, 6)}/20", f"{u.randint(7, 17)}/20") for _ in range(8)
        ]
        rows.sort(key=lambda x: cg.F(x[0]) + cg.F(x[1]))
        table(
            "offspring",
            "arm generation p q r",
            [
                (a, i, *law)
                for a, laws in (("early", rows), ("late", rows[::-1]))
                for i, law in enumerate(laws)
            ],
        )
    if n == 19:
        p = dict(Vm=2.9, Vf=1.65, cm=6.3, cf=1.1, query=dict(Vm=3.64, Vf=1.36, cm=8.2, cf=2.3, day=2.8))
        U = rng(n, files[1], case)
        G = U.uniform(0.4, 0.82)
        rows = []
        for day in (1, 2, 3, 4, 6):
            diff = 5.2 * math.exp(-G * day * (1 / 2.9 + 1 / 1.65))
            cf = (2.9 * 6.3 + 1.65 * 1.1 - 2.9 * diff) / 4.55
            rows.append((day, cf + diff, cf))
        table("pools", "day maternal fetal", rows)
    if n == 20:
        table(
            "shunts",
            "day Q f d a u v c e_h e_b e_l",
            [
                (179, 1.14, 0.32, 0.71, 0.38, 0.44, 0.39, 162, 0.22, 0.28, 0.34),
                (245, 1.58, 0.28, 0.64, 0.41, 0.38, 0.34, 171, 0.25, 0.32, 0.39),
            ],
        )
    if n == 21:
        rows = []
        for d in range(84, 280):
            x = (d - 84) / 196
            rows.append(
                (
                    d,
                    0.087 + 1.38 * x * x,
                    1.26 + 0.27 * x,
                    1.08 + 0.25 * x,
                    76 + 5 * math.sin(d / 21) - (18 if d >= 259 else 0),
                )
            )
        table("supply", "day G Qm Qf delta", rows)
    if n == 23:
        p = dict(lag=[0.21, 0.48, 0.31])
        u = rng(n, files[1], case)
        start, slope = u.uniform(1650, 2020), u.uniform(19, 27)
        table(
            "drive",
            "day mass",
            [(d, start + slope * (d - 224) + 27 * math.sin((d - 224) / 5)) for d in range(224, 280)],
        )
    if n == 24:
        cells = [[round(R.uniform(0.1, 1.17), 4), round(R.uniform(0.76, 1.32), 4)] for _ in range(18)]
        p.update(
            cells=cells,
            K=round(R.uniform(46, 55), 3),
            flows=[1.38, 1.27, round(R.uniform(77, 85), 3)],
            lag=[0.24, 0.47, 0.29],
            imprints={
                "m": [".76", ".49", ".021", ".974", ".015"],
                "p": [".13", ".56", ".61", ".953", ".023"],
            },
        )
        ids = list(range(len(cells)))
        rng(n, files[2], case).shuffle(ids)
        table("graph", "i j", list(zip(ids, ids[1:] + ids[:1])))
    if n == 22:
        return cg.load(22)
    return p, t
