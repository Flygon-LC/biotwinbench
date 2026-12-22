"""Recompute OntogenyBench from public fixtures alone. No suite or example reads."""

from __future__ import annotations

import csv
import heapq
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction as F
from itertools import groupby, product
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from biotwinbench.simulators import development_engine as model
from biotwinbench.simulators.development_engine import advance, hill, require

DATA = ROOT / "data"
FILES = """routes.json markers.tsv exchanges.tsv
germline.tsv
stores.json drive.tsv
spindle.json tracks.tsv
cycles.json innovations.tsv
candidates.json rna.tsv
marks.tsv
boundary.json pairs.tsv
polarity.json cells.tsv edges.tsv
competition.json history.tsv
escape.json clones.tsv
villi.json
strip.json source.tsv
axis.json migration.tsv
closure.json folds.tsv
clock.json front.tsv
heart.json recruitment.tsv
tree.json offspring.tsv
query.json pools.tsv
shunts.tsv
growth.json supply.tsv
who_efw.tsv
readiness.json drive.tsv
case.json events.tsv graph.tsv""".splitlines()

PARTITION = {"identifiable_params": ["G", "t_half"], "non_identifiable_params": ["D", "A", "L"]}
INTEGRATED = {3, 6, 9, 10, 12, 13, 14, 15, 16, 17, 21, 23, 24}


def filenames(n):
    return [f"{n:02}_{s}" for s in FILES[n - 1].split()]


def load(n, folder=DATA):
    p, tables = {}, {}
    for name in filenames(n):
        with (folder / name).open(encoding="utf-8", newline="") as f:
            if name.endswith(".json"):
                p = json.load(f)["parameters"]
            else:
                tables[name[3:-4]] = list(csv.DictReader(f, delimiter="\t"))
    return p, tables


def ordered(rows, key):
    return sorted(rows, key=lambda r: int(r[key]))


def fields(row, names, cast=float):
    return tuple(cast(row[k]) for k in names.split())


def prefix(label, values):
    return {label + "_" + k: v for k, v in values.items()}


def first(pairs):
    for i, ok in pairs:
        if ok:
            return i
    raise ValueError("required crossing missing")


def tetrad(parent, markers, events):
    xs = ordered([x for x in events if x["parent"] == parent], "seq")
    return model.route(markers, [fields(x, "cut i j", int) for x in xs])


def inheritance(p, t, r, m):
    out = {}
    for parent in ("m", "p"):
        markers = ordered([x for x in t["markers"] if x["parent"] == parent], "slot")
        rows = tetrad(parent, [[int(b) for b in x["ancestry"]] for x in markers], t["exchanges"])
        slot = p[parent + "_slot"]
        bits = rows[slot]
        out[parent + "_code"] = sum(b << (5 - j) for j, b in enumerate(bits))
        out[parent + "_switches"] = sum(a != b for a, b in zip(bits, bits[1:]))
        for j, b in enumerate(bits):
            out[f"{parent}_bit{j}"] = b
            if parent == "m":
                out[f"pb2_{j}"] = rows[slot ^ 1][j]
                out[f"pb1_{j}"] = sum(rows[i][j] for i in range(4) if i // 2 != slot // 2)
            else:
                for i in range(4):
                    if i != slot:
                        out[f"sperm{i}_{j}"] = rows[i][j]
    out["dose"] = out["m_bit4"] + out["p_bit4"]
    return out


def reset(p, t, r, m):
    tracks = {x["track"]: x for x in t["germline"]}
    out = {}
    for name, row in sorted(tracks.items()):
        other = ("m" if name[0] == "p" else "p") + name[1:]
        require(fields(row, "loss_epochs write_epochs", int) == (5, 4), "invalid epochs")
        base = model.germline(*fields(row, "initial loss write", F))
        swap = model.germline(tracks[other]["initial"], row["loss"], row["write"])[1]
        out.update(
            prefix(
                name,
                dict(
                    zip(
                        ["nadir", "final", "erased", "written", "swapped", "delta"],
                        (*base, swap, base[1] - swap),
                    )
                ),
            )
        )
    return out


def calcium(p, t, r, m):
    pulses = ordered(t["drive"], "start_tick")
    drive = [
        float(row["u"]) for row in pulses for _ in range(int(row["end_tick"]) - int(row["start_tick"]))
    ]
    ys = list(model.activation(drive, r))
    require(len(ys) == 512, "invalid pulse schedule")
    E, C, A, X, regen, use = ys[-1]
    m["activation"] = min(abs(y[3] - 0.4) for y in ys)
    return dict(
        activation_tick=first((i, y[3] >= 0.4) for i, y in enumerate(ys, 1)),
        peak=max(y[1] for y in ys),
        C_h1=ys[127][1],
        C_h2=ys[255][1],
        E=E,
        C=C,
        A=A,
        regeneration=regen,
        use=use,
    )


def spindle(p, t, r, m):
    rows = ordered(t["tracks"], "tick")
    gaps = [
        math.dist(fields(x, "mx my mz"), fields(x, "px py pz")) - float(x["mr"]) - float(x["pr"])
        for x in rows
    ]
    m["gap"] = min(abs(g - p["gap"]) for g in gaps)
    ok = [g <= p["gap"] and min(fields(x, "me pe")) > p["envelope"] for x, g in zip(rows, gaps)]
    app = first((i, a and b) for i, (a, b) in enumerate(zip(ok, ok[1:])))
    out = dict(activation=p["activation"], apposition=app, cleavage=p["cleavage"], pre_S=46, post_S=92)
    for parent in "mp":
        for key, suffix, threshold in [
            ("breakdown", "e", p["envelope"]),
            ("replicated", "s", p["replication"]),
        ]:
            v = [float(x[parent + suffix]) for x in rows]
            m[parent + key] = min(abs(a - threshold) for a in v)
            out[parent + "_" + key] = first(
                (j, a <= threshold if suffix == "e" else a >= threshold) for j, a in enumerate(v)
            )
        dst = "".join(p["routing"][parent])
        for label in "ABX":
            out[parent + "_" + label] = dst.count(label)
    joint = max(out[par + "_" + k] for par in "mp" for k in ("breakdown", "replicated"))
    require(out["activation"] < app < joint < out["cleavage"], "invalid event order")
    return dict(out, joint=joint, delay=joint - app)


def cleavage(p, t, r, m):
    paths = {x["path"]: x for x in t["innovations"]}
    require(len(paths) == len(t["innovations"]) == 62, "missing or duplicate path")
    out = {}
    m["arrest"] = min(abs(int(x["draw"]) - p["arrest"][len(path) - 1]) for path, x in paths.items())
    for arm in ("fixed", "shift"):
        heap = []

        def schedule(path, start, vol):
            g = len(path) - 1
            x = paths[path]
            lifetime = p["base"][g] + int(x["shared"]) + p[arm][g] * int(x["jitter"])
            require(lifetime > 0, "nonpositive lifetime")
            heapq.heappush(heap, (start + lifetime, path, vol))

        for founder in "01":
            schedule(founder, 0, F(1, 2))
        clones = [0, 0]
        volumes = [F(0), F(0)]
        divisions = {}
        cycling = arrested = 0
        while heap:
            tick, path, vol = heapq.heappop(heap)
            x = paths[path]
            g = len(path)
            if int(x["draw"]) < p["arrest"][g - 1]:
                arrested += 1
                clones[int(path[0])] += 1
                volumes[1] += vol
                continue
            divisions[path] = tick
            for b, f in enumerate((F(x["f"]), 1 - F(x["f"]))):
                if g == 5:
                    cycling += 1
                    clones[int(path[0])] += 1
                    volumes[0] += vol * f
                else:
                    schedule(path + str(b), tick, vol * f)
        rms = []
        for g in range(1, 6):
            sq = [
                (v - divisions[k[:-1] + "1"]) ** 2
                for k, v in divisions.items()
                if len(k) == g and k.endswith("0") and k[:-1] + "1" in divisions
            ]
            require(sq, "no dividing sister pairs")
            rms.append(math.sqrt(F(sum(sq), len(sq))))
        m[arm + "_rms"] = min(abs(a - p["threshold"]) for a in rms)
        out.update(
            prefix(
                arm,
                dict(
                    cycling=cycling,
                    arrested=arrested,
                    splits=len(divisions),
                    clone0=clones[0],
                    clone1=clones[1],
                    cycling_volume=volumes[0],
                    arrested_volume=volumes[1],
                    imbalance=F(abs(clones[0] - clones[1]), sum(clones)),
                    rms2=rms[1],
                    rms5=rms[4],
                    cross_gen=first((g, a >= p["threshold"]) for g, a in enumerate(rms, 1)),
                ),
            )
        )
    return out


def candidates(p):
    return list(product(*(p[k] for k in ("d", "a", "b", "s"))))


def rna_states(p, theta, r=1):
    d, a, b, s = theta
    k, q = p["k"], p["q"]

    def rhs(y):
        M, N, Z = y
        return -d * M, u - k * N, k * N - q * Z

    y = [1.0, 0.0, 0.0]
    yield y
    for i in range(max(p["queries"])):
        u = a + b * (i >= s)
        y = advance(y, rhs, 1 / 16, r)
        yield y


def transcription(p, t, r, m):
    obs = ordered(t["rna"], "tick")
    scores = []
    for index, theta in enumerate(candidates(p)):
        states = list(rna_states(p, theta, r))
        errors = []
        for x in obs:
            M, N, Z = states[int(x["tick"])]
            for channel, value in (("total", M + Z), ("nascent", N)):
                if x[channel]:
                    errors.append(
                        ((value / int(x["cells"]) - float(x[channel])) / p["sd_" + channel]) ** 2
                    )
        scores.append((fsum(errors), index))
    scores.sort()
    best, i = scores[0]
    m["fit_gap"] = scores[1][0] - best
    ys = list(rna_states(p, candidates(p)[i], r))
    m["cross"] = min(abs(y[2] - y[0]) for y in ys)
    out = dict(index=i, residual=best, cross_tick=first((t, z >= a) for t, (a, _, z) in enumerate(ys)))
    for label, tick in zip(("eight", "morula"), p["queries"]):
        M, N, Z = ys[tick]
        out.update(prefix(label, dict(M=M, Z=Z, N=N, total=M + Z, fraction=Z / (M + Z))))
    return out


def modifications(p, t, r, m):
    out = {}
    for x in sorted(t["marks"], key=lambda x: x["track"]):
        for i, v in model.marks(*fields(x, "initial maintenance oxidation", F)):
            if i in (2, 5):
                out.update(
                    prefix(f"{x['track']}_{i}", dict(zip(("m", "h", "u", "combined", "oxidation"), v)))
                )
    out["delta"] = out["p_icr_5_m"] - out["m_icr_5_m"]
    return out


def cis(p, t, r, m):
    out = {}
    for x in sorted(t["pairs"], key=lambda x: x["pair"]):
        bits = fields(x, "m_bit p_bit", int)
        label = x["pair"]
        for arm in ("ab", "ba"):
            (im, rm), (ip, rp) = [
                model.expression(b, v) for b, v in zip(bits, fields(x, "m_mark p_mark"))
            ]
            out.update(
                prefix(
                    label + "_" + arm,
                    dict(I_m=im, I_p=ip, R_m=rm, R_p=rp, I_total=im + ip, paternal_share=ip / (im + ip)),
                )
            )
            bits = bits[::-1]
        out[label + "_delta_I"] = out[label + "_ab_I_total"] - out[label + "_ba_I_total"]
    return out


def contact(p, t, r, m):
    cells = [fields(x, "exposure weight") for x in ordered(t["cells"], "node")]
    out = {}
    degrees = []
    for arm in ("base", "rewired"):
        edges = [fields(x, "i j", int) for x in t["edges"] if x["arm"] == arm]
        degrees.append([sum(i in e for e in edges) for i in range(len(cells))])
        for time, (te, icm) in model.polarity(cells, edges, r).items():
            out.update(prefix(f"{arm}_{time}", dict(TE=te, ICM=icm, fraction=te / (te + icm))))
    require(degrees[0] == degrees[1], "degree mismatch")
    return dict(out, delta=out["base_6_fraction"] - out["rewired_6_fraction"])


def competition(p, t, r, m):
    def rhs(y):
        U, E, B, F, R = y
        e, b = 0.35 * U * (1 - R), 0.45 * U * R
        return -e - b, e, b, u + 0.4 * E - 0.6 * F, 0.8 * (hill(F, 0.35) - R)

    out = {}
    for arm in ("early", "late"):
        y = [1.0, 0.0, 0.0, 0.05, 0.1]
        for row in ordered(t["history"], "start"):
            u = float(row[arm])
            end = int(row["end"])
            y = advance(y, rhs, end - int(row["start"]), (end - int(row["start"])) * 32 * r)
            if end in (4, 12):
                U, E, B, _, R = y
                out.update(prefix(f"{arm}_{end}", dict(U=U, E=E, B=B, R=R)))
        out.update(prefix(arm, dict(committed=E + B, share=E / (E + B))))
    return dict(out, delta=out["early_share"] - out["late_share"])


def clonal(p, t, r, m):
    table = {(0, 0): F(1)}
    a = b = 0
    for x in t["clones"]:
        i, j = fields(x, "a b", int)
        prob = F(x["p"])
        a += i
        b += j
        new = defaultdict(F)
        for (k, l), w in table.items():
            new[k + i, l + j] += prob * w
            new[k, l] += (1 - prob) * w
        table = new

    # Gate the support on both majority boundaries and on the skew cutoff.
    m["X_majority"] = min(abs(i / a - 0.5) for i, j in table)
    m["Y_majority"] = min(abs(j / b - 0.5) for i, j in table)
    m["X_skew"] = min(abs(i / a - 0.75) for i, j in table)

    def avg(f):
        return sum((w * f(F(i, a), F(j, b)) for (i, j), w in table.items()), F())

    X, Y, XY = avg(lambda x, y: x), avg(lambda x, y: y), avg(lambda x, y: x * y)
    e = F(p["escape"])
    return dict(
        EX=X,
        EY=Y,
        EXY=XY,
        cov=XY - X * Y,
        skew=avg(lambda x, y: 4 * x >= 3),
        discordant=avg(lambda x, y: (2 * x - 1) * (2 * y - 1) < 0),
        below=avg(lambda x, y: 2 * x < 1),
        equal=avg(lambda x, y: 2 * x == 1),
        above=avg(lambda x, y: 2 * x > 1),
        reporter=e + (1 - e) * X,
    )


def trophoblast(p, t, r, m):
    out = {}
    for time, y in model.villi(p["T"], p["K"], r).items():
        out.update(prefix(f"t{time}", dict(zip("CSVDB", y), live=fsum(y[:3]), area_index=y[1] / 10)))
    return out


def gradient(p, t, r, m):
    source = [0.0] * 32
    for x in t["source"]:
        source[int(x["site"])] = float(x["rate"])
    out = {}
    for label, g in (("relay", p["gain"]), ("passive", 0)):
        windows = list(model.strip([source] * 4, g, r))
        A, B, E, P, D = windows[-1]
        m[label] = min(abs(a - 0.5) for a in A)
        moment = fsum(i * a for i, a in enumerate(A))
        out.update(
            prefix(
                label,
                dict(
                    front=max(i for i, a in enumerate(A) if a >= 0.5),
                    exposure_t8=fsum(windows[0][2]),
                    exposure_t16=fsum(windows[1][2]),
                    E_site8=E[8],
                    E_site16=E[16],
                    sum_A=fsum(A),
                    sum_B=fsum(B),
                    moment=moment,
                    centroid=moment / fsum(A),
                    P=P,
                    D=D,
                ),
            )
        )
    return out


def layers(p, t, r, m):
    prev = [0.0] * 32
    exposures = []
    for _, _, E, _, _ in model.strip([[u, u] + [0.0] * 30 for u in p["source"]], p["gain"], r):
        exposures.append([a - b for a, b in zip(E, prev)])
        prev = E
    out = {}
    for label, order in (("original", [0, 1, 2, 3]), ("swapped", [0, 3, 2, 1])):
        U = [w * (p["mass"] - p["reserve"]) for w in p["weights"]]
        endo, meso = [0.0] * 32, [0.0] * 32
        for w, idx in enumerate(order):
            edges = sorted(fields(x, "i j weight") for x in t["migration"] if int(x["window"]) == w)
            for i in range(32):
                require(abs(fsum(a for j, k, a in edges if int(j) == i) - 1) < 1e-12, "invalid migration")
            U = [fsum(U[int(i)] * a for i, j, a in edges if int(j) == k) for k in range(32)]
            for i, e in enumerate(exposures[idx]):
                z = U[i] * p["gates"][w] * hill(e, 2)
                endo[i] += z * hill(e, 5)
                meso[i] += z * (1 - hill(e, 5))
                U[i] -= z
            require(abs(fsum(U + endo + meso) + p["reserve"] - p["mass"]) < 1e-10, "window mass drift")
        moment = fsum(i * x for i, x in enumerate(meso))
        out.update(
            prefix(
                label,
                dict(
                    ectoderm=fsum(U),
                    mesoderm=fsum(meso),
                    endoderm=fsum(endo),
                    reserve=p["reserve"],
                    moment=moment,
                    centroid=moment / fsum(meso),
                ),
            )
        )
    return dict(out, delta=out["original_mesoderm"] - out["swapped_mesoderm"])


def closure(p, t, r, m):
    sites = [fields(x, "gap stiffness preferred bend") for x in ordered(t["folds"], "site")]
    n = len(sites)
    out = {}
    for arm in ("central", "shifted"):
        when = [None] * n
        seed = p[arm]
        when[seed] = 0
        gaps = [x[0] for x in sites]
        gaps[seed] = 0.0
        streak = [0] * n
        margin = math.inf

        def rhs(y):
            return [
                k * (a - y[i])
                + 0.12 * (y[max(0, i - 1)] - 2 * y[i] + y[min(i + 1, n - 1)])
                - (b + 0.4 * neighbors[i]) * y[i]
                if when[i] is None
                else 0.0
                for i, (_, k, a, b) in enumerate(sites)
            ]

        for tick in range(1, p["stop"] + 1):
            neighbors = [
                int(i > 0 and when[i - 1] is not None) + int(i < n - 1 and when[i + 1] is not None)
                for i in range(n)
            ]
            gaps = advance(gaps, rhs, 1 / 64, r)
            require(min(gaps) >= 0, "negative gap")
            for i, g in enumerate(gaps):
                if when[i] is None and neighbors[i]:
                    margin = min(margin, abs(g - p["delta"]))
                    streak[i] = streak[i] + 1 if g <= p["delta"] else 0
                    if streak[i] == p["persistence"]:
                        when[i] = tick
                        gaps[i] = 0.0
            if tick in p["observe"]:
                count = when.count(None)
                longest = max(
                    (len(list(v)) for open_, v in groupby(x is None for x in when) if open_), default=0
                )
                out.update(prefix(f"{arm}_{tick}", dict(open=count, closed=n - count, longest=longest)))
            if None not in when:
                break
        require(None not in when and tick > max(p["observe"]), "missing completion")
        m[arm] = margin
        m[arm + "_observe_ticks"] = min(abs(o - t) for o in p["observe"] for t in when)
        out.update(prefix(arm, dict(left=when[0], right=when[-1], complete=tick)))
    return out


def clock(p, t, r, m):
    n = 24
    y = [p["offset"] * i for i in range(n)]
    omega = [math.tau / (4.8 + 0.04 * i) for i in range(n)]

    def rhs(y):
        diff = [math.sin(b - a) for a, b in zip(y, y[1:])]
        return [o + 0.55 * (u - v) for o, u, v in zip(omega, diff + [0.0], [0.0] + diff)]

    rows = ordered(t["front"], "site")
    states = [y]
    for _ in range(max(1024, max(int(x[k]) for k in ("slow", "fast") for x in rows))):
        states.append(advance(states[-1], rhs, 1 / 64, r))
    out = {}
    for arm in ("slow", "fast"):
        cycle = [states[int(x[arm])][i] / math.tau for i, x in enumerate(rows)]
        m[arm] = min(abs(c - round(c)) for c in cycle)
        widths = [len(list(v)) for _, v in groupby(map(math.floor, cycle))]
        a = dict(
            count=len(widths),
            first=widths[0],
            last=widths[-1],
            interior=sum(widths[1:-1]),
            lag=states[1024][-1] - states[1024][0],
        )
        for hour in (8, 16):
            v = states[hour * 64]
            a[f"coherence{hour}"] = math.hypot(fsum(map(math.sin, v)), fsum(map(math.cos, v))) / n
        out.update(prefix(arm, a))
    return out


def heart(p, t, r, m):
    y = [p["F"], p["S"]] + [0.0] * 5

    def rhs(y):
        F, S = y[:2]
        factor = 1 + (F + S) / p["K"]
        bf, bs = rf * F / factor, rs * S / factor
        j, a, v = kf * F, ka * S, kv * S
        return bf - j, bs - a - v, j, a, v, bf, bs

    out = {}
    for x in ordered(t["recruitment"], "start"):
        rf, rs, kf, ka, kv = fields(x, "rf rs kf ka kv")
        start, end = fields(x, "start end", int)
        y = advance(y, rhs, end - start, (end - start) * 64 * r)
        if end in (5, 12):
            T, A, V = y[2:5]
            out.update(
                prefix(
                    f"t{end}",
                    dict(
                        zip("F S T A V BF BS".split(), y),
                        second=A + V,
                        total=T + A + V,
                        fraction=(A + V) / (T + A + V),
                    ),
                )
            )
    return dict(out, late=out["t12_total"] - out["t5_total"])


def airway(p, t, r, m):
    out = {}
    for arm in ("early", "late"):
        laws = [fields(x, "p q r", F) for x in ordered(t["offspring"], "generation") if x["arm"] == arm]
        C = D = [F(0), F(1)]
        for a, b, c in reversed(laws):
            require(min(a, b, c, 1 - a - b, 1 - c) >= 0, "invalid law")
            new = [F() for _ in range(2 * len(C) - 1)]
            new[0] = a
            for i, w in enumerate(D):
                new[i] += b * w
            # One denominator per generation keeps the inner convolution
            # integral. Reduce each exact Fraction once per coefficient.
            den = math.lcm(*(x.denominator for x in C))
            scaled = [x.numerator * (den // x.denominator) for x in C]
            square = [0] * len(new)
            for i, v in enumerate(scaled):
                for j, w in enumerate(scaled):
                    square[i + j] += v * w
            for i, w in enumerate(square):
                new[i] += (1 - a - b) * F(w, den * den)
            D = [c * v + (1 - c) * (D[i] if i < len(D) else 0) for i, v in enumerate(C)]
            C = new
        cyc, delay, term, splits = F(1), F(0), F(0), F(0)
        for a, b, c in laws:
            term += cyc * a
            splits += cyc * (1 - a - b)
            cyc, delay = 2 * cyc * (1 - a - b) + c * delay, b * cyc + (1 - c) * delay
        out.update(
            prefix(
                arm,
                dict(
                    extinct=C[0],
                    small=sum(C[1:8]),
                    tail=sum(C[8:]),
                    mean=sum(i * w for i, w in enumerate(C)),
                    second=sum(i * i * w for i, w in enumerate(C)),
                    cycling=cyc,
                    delayed=delay,
                    terminal=term,
                    splits=splits,
                ),
            )
        )
    return out


def exchange(p, t, r, m):
    xs, ys = [], []
    for x in ordered(t["pools"], "day"):
        day, cm, cf = fields(x, "day maternal fetal")
        xs.append(day * (1 / p["Vm"] + 1 / p["Vf"]))
        ys.append(-math.log((cm - cf) / (p["cm"] - p["cf"])))
    G = fsum(x * y for x, y in zip(xs, ys)) / fsum(x * x for x in xs)
    Vm, Vf, cm, cf, day = fields(p["query"], "Vm Vf cm cf day")
    rate = G * (1 / Vm + 1 / Vf)
    contrast = (cm - cf) * math.exp(-rate * day)
    total = Vm * cm + Vf * cf
    f = (total - Vm * contrast) / (Vm + Vf)
    return dict(
        flux_coeff=G,
        half_days=math.log(2) / rate,
        m_end=f + contrast,
        f_end=f,
        m_amount=Vm * (f + contrast),
        f_amount=Vf * f,
        transfer=Vf * (f - cf),
    )


def flows(p, t, r, m):
    out = {}
    for row in ordered(t["shunts"], "day"):
        Q, f, d, a, u, v, c, eh, eb, el = fields(row, "Q f d a u v c e_h e_b e_l", F)
        FO = f * Q
        RV = Q - FO
        DA = d * RV
        Pul = RV - DA
        LV = FO + Pul
        upper = a * LV
        desc = LV - upper + DA
        UV = u * desc
        lower = desc - UV
        DV = v * UV
        liver = UV - DV
        x = c * (DV + liver * (1 - eh)) / (Q - upper * (1 - eb) - lower * (1 - el))
        out.update(
            prefix(
                "d" + row["day"],
                dict(
                    FO=FO,
                    RV=RV,
                    DA=DA,
                    Pul=Pul,
                    LV=LV,
                    upper=upper,
                    desc=desc,
                    UV=UV,
                    UA=UV,
                    lower=lower,
                    DV=DV,
                    liver=liver,
                    combined=RV + LV,
                    x=x,
                    uptake=UV * (c - x),
                    hepatic=c * liver * eh,
                    brain=x * upper * eb,
                    other=x * lower * el,
                ),
            )
        )
    return out


def allocation(p, t, r, m):
    supply = {int(x["day"]): fields(x, "G Qm Qf delta") for x in t["supply"]}
    states = model.growth(supply, r)
    M = {d: x[1] + x[2] for d, x in states.items()}
    out = {}
    for d in (140, 210, 266):
        out.update(prefix(f"d{d}", dict(zip("XLFWA", states[d]), M=M[d])))
    gains = sorted((M[d] - M[d - 7], -d) for d in range(91, 281))
    gain, i = gains[-1]
    m["gain_gap"] = gain - gains[-2][0]
    return dict(out, gain=gain, end_day=-i, start_mass=M[-i - 7], end_mass=M[-i])


def chart(p, t, r, m):
    rows = ordered(t["who_efw"], "week_ga")
    out = dict(weeks=len(rows) - 2)
    for centile in (10, 50, 90):
        y = [int(x[f"p{centile}_g"]) for x in rows]
        errors = [F(abs(a + c - 2 * b), 2) for a, b, c in zip(y, y[1:], y[2:])]
        total = sum(errors)
        out[f"sum{centile}_g"] = total
        out[f"mae{centile}_g"] = total / len(errors)
        out[f"peak{centile}_ga"] = 15 + errors.index(max(errors))
    return dict(out, pooled_g=sum(out[f"sum{c}_g"] for c in (10, 50, 90)))


def median(cdf, m, key):
    m[key] = min(abs(v - 0.5) for v in cdf.values())
    return first((t, v >= 0.5) for t, v in cdf.items())


def labor(p, t, r, m):
    mass = {int(x["day"]): float(x["mass"]) for x in t["drive"]}
    onset, birth, B, S, L = model.delivery(mass, p["lag"], r)
    out = dict(
        onset_free=S,
        in_labor=L,
        median_onset=median(onset, m, "onset"),
        median_birth=median(birth, m, "birth"),
        window=birth[266] - birth[252],
    )
    for d in (252, 266, 280):
        out[f"onset{d}"] = onset[d]
        out[f"birth{d}"] = birth[d]
    return out


def reciprocal(p, t, r, m, gain=0.6):
    bits = [tetrad(parent, p["markers"], t["events"])[p[parent + "_slot"]][4] for parent in "mp"]
    marks = [model.imprint(p["imprints"][parent]) for parent in "mp"]
    T = model.polarity(p["cells"], [fields(x, "i j", int) for x in t["graph"]], r)[6][0]
    sync = model.villi(T, p["K"], r)[10][1]
    out = {}
    for arm, pair in (("ab", bits), ("ba", bits[::-1])):
        I, M, onset, birth, S, L, N = model.linked_arm(pair, marks, sync, p["flows"], p["lag"], r, gain)
        out.update(
            prefix(
                arm,
                dict(
                    m_bit=pair[0],
                    p_bit=pair[1],
                    dose=sum(pair),
                    m_mark=marks[0],
                    p_mark=marks[1],
                    T=T,
                    S_villi=sync,
                    I=I,
                    day210_mass_g_eq=M[210],
                    day266_mass_g_eq=M[266],
                    birth266=birth[266],
                    P=birth[280],
                    onset_free=S,
                    in_labor=L,
                    median_birth=median(birth, m, arm),
                    N=N,
                    mean=N / birth[280],
                ),
            )
        )
    return dict(out, delta_mean=out["ab_mean"] - out["ba_mean"])


SOLVERS = (
    inheritance,
    reset,
    calcium,
    spindle,
    cleavage,
    transcription,
    modifications,
    cis,
    contact,
    competition,
    clonal,
    trophoblast,
    gradient,
    layers,
    closure,
    clock,
    heart,
    airway,
    exchange,
    flows,
    allocation,
    chart,
    labor,
    reciprocal,
)


def solve(n, inputs, refinement=1, margins=None):
    values = SOLVERS[n - 1](*inputs, refinement, {} if margins is None else margins)
    require(all(math.isfinite(x) for x in values.values()), "nonfinite result")
    return {k: float(v) if isinstance(v, F) else v for k, v in values.items()}


def all_gold():
    return {
        f"ont_{n:02}": {"values": solve(n, load(n)), **(PARTITION if n == 19 else {})}
        for n in range(1, 25)
    }


if __name__ == "__main__":
    print(json.dumps(all_gold(), indent=2, allow_nan=False))
