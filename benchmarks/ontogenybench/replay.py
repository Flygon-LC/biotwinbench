"""Independent blind-packet solver. Only standard-library imports and public inputs.

Use direct enumeration, truncated distributions, transformed coordinates,
and separate implementations of the fixed-grid equations. Do not import the
builder, simulator, grader or reference answers here.
"""

from __future__ import annotations

import csv
import json
import math
from fractions import Fraction as F
from itertools import groupby, product
from math import fsum, prod


def read_packet(folder, task):
    p, t = {}, {}
    for path in task["data_files"]:
        file = folder / path
        if file.suffix == ".tsv":
            with file.open(encoding="utf8") as f:
                t[file.stem[3:]] = list(csv.DictReader(f, delimiter="\t"))
        else:
            p = json.loads(file.read_text())["parameters"]
    return p, t


def step(y, h, f):
    k = [(0.0,) * len(y)]
    for c in (0, 0.5, 0.5, 1):
        k.append(f(*(v + c * h * w for v, w in zip(y, k[-1]))))
    return tuple(v + h * fsum((a, 2 * b, 2 * c, d)) / 6 for v, a, b, c, d in zip(y, *k[1:]))


def H(v, k):
    return v**2 / (k**2 + v**2)


def add(out, label, **values):
    out.update({f"{label}_{k}": v for k, v in values.items()})


def sort(rows, key):
    return sorted(rows, key=lambda x: int(x[key]))


def trace(rows, events, par, slot, j):
    # Trace back through the event log for one locus, without constructing chromatids.
    for e in reversed(sort(events, "seq")):
        if par == e["parent"] and j >= int(e["cut"]):
            a, b = int(e["i"]), int(e["j"])
            slot = {a: b, b: a}.get(slot, slot)
    return int(rows[slot][j])


def tree(p, t):
    out = {}
    for arm in ("fixed", "shift"):
        birth = {"0": (0, F(1, 2)), "1": (0, F(1, 2))}
        divisions = {}
        arrested = {}
        for x in sorted(t["innovations"], key=lambda x: len(x["path"])):
            path = x["path"]
            if path not in birth:
                continue
            b, w = birth.pop(path)
            i = len(path) - 1
            if int(x["draw"]) < p["arrest"][i]:
                arrested[path] = w
            else:
                time = b + int(x["shared"]) + p["base"][i] + p[arm][i] * int(x["jitter"])
                divisions[path] = time
                birth[path + "0"] = (time, w * F(x["f"]))
                birth[path + "1"] = (time, w - w * F(x["f"]))
        leaves = [*arrested, *birth]
        a = sum(s.startswith("0") for s in leaves)
        disp = []
        for g in range(5):
            pairs = [
                (divisions[s + "0"] - divisions[s + "1"]) ** 2
                for s in map("".join, product("01", repeat=g))
                if s + "0" in divisions and s + "1" in divisions
            ]
            disp.append(math.sqrt(sum(pairs) / len(pairs)))
        add(
            out,
            arm,
            cycling=len(birth),
            arrested=len(arrested),
            splits=len(leaves) - 2,
            clone0=a,
            clone1=len(leaves) - a,
            cycling_volume=sum(w for b, w in birth.values()),
            arrested_volume=sum(arrested.values()),
            imbalance=abs(2 * a - len(leaves)) / len(leaves),
            rms2=disp[1],
            rms5=disp[4],
            cross_gen=next(i + 1 for i, v in enumerate(disp) if v >= p["threshold"]),
        )
    return out


def fit(p, t, shortcut=False):
    # The linear system diagonalizes on each constant-input interval. Its
    # RK4 amplification polynomial permits jumping directly to an observation.
    k, q = p["k"], p["q"]

    def decay(rate, steps):
        x = -rate / 16
        return (1 + x + x * x / 2 + x**3 / 6 + x**4 / 24) ** steps

    def response(u, n):
        K, Q = decay(k, n), decay(q, n)
        return u * (1 - K) / k, u * ((1 - Q) / q - (K - Q) / (q - k))

    def predict(theta, i):
        d, a, b, s = theta
        N, Z = response(a, i)
        n, z = response(b, max(0, i - s))
        return decay(d, i), N + n, Z + z

    def residual(theta):
        errors = []
        for row in t["rna"]:
            M, N, Z = predict(theta, int(row["tick"]))
            for key, value in (("nascent", N), ("total", M + Z)):
                if row[key]:
                    errors.append(((float(row[key]) - value / int(row["cells"])) / p["sd_" + key]) ** 2)
        return fsum(errors)

    grid = list(product(p["d"], p["a"], p["b"], p["s"]))
    winner = min(grid, key=residual)
    if shortcut:
        winner = (*winner[:2], 0, winner[3])
    out = dict(index=-1 if shortcut else grid.index(winner), residual=residual(winner))
    for i in range(p["queries"][-1] + 1):
        M, N, Z = predict(winner, i)
        if Z >= M:
            out["cross_tick"] = i
            break
    for label, tick in zip(("eight", "morula"), p["queries"]):
        M, N, Z = predict(winner, tick)
        add(out, label, M=M, N=N, Z=Z, total=M + Z, fraction=Z / (M + Z))
    return out


def clones(rows, escape):
    a, b, p = zip(*rows)
    X = sum(i * w for i, w in zip(a, p)) / sum(a)
    Y = sum(i * w for i, w in zip(b, p)) / sum(b)
    cov = sum(i * j * w * (1 - w) for i, j, w in rows) / (sum(a) * sum(b))
    probs = dict.fromkeys(["skew", "discordant", "below", "equal", "above"], F(0))
    for bits in product([0, 1], repeat=len(p)):
        prob = prod(w if bit else 1 - w for bit, w in zip(bits, p))
        x = F(sum(i * j for i, j in zip(a, bits)), sum(a))
        y = F(sum(i * j for i, j in zip(b, bits)), sum(b))
        probs["below" if x < 0.5 else "equal" if x == 0.5 else "above"] += prob
        if x >= 0.75:
            probs["skew"] += prob
        if (2 * x - 1) * (2 * y - 1) < 0:
            probs["discordant"] += prob
    return dict(probs, EX=X, EY=Y, EXY=X * Y + cov, cov=cov, reporter=1 - (1 - escape) * (1 - X))


def tips(laws):
    # Only eight low coefficients needed. Propagate moments by conditioning
    # on the first generation, including both independent daughter terms.
    C = D = [F(0), F(1)] + [F(0)] * 6
    ac = ad = bc = bd = F(1)
    for p, q, r in reversed(laws):
        b = 1 - p - q
        square = [sum(C[k] * C[i - k] for k in range(i + 1)) for i in range(8)]
        C, D = (
            [p * (i == 0) + q * D[i] + b * square[i] for i in range(8)],
            [r * x + (1 - r) * y for x, y in zip(C, D)],
        )
        bc, bd = q * bd + 2 * b * (bc + ac * ac), r * bc + (1 - r) * bd
        ac, ad = q * ad + 2 * b * ac, r * ac + (1 - r) * ad
    n, d, dead = F(1), F(0), F(0)
    for p, q, r in laws:
        dead += p * (n - d)
        n, d = n + (1 - 2 * p - q) * (n - d), q * (n - d) + (1 - r) * d
    assert ac == n
    return dict(
        extinct=C[0],
        small=sum(C[1:]),
        tail=1 - sum(C),
        mean=ac,
        second=bc,
        cycling=n - d,
        delayed=d,
        terminal=dead,
        splits=n + dead - 1,
    )


def transport(supply):
    # A day's integrated utilization follows from the free-pool change.
    z = -1.25 / 8
    decay = (1 + z + z * z / 2 + z**3 / 6 + z**4 / 24) ** 8
    x, f, a = 4.0, 6.0, 0.0
    result = {84: (x, 84.0, f, 0.0, a)}
    for d in range(84, 280):
        g, m, b, dc = supply[d]
        j = dc * g * m * b / (g * m + g * b + m * b)
        new = j / 1.25 + (x - j / 1.25) * decay
        f += 0.82 * (x + j - new) * (0.08 + 0.30 * ((d - 84) / 196) ** 2)
        x, a = new, a + j
        w = 0.18 * (4 + a - x)
        result[d + 1] = (x, 94 + a - w - x - f, f, w, a)
    return result


def completion(mass, delay):
    # Accumulate hazard without daily resets. Integrate onset first, then
    # delay the entire onset CDF in place of convolving probability masses.
    a, b, c, h = 0.08, 0.07, 0.04, 0.0
    onset, birth = {}, {}
    for d in range(224, 280):

        def rhs(x, y, z, w):
            return (
                (d - 224) / 560 + 0.04 * H(mass[d], 2700) - 0.13 * x,
                0.30 * (1 - y) * H(x, 0.62) - 0.09 * y,
                (1 - z) * (0.07 * H(z, 0.4) + 0.22 * H(y, 0.55)) - 0.16 * z,
                0.003 + H(z, 0.54) * H(x, 0.65) / 4,
            )

        for _ in range(8):
            a, b, c, h = step((a, b, c, h), 0.125, rhs)
        onset[d + 1] = -math.expm1(-h)
        birth[d + 1] = fsum(v * onset.get(d - i, 0.0) for i, v in enumerate(delay))
    return onset, birth


def midpoint(cdf):
    return min(t for t, v in cdf.items() if v >= 0.5)


def te(cells, edges):
    neighbors = [[] for _ in cells]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)

    def rhs(*y):
        return [
            0.9 * e - (0.9 * e + 0.3 + 0.32 * fsum(y[j] for j in neighbors[i])) * y[i]
            for i, (e, w) in enumerate(cells)
        ]

    y = [0.1] * len(cells)
    for tick in range(1, 193):
        y = step(y, 1 / 32, rhs)
        if tick % 96 == 0:
            yield fsum(w * H(v, 0.45) for v, (_, w) in zip(y, cells))


def villi(T, K):
    # Reconstruct cycling pool from the ledger, using live total as state.
    def rhs(live, s, v, d):
        c = live - s - v
        return (0.35 * c * (1 - live / K) - 0.04 * s, 0.16 * c - 0.04 * s, 0.09 * c, 0.04 * s)

    y = (T, 0.0, 0.0, 0.0)
    for i in range(160):
        y = step(y, 1 / 16, rhs)
        if i in (79, 159):
            live, s, v, d = y
            yield dict(C=live - s - v, S=s, V=v, D=d, B=live + d - T, live=live, area_index=s / 10)


def capstone(p, t, swap_mark=False, swap_capacity=False):
    bits = [trace(p["markers"], t["events"], a, p[a + "_slot"], 4) for a in "mp"]
    marks = []
    for a in "mp":
        m, l, r, keep, o = map(F, p["imprints"][a])
        written = 1 - (1 - m * (1 - l) ** 5) * (1 - r) ** 4
        marks.append(float(written * ((1 - o) * (1 + keep) / 2) ** 5))
    edges = [(int(x["i"]), int(x["j"])) for x in t["graph"]]
    T = list(te(p["cells"], edges))[-1]
    S = list(villi(T, p["K"]))[-1]["S"]
    out = {}
    for arm, pair in (("ab", bits), ("ba", bits[::-1])):
        access = [1 - 0.95 / (1 + 4 * x * x) for x in marks]
        capacities = [0.7 + 0.6 * b for b in pair]
        if swap_mark:
            access.reverse()
        if swap_capacity:
            capacities.reverse()
        I = fsum(x * y for x, y in zip(access, capacities))
        g = S * (0.055 + 0.045 * I)
        pools = transport(
            {d: (g * (0.09 + 1.15 * ((d - 84) / 196) ** 2), *p["flows"]) for d in range(84, 280)}
        )
        mass = {d: y[1] + y[2] for d, y in pools.items()}
        onset, birth = completion(mass, p["lag"])
        P = birth[280]
        N = fsum(mass[d] * (v - birth.get(d - 1, 0.0)) for d, v in birth.items())
        add(
            out,
            arm,
            m_bit=pair[0],
            p_bit=pair[1],
            dose=sum(bits),
            m_mark=marks[0],
            p_mark=marks[1],
            T=T,
            S_villi=S,
            I=I,
            day210_mass_g_eq=mass[210],
            day266_mass_g_eq=mass[266],
            birth266=birth[266],
            P=P,
            onset_free=1 - onset[280],
            in_labor=onset[280] - P,
            median_birth=midpoint(birth),
            N=N,
            mean=N / P,
        )
    return dict(out, delta_mean=out["ab_mean"] - out["ba_mean"])


def duration(p, t):
    onset, birth = completion({int(x["day"]): float(x["mass"]) for x in t["drive"]}, p["lag"])
    out = dict(
        onset_free=1 - onset[280],
        in_labor=onset[280] - birth[280],
        median_onset=midpoint(onset),
        median_birth=midpoint(birth),
        window=birth[266] - birth[252],
    )
    for d in (252, 266, 280):
        out[f"onset{d}"] = onset[d]
        out[f"birth{d}"] = birth[d]
    return out


def independent(n, p, t):
    out = {}
    if n == 5:
        return tree(p, t)
    if n == 6:
        return fit(p, t)
    if n == 11:
        return clones([(int(x["a"]), int(x["b"]), F(x["p"])) for x in t["clones"]], F(p["escape"]))
    if n == 18:
        for arm in ("early", "late"):
            laws = [
                tuple(F(x[k]) for k in "pqr")
                for x in sort(t["offspring"], "generation")
                if x["arm"] == arm
            ]
            add(out, arm, **tips(laws))
        return out
    if n == 23:
        return duration(p, t)
    if n == 24:
        return capstone(p, t)
    return other_tasks(n, p, t)


def solve(n, inputs):
    return {k: float(x) if isinstance(x, F) else x for k, x in independent(n, *inputs).items()}


def field(history, gain, dt=1 / 32, dx=1):
    # Edge differences telescope. Use a separate flux divergence stencil,
    # with inward flux from the exterior fixed to zero at either boundary.
    n = len(history[0])

    def divergence(x):
        edges = [0.0, *(b - a for a, b in zip(x, x[1:])), 0.0]
        return [(b - a) / dx**2 for a, b in zip(edges, edges[1:])]

    def rhs(*y):
        a, b = y[:n], y[n : n * 2]
        p = [s + gain * H(x, 0.35) / (1 + z) for s, x, z in zip(source, a, b)]
        da = [v / 4 + q - 0.45 * x for v, q, x in zip(divergence(a), p, a)]
        db = [1.4 * v + 0.35 * H(x, 0.4) - 0.24 * z for v, x, z in zip(divergence(b), a, b)]
        return (*da, *db, *a, fsum(p), 0.45 * fsum(a))

    y = (0.0,) * (3 * n + 2)
    snapshots = []
    for source in history:
        for _ in range(round(8 / dt)):
            y = step(y, dt, rhs)
        snapshots.append(y[n * 2 : -2])
    return y[:n], y[n : 2 * n], snapshots, y[-2], y[-1]


def oscillators(offset, times):
    y = [offset * i for i in range(24)]
    phases = {}
    sample = []

    def rhs(*v):
        return [
            math.tau / (4.8 + 0.04 * i)
            + 0.55 * fsum(math.sin(v[j] - a) for j in (i - 1, i + 1) if 0 <= j < 24)
            for i, a in enumerate(v)
        ]

    for tick in range(1, max(1024, max(times)) + 1):
        y = step(y, 1 / 64, rhs)
        if tick in times:
            sample.append(int(y[times.index(tick)] // math.tau))
        if tick in (512, 1024):
            phases["coherence" + str(tick // 64)] = (
                abs(sum(complex(math.cos(a), math.sin(a)) for a in y)) / 24
            )
        if tick == 1024:
            phases["lag"] = y[23] - y[0]
    widths = [len(list(g)) for _, g in groupby(sample)]
    return widths, phases


def interpolated(rows):
    out = {"weeks": len(rows) - 2}
    for c in (10, 50, 90):
        # Residual of the interpolating line, keyed by actual chart week.
        data = {int(x["week_ga"]): int(x[f"p{c}_g"]) for x in rows}
        err = {w: abs(F(data[w + 1] + data[w - 1], 2) - data[w]) for w in range(min(data) + 1, max(data))}
        out[f"sum{c}_g"] = sum(err.values())
        out[f"mae{c}_g"] = sum(err.values()) / len(err)
        out[f"peak{c}_ga"] = min(k for k, v in err.items() if v == max(err.values()))
    return dict(out, pooled_g=sum(v for k, v in out.items() if k.startswith("sum")))


def zipper(p, t):
    data = sort(t["folds"], "site")
    out = {}
    for arm in ("central", "shifted"):
        g = [float(x["gap"]) for x in data]
        g[p[arm]] = 0.0
        closed = {p[arm]: 0}
        counts = [0] * 48

        def rhs(*x):
            dy = [0.0] * 48
            for i, k, b, forcing in active:
                dy[i] = (
                    forcing - (k + b) * x[i] + 0.12 * (x[max(i - 1, 0)] + x[min(i + 1, 47)] - 2 * x[i])
                )
            return dy

        for tick in range(1, p["stop"] + 1):
            active = []
            for i, row in enumerate(data):
                if i in closed:
                    continue
                k = float(row["stiffness"])
                b = float(row["bend"]) + 0.4 * len({i - 1, i + 1} & closed.keys())
                active.append((i, k, b, k * float(row["preferred"])))
            g = list(step(g, 1 / 64, rhs))
            hits = {i for i, *_ in active if g[i] <= p["delta"] and (i + 1 in closed or i - 1 in closed)}
            counts = [v + 1 if i in hits else 0 for i, v in enumerate(counts)]
            for i, v in enumerate(counts):
                if v >= p["persistence"]:
                    closed[i] = tick
                    g[i] = 0.0
            if tick in p["observe"]:
                borders = [-1, *sorted(closed), 48]
                add(
                    out,
                    f"{arm}_{tick}",
                    open=48 - len(closed),
                    closed=len(closed),
                    longest=max(b - a - 1 for a, b in zip(borders, borders[1:])),
                )
            if len(closed) == 48:
                break
        add(out, arm, left=closed[0], right=closed[47], complete=max(closed.values()))
    return out


def other_tasks(n, p, t):
    out = {}
    if n == 1:
        for a in "mp":
            rows = [r["ancestry"] for r in sort(t["markers"], "slot") if r["parent"] == a]
            slot = p[a + "_slot"]
            bits = []
            for j in range(6):
                products = [trace(rows, t["exchanges"], a, s, j) for s in range(4)]
                bits.append(products[slot])
                out[f"{a}_bit{j}"] = bits[-1]
                if a == "m":
                    out[f"pb2_{j}"] = products[slot ^ 1]
                    out[f"pb1_{j}"] = products[slot ^ 2] + products[slot ^ 3]
                else:
                    for i in set(range(4)) - {slot}:
                        out[f"sperm{i}_{j}"] = products[i]
            out[a + "_code"] = int("".join(map(str, bits)), 2)
            out[a + "_switches"] = len(list(groupby(bits))) - 1
        out["dose"] = out["m_bit4"] + out["p_bit4"]
    elif n == 2:
        initials = {r["track"]: F(r["initial"]) for r in t["germline"]}
        for row in t["germline"]:
            a = row["track"]
            m = initials[a]
            alt = initials[("p" if a.startswith("m") else "m") + a[1:]]
            k = (1 - F(row["loss"])) ** 5
            z = (1 - F(row["write"])) ** 4
            add(
                out,
                a,
                nadir=m * k,
                final=1 - (1 - m * k) * z,
                erased=m * (1 - k),
                written=(1 - m * k) * (1 - z),
                swapped=1 - (1 - alt * k) * z,
                delta=(m - alt) * k * z,
            )
    elif n == 3:
        y = (0.05, 0.8, 0.0, 0.0)
        peak = 0.0
        for pulse in sort(t["drive"], "start_tick"):
            rate = 0.02 + 3 * float(pulse["u"])

            def rhs(c, a, h, u):
                pump = 2 * a * c / (c + 0.2)
                use = 0.35 * pump + 0.1 * a
                return (rate * (1 - c) - pump, 0.8 * (1 - a) * (1 + H(c, 0.3)) - use, H(c, 0.35), use)

            for i in range(int(pulse["start_tick"]) + 1, int(pulse["end_tick"]) + 1):
                y = step(y, 1 / 128, rhs)
                peak = max(peak, y[0])
                if y[2] >= 0.4:
                    out.setdefault("activation_tick", i)
                if i in (128, 256):
                    out[f"C_h{i // 128}"] = y[0]
        out.update(C=y[0], E=1 - y[0], A=y[1], use=y[3], regeneration=y[1] + y[3] - 0.8, peak=peak)
    elif n == 4:
        rows = sort(t["tracks"], "tick")
        intact = set()
        for row in rows:
            i = int(row["tick"])
            x = {k: float(v) for k, v in row.items()}
            if (
                min(x["me"], x["pe"]) > p["envelope"]
                and sum((x["m" + k] - x["p" + k]) ** 2 for k in "xyz")
                <= (x["mr"] + x["pr"] + p["gap"]) ** 2
            ):
                intact.add(i)
            for a in "mp":
                if x[a + "e"] <= p["envelope"]:
                    out.setdefault(a + "_breakdown", i)
                if x[a + "s"] >= p["replication"]:
                    out.setdefault(a + "_replicated", i)
        app = min(i for i in intact if i + 1 in intact)
        joint = max(out.values())
        out.update(
            activation=p["activation"],
            cleavage=p["cleavage"],
            pre_S=46,
            post_S=92,
            apposition=app,
            joint=joint,
            delay=joint - app,
        )
        for a in "mp":
            for d in "ABX":
                out[a + "_" + d] = sum(row.count(d) for row in p["routing"][a])
    elif n == 7:
        for row in t["marks"]:
            initial, o, keep = [F(row[k]) for k in ("initial", "oxidation", "maintenance")]
            q = (1 - o) * (1 + keep) / 2
            for i in (2, 5):
                m = initial * q**i
                h = sum(initial * q**j * o / 2 ** (i - j) for j in range(i))
                add(
                    out,
                    row["track"] + f"_{i}",
                    m=m,
                    h=h,
                    u=1 - m - h,
                    combined=m + h,
                    oxidation=o * initial * (1 - q**i) / (1 - q),
                )
        out["delta"] = out["p_icr_5_m"] - out["m_icr_5_m"]
    elif n == 8:
        for row in t["pairs"]:
            key = row["pair"]
            for arm, src in (("ab", "mp"), ("ba", "pm")):
                v = {}
                for a, b in zip("mp", src):
                    c = 0.7 + 0.6 * int(row[b + "_bit"])
                    v["R_" + a] = 0.95 * c / (1 + 4 * float(row[a + "_mark"]) ** 2)
                    v["I_" + a] = c - v["R_" + a]
                I = v["I_m"] + v["I_p"]
                add(out, key + "_" + arm, **v, I_total=I, paternal_share=v["I_p"] / I)
            out[key + "_delta_I"] = out[key + "_ab_I_total"] - out[key + "_ba_I_total"]
    elif n == 9:
        cells = [(float(x["exposure"]), float(x["weight"])) for x in sort(t["cells"], "node")]
        total = fsum(w for e, w in cells)
        for a in ("base", "rewired"):
            edges = [(int(x["i"]), int(x["j"])) for x in t["edges"] if x["arm"] == a]
            for d, z in zip((3, 6), te(cells, edges)):
                add(out, f"{a}_{d}", TE=z, ICM=total - z, fraction=z / total)
        out["delta"] = out["base_6_fraction"] - out["rewired_6_fraction"]
    elif n == 10:
        for a in ("early", "late"):
            y = (0.0, 0.0, 0.05, 0.1)
            for x in sort(t["history"], "start"):

                def rhs(e, b, f, r):
                    u = 1 - e - b
                    return (
                        0.35 * u * (1 - r),
                        0.45 * u * r,
                        float(x[a]) - 0.6 * f + 0.4 * e,
                        0.8 * (H(f, 0.35) - r),
                    )

                d = int(x["end"])
                for _ in range(32 * (d - int(x["start"]))):
                    y = step(y, 1 / 32, rhs)
                e, b, _, r = y
                if d in (4, 12):
                    add(out, f"{a}_{d}", U=1 - e - b, E=e, B=b, R=r)
            add(out, a, committed=e + b, share=e / (e + b))
        out["delta"] = out["early_share"] - out["late_share"]
    elif n == 12:
        for d, y in zip((5, 10), villi(p["T"], p["K"])):
            add(out, f"t{d}", **y)
    elif n == 13:
        s = {int(x["site"]): float(x["rate"]) for x in t["source"]}
        for label, g in (("relay", p["gain"]), ("passive", 0)):
            A, B, E, P, D = field([[s.get(i, 0) for i in range(32)]] * 4, g)
            moment = fsum(i * a for i, a in enumerate(A))
            add(
                out,
                label,
                front=max(i for i, v in enumerate(A) if v >= 0.5),
                sum_A=fsum(A),
                sum_B=fsum(B),
                E_site8=E[-1][8],
                E_site16=E[-1][16],
                exposure_t8=fsum(E[0]),
                exposure_t16=fsum(E[1]),
                centroid=moment / fsum(A),
                moment=moment,
                P=P,
                D=D,
            )
    elif n == 14:
        E = field([[s, s] + [0.0] * 30 for s in p["source"]], p["gain"])[2]
        delta = [[v - u for v, u in zip(post, pre)] for pre, post in zip([(0.0,) * 32] + E, E)]
        for label, windows in (
            ("original", delta),
            ("swapped", [delta[0], delta[3], delta[2], delta[1]]),
        ):
            y = [w * (p["mass"] - p["reserve"]) for w in p["weights"]]
            endo = meso = moment = 0.0
            for j, e in enumerate(windows):
                carried = [0.0] * 32
                for x in t["migration"]:
                    if int(x["window"]) == j:
                        carried[int(x["j"])] += y[int(x["i"])] * float(x["weight"])
                for i, w in enumerate(carried):
                    z = w * p["gates"][j] * H(e[i], 2)
                    m = z * 25 / (25 + e[i] ** 2)
                    meso += m
                    moment += i * m
                    endo += z - m
                    y[i] = w - z
            add(
                out,
                label,
                ectoderm=fsum(y),
                mesoderm=meso,
                endoderm=endo,
                reserve=p["reserve"],
                moment=moment,
                centroid=moment / meso,
            )
        out["delta"] = out["original_mesoderm"] - out["swapped_mesoderm"]
    elif n == 15:
        return zipper(p, t)
    elif n == 16:
        for a in ("slow", "fast"):
            widths, coh = oscillators(p["offset"], [int(x[a]) for x in sort(t["front"], "site")])
            add(
                out,
                a,
                count=len(widths),
                first=widths[0],
                last=widths[-1],
                interior=24 - widths[0] - widths[-1],
                **coh,
            )
    elif n == 17:
        y = (p["F"], p["S"], 0.0, 0.0, 0.0)
        for row in sort(t["recruitment"], "start"):

            def rhs(f, s, *rest):
                rf, rs, kf, ka, kv = [float(row[k]) for k in ("rf", "rs", "kf", "ka", "kv")]
                den = p["K"] / (p["K"] + s + f)
                return f * (rf * den - kf), s * (rs * den - ka - kv), f * kf, s * ka, s * kv

            d = int(row["end"])
            for _ in range((d - int(row["start"])) * 64):
                y = step(y, 1 / 64, rhs)
            f, s, j, a, v = y
            if d in (5, 12):
                add(
                    out,
                    f"t{d}",
                    F=f,
                    S=s,
                    T=j,
                    A=a,
                    V=v,
                    BF=f + j - p["F"],
                    BS=s + a + v - p["S"],
                    second=a + v,
                    total=j + a + v,
                    fraction=(a + v) / (j + a + v),
                )
        out["late"] = out["t12_total"] - out["t5_total"]
    elif n == 19:
        fitted = []
        for x in t["pools"]:
            d = int(x["day"])
            G = (
                math.log((p["cm"] - p["cf"]) / (float(x["maternal"]) - float(x["fetal"])))
                / d
                / (1 / p["Vm"] + 1 / p["Vf"])
            )
            fitted.append((G, d * d))
        G = fsum(v * w for v, w in fitted) / sum(w for v, w in fitted)
        q = p["query"]
        vol = q["Vm"] * q["Vf"] / (q["Vm"] + q["Vf"])
        transfer = (q["cm"] - q["cf"]) * vol * -math.expm1(-G * q["day"] / vol)
        out.update(flux_coeff=G, transfer=transfer, half_days=vol * math.log(2) / G)
        for a, sign in (("m", -1), ("f", 1)):
            amount = q["c" + a] * q["V" + a] + sign * transfer
            add(out, a, amount=amount, end=amount / q["V" + a])
    elif n == 20:
        for row in t["shunts"]:
            Q, f, d, a, u, v, c, h, b, l = (F(row[k]) for k in "Q f d a u v c e_h e_b e_l".split())
            R = Q * (1 - f)
            L = Q - R * d
            U = L * a
            V = (Q - U) * u
            lower = Q - U - V
            liver = (1 - v) * V
            x = c * (V - h * liver) / (V + b * U + l * lower)
            add(
                out,
                "d" + row["day"],
                FO=Q - R,
                RV=R,
                DA=R * d,
                Pul=R * (1 - d),
                LV=L,
                combined=L + R,
                upper=U,
                desc=Q - U,
                UV=V,
                UA=V,
                lower=lower,
                DV=V - liver,
                liver=liver,
                x=x,
                uptake=(c - x) * V,
                hepatic=h * liver * c,
                brain=x * b * U,
                other=x * l * lower,
            )
    elif n == 21:
        y = transport(
            {
                int(row["day"]): tuple(float(row[k]) for k in ("G", "Qm", "Qf", "delta"))
                for row in t["supply"]
            }
        )
        M = {d: sum(z[1:3]) for d, z in y.items()}
        for d in (140, 210, 266):
            add(out, f"d{d}", **dict(zip("XLFWA", y[d])), M=M[d])
        win = max(range(91, 281), key=lambda d: M[d] - M[d - 7])
        out.update(end_day=win, start_mass=M[win - 7], end_mass=M[win], gain=M[win] - M[win - 7])
    elif n == 22:
        return interpolated(t["who_efw"])
    else:
        raise ValueError(n)
    return out


# Interpretations are written independently of the example submissions.
LIMITS = [
    "Ancestry switches track the synthetic exchanges while centromere identity determines the routed sisters.",
    "Erasure leaves a residual that modulates subsequent writing under this model.",
    "The model couples ATP costs to calcium return and integrates the activation signal separately.",
    "The synthetic capture rule requires envelope loss and replication of both sets before division.",
    "The synthetic sister comparison drops pairs with arrest but counts their surviving volume.",
    "The synthetic nascent assay constrains input separately from the decay of inherited transcripts.",
    "Under the model, oxidation precedes maintenance, leaving two distinct modified fractions.",
    "Capacity follows the bit but the imprint stays with its parent under the reporter model.",
    "In this model contact structure changes inhibition at fixed exposure and cell weights.",
    "In the model, feedback history influences the fate split among committed cells.",
    "The model links founder descendants across tissues, inducing covariance in the two fractions.",
    "The fusion flux stays within live mass while shedding crosses the model boundary.",
    "Diffusion cancels between adjacent cells. The relay contributes a separate source in this model.",
    "This model tracks migration of uncommitted mass only and protects the germline reserve.",
    "Under the model the neighbor mask changes only after the persistence requirement is satisfied.",
    "Front timing changes which phase bins are read but leaves model coupling unchanged.",
    "The model counts proliferation as new tissue and recruitment as an internal transfer.",
    "The model includes delayed tips in the active count. Each split adds one tip overall.",
    "Common scaling of D and L cancels from G. The contrast in the model identifies the quotient times area.",
    "The mixing model balances net oxygen supply with extraction across all three sinks.",
    "Model expenditure accounts for substrate that enters neither reserve nor structure.",
    "The aggregate centile interpolation errors cannot measure growth in an individual.",
    "A delay shifts mass past the horizon even after onset in this model.",
    "Dose and trophoblast pools stay fixed under phase exchange. Censoring in this model conditions the mean on observed births.",
]


def packet_answers(folder):
    answers = {}
    packet = json.loads((folder / "blind_tasks.json").read_text(encoding="utf8"))
    for task in packet["tasks"]:
        n = int(task["id"][-2:])
        p, t = read_packet(folder, task)
        values = solve(n, (p, {k: v[::-1] for k, v in t.items()}))
        scope = "mathematical-model-property"
        if "synthetic observations or sampled histories" in task["prompt"]:
            scope = "synthetic-benchmark-data"
        if "published aggregate human" in task["prompt"]:
            scope = "human-observational-cohort"
        answer = dict(values=values, claim_scope=scope, rationale=LIMITS[n - 1])
        if n == 19:
            answer.update(identifiable_params=["t_half", "G"], non_identifiable_params=["A", "L", "D"])
        answers[task["id"]] = answer
    return answers


if __name__ == "__main__":
    from pathlib import Path

    print(json.dumps(packet_answers(Path.cwd()), allow_nan=False))
