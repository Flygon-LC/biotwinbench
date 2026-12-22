"""Compile submitted-operand checks. Numeric tolerances are frozen before calibration."""

import math

from compute_gold import INTEGRATED

DEFAULTS = {
    2: 1e-10,
    3: 1e-6,
    6: 1e-5,
    7: 1e-10,
    9: 2e-7,
    10: 1e-7,
    11: 1e-10,
    12: 1e-6,
    13: 2e-5,
    14: 2e-6,
    18: 1e-10,
    21: 1e-5,
    24: 1e-5,
}


def tolerances(n, values):
    default = DEFAULTS.get(n, 1e-8)
    tol = {}
    for key, value in values.items():
        if isinstance(value, int) or (n == 22 and not key.startswith("mae")):
            tol[key] = 0
        elif n == 5 and "_rms" not in key:
            tol[key] = 1e-10
        elif n == 6 and key != "residual":
            tol[key] = 1e-8
        elif n == 13 and key.startswith("passive_E"):
            tol[key] = 1e-10
        elif n == 24 and not key.endswith(("mass_g_eq", "_N", "_mean")):
            tol[key] = 1e-6
    return default, tol


def invariants(n, p, t, values):
    default, tols = tolerances(n, values)
    inv = []

    def tol(key):
        return tols.get(key, default)

    def error(keys, propagated):
        largest = max(map(tol, keys))
        if not largest:
            return 0
        return max(10 * largest, 1.01 * propagated, 1e-6 if n in INTEGRATED else 0)

    def add(name, kind, **kw):
        inv.append(dict(name=name, kind=kind, **kw))

    def bound(key, hi=1, lo=0):
        add("bound_" + key, "bounded_range", key=key, min=lo, max=hi)

    def order(a, b, strict=False):
        add(a + "_before_" + b, "ordering", less_key=a, greater_key=b, strict=strict)

    def total(name, keys, target=1):
        add(name, "sum_equals", keys=keys, target=target, tol=error(keys, sum(map(tol, keys))))

    def linear(name, terms, target=0):
        keys = [k for k, v in terms]
        add(
            name,
            "linear_identity",
            terms=terms,
            target=target,
            tol=error(keys, sum(abs(v) * tol(k) for k, v in terms)),
        )

    def balance(name, positive, negative, target=0):
        linear(name, [(k, 1) for k in positive] + [(k, -1) for k in negative], target)

    def ratio(num, den, key):
        # Worst residual over independent operand errors, including denominator movement.
        assert values[den] > tol(den)
        residual = (tol(num) + abs(values[key]) * tol(den)) / (values[den] - tol(den)) + tol(key)
        add(
            "ratio_" + key,
            "ratio_identity",
            num_key=num,
            den_key=den,
            result_key=key,
            tol=error([num, den, key], residual),
        )

    def delta(key, a, b):
        balance("derive_" + key, [a], [b, key])

    def same(a, b):
        balance("equal_" + a, [a], [b])

    add(
        "nonnegative",
        "non_negative",
        keys=[k for k in values if "delta" not in k and k not in ("cov", "equal") and not k.endswith("_lag")],
        tol=0,
    )
    if n == 1:
        for j in range(6):
            total(f"maternal_{j}", [f"m_bit{j}", f"pb2_{j}", f"pb1_{j}"], 2)
            total(
                f"paternal_{j}",
                [f"p_bit{j}"] + [f"sperm{i}_{j}" for i in range(4) if i != p["p_slot"]],
                2,
            )
        for a in "mp":
            linear(
                a + "_encoding", [(f"{a}_bit{i}", 2 ** (5 - i)) for i in range(6)] + [(a + "_code", -1)]
            )
        balance("dose", ["m_bit4", "p_bit4"], ["dose"])
    if n == 2:
        for x in t["germline"]:
            a = x["track"] + "_"
            for k in ["nadir", "final", "swapped", "erased", "written"]:
                bound(a + k)
            total(a + "loss", [a + "nadir", a + "erased"], float(x["initial"]))
            balance(a + "write", [a + "final"], [a + "written", a + "nadir"])
            delta(a + "delta", a + "final", a + "swapped")
    if n == 3:
        total("calcium", ["E", "C"])
        balance("energy", ["A", "use"], ["regeneration"], 0.8)
        bound("activation_tick", 512, 1)
        bound("A")
        bound("peak")
        for k in ("C", "C_h1", "C_h2"):
            order(k, "peak")
    if n == 4:
        order("activation", "apposition", True)
        order("apposition", "joint", True)
        order("joint", "cleavage", True)
        delta("delay", "joint", "apposition")
        linear("replication", [("pre_S", 2), ("post_S", -1)])
        for par in "mp":
            total(par + "_copies", [par + "_" + k for k in "ABX"], 46)
            for key in ("replicated", "breakdown"):
                order(par + "_" + key, "joint")
    if n == 5:
        for a in ("fixed_", "shift_"):
            leaves = [a + "cycling", a + "arrested"]
            balance(a + "splits_balance", leaves, [a + "splits"], 2)
            balance(a + "clones", leaves, [a + "clone0", a + "clone1"])
            total(a + "volume", [k + "_volume" for k in leaves])
            bound(a + "imbalance")
            bound(a + "cross_gen", 5, 1)
    if n == 6:
        for a in ("eight_", "morula_"):
            balance(a + "mature", [a + "M", a + "Z"], [a + "total"])
            ratio(a + "Z", a + "total", a + "fraction")
            bound(a + "fraction")
    if n == 7:
        for x in t["marks"]:
            for cycle in (2, 5):
                a = f"{x['track']}_{cycle}_"
                total(a + "simplex", [a + k for k in "mhu"])
                balance(a + "combined", [a + "m", a + "h"], [a + "combined"])
                for k in ("m", "h", "u", "combined"):
                    bound(a + k)
        delta("delta", "p_icr_5_m", "m_icr_5_m")
    if n == 8:
        for x in t["pairs"]:
            b = x["pair"] + "_"
            for arm, parents in (("ab", "mp"), ("ba", "pm")):
                a = b + arm + "_"
                for par, src in zip("mp", parents):
                    total(
                        a + par + "_capacity",
                        [a + "I_" + par, a + "R_" + par],
                        0.7 + 0.6 * int(x[src + "_bit"]),
                    )
                balance(a + "I", [a + "I_m", a + "I_p"], [a + "I_total"])
                ratio(a + "I_p", a + "I_total", a + "paternal_share")
                bound(a + "paternal_share")
            delta(b + "delta_I", b + "ab_I_total", b + "ba_I_total")
    if n == 9:
        weight = math.fsum(float(x["weight"]) for x in t["cells"])
        for arm in ("base", "rewired"):
            for time in (3, 6):
                a = f"{arm}_{time}_"
                total(a + "pools", [a + "TE", a + "ICM"], weight)
                linear(a + "share", [(a + "TE", 1), (a + "fraction", -weight)])
                bound(a + "fraction")
        delta("delta", "base_6_fraction", "rewired_6_fraction")
    if n == 10:
        for a in ("early_", "late_"):
            for b in ("4_", "12_"):
                total(a + b + "budget", [a + b + k for k in "UEB"])
                bound(a + b + "R")
            for k in "EB":
                order(a + "4_" + k, a + "12_" + k)
            balance(a + "sum", [a + "12_E", a + "12_B"], [a + "committed"])
            ratio(a + "12_E", a + "committed", a + "share")
            bound(a + "share")
        delta("delta", "early_share", "late_share")
    if n == 11:
        total("partition", ["below", "equal", "above"])
        for key in values:
            if key == "cov":
                bound(key, 0.25, -0.25)
            elif key == "equal":
                # Odd tissue totals force an exact zero. Allow the stated rounding error.
                bound(key, lo=-tol(key))
            else:
                bound(key)
        e = float(p["escape"])
        linear("escape", [("reporter", 1), ("EX", e - 1)], e)
    if n == 12:
        for a in ("t5_", "t10_"):
            balance(a + "pool", [a + k for k in "CSV"], [a + "live"])
            balance(a + "ledger", [a + "live", a + "D"], [a + "B"], p["T"])
            bound(a + "live", p["K"])
            linear(a + "area", [(a + "area_index", 10), (a + "S", -1)])
        for k in "DB":
            order("t5_" + k, "t10_" + k)
    if n in (13, 14):
        for a in ("relay_", "passive_") if n == 13 else ("original_", "swapped_"):
            if n == 13:
                balance(a + "budget", [a + "sum_A", a + "D"], [a + "P"])
                bound(a + "front", 31)
                order(a + "exposure_t8", a + "exposure_t16")
            else:
                total(
                    a + "budget",
                    [a + k for k in ("ectoderm", "mesoderm", "endoderm", "reserve")],
                    p["mass"],
                )
            ratio(a + "moment", a + ("sum_A" if n == 13 else "mesoderm"), a + "centroid")
            bound(a + "centroid", 31)
        if n == 14:
            delta("delta", "original_mesoderm", "swapped_mesoderm")
    if n == 15:
        for arm in ("central", "shifted"):
            for tick in p["observe"]:
                a = f"{arm}_{tick}_"
                total(a + "sites", [a + "open", a + "closed"], 48)
                order(a + "longest", a + "open")
            for end in ("_left", "_right"):
                order(arm + end, arm + "_complete")
    if n == 16:
        for a in ("slow_", "fast_"):
            total(a + "widths", [a + k for k in ("first", "last", "interior")], 24)
            bound(a + "count", 24, 1)
            for k in ("coherence8", "coherence16"):
                bound(a + k)
        for k in ("lag", "coherence8", "coherence16"):
            same("slow_" + k, "fast_" + k)
    if n == 17:
        for a in ("t5_", "t12_"):
            balance(a + "field1", [a + "F", a + "T"], [a + "BF"], p["F"])
            balance(a + "field2", [a + "S", a + "A", a + "V"], [a + "BS"], p["S"])
            balance(a + "partial", [a + "A", a + "V"], [a + "second"])
            balance(a + "incorporated", [a + "T", a + "second"], [a + "total"])
            ratio(a + "second", a + "total", a + "fraction")
            bound(a + "fraction")
        delta("late", "t12_total", "t5_total")
    if n == 18:
        for a in ("early_", "late_"):
            keys = [a + k for k in ("extinct", "small", "tail")]
            total(a + "probability", keys)
            for k in keys:
                bound(k)
            balance(a + "active", [a + "cycling", a + "delayed"], [a + "mean"])
            balance(a + "tips", [a + "mean", a + "terminal"], [a + "splits"], 1)
    if n == 19:
        q = p["query"]
        amounts = []
        for k in "mf":
            v = q["V" + k]
            linear(k + "_units", [(k + "_end", v), (k + "_amount", -1)])
            amounts.append(v * q["c" + k])
        total("solute", ["m_amount", "f_amount"], sum(amounts))
        total("loss", ["m_amount", "transfer"], amounts[0])
        balance("gain", ["f_amount"], ["transfer"], amounts[1])
        bound("half_days", 1e12, 1e-12)
    if n == 20:
        for row in t["shunts"]:
            a = "d" + row["day"] + "_"
            Q = float(row["Q"])
            for label, lhs, rhs in [
                ("RV", "DA Pul", "RV"),
                ("LV", "FO Pul", "LV"),
                ("arch", "desc upper", "LV DA"),
                ("lower", "UV lower", "desc"),
                ("liver", "DV liver", "UV"),
                ("pump", "RV LV", "combined"),
                ("oxygen", "hepatic brain other", "uptake"),
            ]:
                balance(a + label, [a + k for k in lhs.split()], [a + k for k in rhs.split()])
            total(a + "right", [a + "RV", a + "FO"], Q)
            total(a + "systemic", [a + "upper", a + "lower", a + "UV"], Q)
            balance(a + "return", [a + "combined"], [a + "Pul"], Q)
            same(a + "UA", a + "UV")
            bound(a + "x", float(row["c"]))
    if n == 21:
        for a in ("d140_", "d210_", "d266_"):
            balance(a + "budget", [a + k for k in "XLFW"], [a + "A"], 94)
            balance(a + "mass", [a + "L", a + "F"], [a + "M"])
        for k in "AW":
            order("d140_" + k, "d210_" + k)
            order("d210_" + k, "d266_" + k)
        delta("gain", "end_mass", "start_mass")
    if n == 22:
        bound("weeks", 25, 1)
        balance("pool", ["sum10_g", "sum50_g", "sum90_g"], ["pooled_g"])
        for i in (10, 50, 90):
            ratio(f"sum{i}_g", "weeks", f"mae{i}_g")
    if n == 23:
        for k in values:
            if not k.startswith("median"):
                bound(k)
        for a in ("onset", "birth"):
            order(a + "252", a + "266")
            order(a + "266", a + "280")
        for d in ("252", "266", "280"):
            order("birth" + d, "onset" + d)
        order("median_onset", "median_birth", True)
        delta("window", "birth266", "birth252")
        total("censoring", ["onset_free", "in_labor", "birth280"])
        total("onsets", ["onset_free", "onset280"])
    if n == 24:
        for a in ("ab_", "ba_"):
            balance(a + "dosage", [a + "m_bit", a + "p_bit"], [a + "dose"])
            for k in ("m_mark", "p_mark", "m_bit", "p_bit", "birth266", "P", "onset_free", "in_labor"):
                bound(a + k)
            order(a + "birth266", a + "P")
            total(a + "censoring", [a + "onset_free", a + "in_labor", a + "P"])
            ratio(a + "N", a + "P", a + "mean")
        for k in ("dose", "m_mark", "p_mark", "T", "S_villi"):
            same("ab_" + k, "ba_" + k)
        same("ab_m_bit", "ba_p_bit")
        same("ab_p_bit", "ba_m_bit")
        delta("delta_mean", "ab_mean", "ba_mean")
    assert len({i["name"] for i in inv}) == len(inv)
    return inv
