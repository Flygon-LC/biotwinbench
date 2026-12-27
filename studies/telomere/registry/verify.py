"""Independent standard-library audit. Use only printed aggregate counts."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(x, y):
    if not isclose(float(x), y, rel_tol=1e-8, abs_tol=1e-14):
        raise AssertionError((float(x), y))


def feasible(margins, dx, lab):
    # Construct independent 2x2 integer tables for events / other observations in each marker stratum.
    options = []
    for m in (0, 1):
        for event in (1, 0):

            def get(v, m=m, event=event):
                total, k = v[m]
                return k if event else total - k

            r, s = map(get, lab)
            a, b = map(get, dx)
            if r + s != a + b:
                raise ValueError("bad total")
            options.append(range(max(0, a - s), min(r, a) + 1))
    return [
        (a, b, c, d)
        for a, b, c, d in product(*options)
        if a + b + c + d == margins[0][0]
    ]


def audit_order(result):
    # No fitting, no floating point in the Brier certificate.
    # (fHP total, uILD total, fHP + uILD events, short n, short events)
    lab = [(156, 224, 77, 88, 31), (126, 163, 60, 80, 27)]
    losses = []
    for i, name in [(0, "replication"), (1, "discovery")]:
        x, y, z, short, cases = lab[i]
        a, b, e, n, k = lab[1 - i]
        s = F(2 * cases + 1, 2 * short + 2)
        r = F(2 * (z - cases) + 1, 2 * (x + y - short) + 2)
        loss = (
            k * (1 - s) ** 2
            + (n - k) * s * s
            + (e - k) * (1 - r) ** 2
            + (a + b - n - e + k) * r * r
        ) / (a + b)
        check(loss, result[name]["brier"]["telomere"])

        def oracle(u, v, x=x, y=y, z=z, a=a, b=b, e=e):
            # Project each group's test mean onto the training order cone.
            if (u * y - (z - u) * x) * (v * b - (e - v) * a) <= 0:
                return F(e * (a + b - e), (a + b) ** 2)
            return (F(v * (a - v), a) + F((e - v) * (b - e + v), b)) / (a + b)

        best = {
            total: min(
                oracle(j, total - j)
                for j in range(max(0, total - e), min(total, z) + 1)
            )
            for total in range(z + e + 1)
        }
        reported = result["audit"]["order"]["brier"][name]
        check(best[51], reported["min_control"])
        check(100 * (1 - loss / best[51]), reported["worst_gain"])
        losses.append({t for t, m in best.items() if loss < m})
    if sorted(losses[0] & losses[1]) != list(range(46, 70)):
        raise AssertionError("order certificate")


def exact_tail(n1, n2, s1, s2, k1, k2, observed):
    def ways(n, s, k):
        return [
            (x, comb(k, x) * comb(n - k, s - x))
            for x in range(max(0, k + s - n), min(s, k) + 1)
        ]

    a = ways(n1, s1, k1)
    b = ways(n2, s2, k2)
    return F(
        sum(u * v for i, u in a for j, v in b if i + j >= observed),
        comb(n1, s1) * comb(n2, s2),
    )


def main():
    result = json.loads((ROOT / "results.json").read_text())
    audit_order(result)
    from studies.telomere.registry.scan_proof import audit

    audit(result["scans"], check)
    # Order differs from the main parser. These are events, other observations
    # in the short group, then events, other observations in the rest.
    files = json.loads((ROOT / "counts.json").read_text())["zhang"]
    blocks = [
        feasible(*z)
        for z in zip(
            files["cohort_by_diagnosis_size"],
            files["diagnosis_by_marker"],
            files["cohort_by_marker"],
            strict=True,
        )
    ]
    a, b = blocks
    union = {(j + p, k + q, l + r, m + s) for j, k, l, m in a for p, q, r, s in b}
    if [len(a) * len(b), len(union)] != [result["tables"], result["collapsed"]]:
        raise AssertionError("feasible set")
    # The pooled fHP cell has 69 short including 23 events and 213 others including 28 events.
    check_tail = {}
    gains = []
    for se, sn, le, ln in union:
        z = (se, sn, le, ln)
        d = [se, se + sn, le, le + ln]
        d += [31 - se, 88 - se - sn, 46 - le, 292 - le - ln]
        v = [c - u for c, u in zip([23, 69, 28, 213, 35, 99, 51, 288], d, strict=True)]
        if min(v) < 0 or sum(v[1::2]) != 289:
            raise AssertionError(z)

        # Compute Brier from counts of events and others independently.
        def brier(train, test):
            return (
                sum(
                    (e * (1 - p) ** 2 + (n - e) * p * p)
                    for (e, n), p in zip(
                        zip(test[::2], test[1::2], strict=True),
                        [
                            (k + 0.5) / (m + 1)
                            for k, m in zip(train[::2], train[1::2], strict=True)
                        ],
                        strict=True,
                    )
                )
                / 289
            )

        def merge(t):
            return [t[i] + t[i + 2] for i in (0, 1, 4, 5)]

        gains.append(100 * (1 - brier(d, v) / brier(merge(d), merge(v))))
        key = (v[1], v[0] + v[2])
        if key not in check_tail:
            short, k = key
            check_tail[key] = exact_tail(126, 163, short, 80 - short, k, 60 - k, 27)
    for j, f in enumerate([min, max]):
        check(f(gains), result["replication"]["brier"]["joint_over_diagnosis"][j])
        check(f(check_tail.values()), result["replication"]["conditional_p"][j])
    print(
        "Independent count enumeration, joint bounds, exact replication tails, ordering and scan proofs verified."
    )


if __name__ == "__main__":
    main()
