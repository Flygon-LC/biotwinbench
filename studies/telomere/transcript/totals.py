"""Post hoc group contrasts in the published scatter diagrams."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pymupdf

from .sources import check, points, sheet, verify


def check_direct(x, y, g):
    rng = np.random.default_rng(405)
    a = np.tile(x, (9999, 1))
    b = []
    for group in [0, 1]:
        idx = np.where(g == group)[0]
        a[:, idx] = rng.permuted(a[:, idx], axis=1)
        b.append(rng.choice(idx, (10000, len(idx))))
    r = ((a - x.mean()) @ (y - y.mean())) / (len(y) * x.std() * y.std())

    def centered(v):
        block = [v[j] for j in b]
        return np.column_stack([z - z.mean(1, keepdims=True) for z in block])

    u, v = centered(x), centered(y)
    corr = np.mean(u * v, axis=1) / u.std(1) / v.std(1)

    def mse(z):
        errors = []
        for i in range(len(x)):
            who = np.arange(len(x)) != i
            beta = np.linalg.lstsq(z[who], y[who], rcond=None)[0]
            errors.append((z[i] @ beta - y[i]) ** 2)
        return np.mean(errors)

    b0 = np.ones(len(x))
    return {
        "correlation_shuffle": np.quantile(r, [0.025, 0.5, 0.975]).tolist(),
        "within_range": np.quantile(corr, [0.025, 0.975]).tolist(),
        "pooled": 100 * (1 - mse(np.column_stack([b0, x])) / mse(b0[:, None])),
        "adjusted": 100
        * (1 - mse(np.column_stack([b0, g, x])) / mse(np.column_stack([b0, g]))),
    }


def bounds(age, source, obs, top, cut, overlap):
    def residual(v):
        a = v.copy()
        for k in set(source):
            who = source == k
            a[who] -= a[who].mean()
        return a

    def extremes(coef):
        low = high = 0.0
        for yr in np.unique(age):
            values = obs[yr]
            c = np.sort(coef[age == yr])
            extra = len(c) - len(values)
            check(extra >= 0)
            left, right = (min(values), max(values)) if overlap else (0, top)
            # Upper extreme fills missing slots at the two tails, depending on sign.
            lower = []
            upper = []
            for n in range(extra + 1):
                y = np.sort([*values] + [left] * n + [right] * (extra - n))
                lower.append(c @ y[::-1])
                upper.append(c @ y)
            low += min(lower)
            high += max(upper)
        return [low, high]

    slope = residual(age.astype(float))
    out = {"per_decade": extremes(10 * slope / (slope @ slope))}
    take = age >= 30
    age, source = age[take], source[take]
    old = (age >= cut).astype(float)
    adj = residual(old)
    out["adjusted"] = extremes(adj / (adj @ adj))
    for label in ["pooled", *np.unique(source)]:
        mask = (source == label) if label != "pooled" else np.ones(len(old), bool)
        z = old[mask]
        if z.min() != z.max():
            out[str(label)] = extremes(
                mask * (old / z.sum() - (1 - old) / (1 - z).sum())
            )
    return out


def scatter(doc, name, age):
    for label, page, left, right, top, bottom, width, limit, step, cut in [
        ("Blood", 12, 356, 493, 69, 169.38, 1.97, 20, 4.923, 60),
        ("Fibroblast", 13, 143, 268, 405, 507.36, 2.08, 80, 1.221, 70),
    ]:
        if label != name:
            continue
        xy = []
        for obj in doc[page].get_drawings():
            r = obj["rect"]
            x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if (
                left < x < right
                and top < y < bottom
                and abs(r.width - width) < 0.01
                and abs(r.height - width) < 0.01
            ):
                xy.append((x, (bottom - y) / step))
        x, y = np.array(xy).T
        levels = np.unique(x.round(2))
        check(len(levels) == len(np.unique(age)))
        estimate = np.polyval(np.polyfit(levels, np.unique(age), 1), x)
        years = np.rint(estimate).astype(int)
        check(
            np.max(abs(years - estimate)) < 0.1
            and set(years) == set(age)
            and y.min() >= 0
            and y.max() <= limit
        )
        obs = {k: y[years == k] for k in set(age)}
        return obs, np.corrcoef(x, y)[0, 1], limit, cut
    raise ValueError(name)


def compute(folder):
    root = verify(folder, False)
    out = {"direct": check_direct(*points(root))}
    with ZipFile(root / "sup.zip") as z:
        meta = sheet(BytesIO(z.read("Supplementary Table 7_Hsieh_.xlsx")))[2:]
    with pymupdf.open(root / "paper.pdf") as doc:
        for label in ["Blood", "Fibroblast"]:
            rows = [a for a in meta if a[4] == "Healthy" and a[5].startswith(label)]
            age = np.array([int(a[2]) for a in rows])
            source = np.array([a[5] for a in rows])
            obs, r, limit, cut = scatter(doc, label, age)
            if label == "Blood":
                from .witness import witness

                out["witness"] = witness(age, source, obs)
            out[label] = {
                "n": len(age),
                "marks": sum(map(len, obs.values())),
                "visible_r": r,
                "axis": bounds(age, source, obs, limit, cut, False),
                "overprint": bounds(age, source, obs, limit, cut, True),
            }
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(compute(sys.argv[1]), indent=2))
