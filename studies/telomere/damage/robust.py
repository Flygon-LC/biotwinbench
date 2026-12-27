"""Exploratory measurement, transfer, and leave-chromosome-out checks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from biotwinbench.simulators.telomere_damage import (
    fit,
    resampled_fit,
    susceptibility,
    z,
)

from .evaluate import bounds, gain, paired, resample, transfer, trim
from .sources import CHROMS, HERE, figures, relative

PLAN = "6b96fe202a11875eb7ef6e8cf72edd3341ff7a4fbc73e22ca17ff212dd0fa546"


def automate(root):
    figures(root, False)
    panels = []
    for figure, start, step, offset, y, top in [
        (2, 28.1, 8.98, 1.65, 446, 392),
        (2, 316.5, 9.015, 1.65, 445, 393),
        (3, 202.6, 12.83, 2.3, 107, 35),
        (3, 203.35, 12.66, 2.35, 410, 328),
    ]:
        with Image.open(root / f"f{figure}.jpg") as image:
            pic = np.asarray(image.convert("L"))
        values = []
        for chrom in CHROMS:
            for side in [-1, 1]:
                center = start + step * (chrom - 1) + side * offset
                radius = 1.58 if figure == 2 else 2.05
                stripe = pic[top:y, np.abs(np.arange(pic.shape[1]) - center) <= radius]
                threshold = 155 if side == 1 else (131 if figure == 2 else 111)
                values.append(
                    np.argmax(
                        np.r_[0, np.cumsum(255 - stripe.mean(1)[::-1] - threshold)]
                    )
                )
        panels.append(values)
    return np.array(panels)


def check(root, length, signal):
    auto = automate(root)
    with Image.open(root / "f3.jpg") as image:
        a = np.asarray(image.convert("RGB"), float)
    report = {}
    for i, (y, x, dx, h, sy) in enumerate(
        [(261, 202, 28.7, 14.1, 25.5), (579, 202, 32, 19.5, 32)]
    ):
        marks = np.argwhere(a[y - 115 : y, 205:343, 0] < 100) + [y - 115, 205]
        pts = np.stack([y - signal[i] * sy / 12.8, x + length[i] * dx / h], 1)
        dist = np.linalg.norm(marks[:, None, :] - pts, axis=-1).min(0)
        report[["BJ", "MRC5"][i]] = {
            "median": np.median(dist),
            "max": dist.max(),
            "under3": int(sum(dist <= 3)),
        }
    report["automated"] = auto.tolist()
    return report


def alternatives(x, l, s):
    old = transfer(x, l, s)
    out = {}
    for i, (name, (p, _, e, _)) in enumerate(old.items()):
        for key, transform in [("tail", susceptibility), ("rank", relative)]:
            a, b = transform(l[1 - i]), transform(l[i])
            p[key] = fit(np.c_[x, a], s[1 - i], np.c_[x, b])[0]
            e[key] = p[key] - s[i]
        for key in ["control", "tail", "linked", "rank", "length"]:
            e[key + "_half"] = (e[key] + e["mean"]) / 2
        out[name] = {
            "loss": {k: np.mean(v**2) for k, v in e.items()},
            "tail_vs": {
                k: paired(v, e["tail"], resample(len(x)))
                for k, v in e.items()
                if k != "tail"
            },
        }
    return out


def diff(a):
    return a[::2] - a[1::2]


def ordered(x, l, s, rates):
    result = {}
    for i, name in enumerate(["BJ", "MRC5", "Zou"]):
        y = s[i] if i < 2 else rates[0]
        pred = fit(x, s[1 - i], x)[0] if i < 2 else fit(x, np.log1p(y), x)[0]
        j = i % 2
        directions = {
            "shorter": -l[j],
            "control": pred,
            "longer": l[j],
            "pooled": -x[:, 3],
            "later": x[:, 4],
            "other": -l[1 - j],
        }
        score = {
            k: 0.5 + 0.5 * np.sign(diff(v) * diff(y)) for k, v in directions.items()
        }
        eligible = np.abs(diff(l[j])) > 4
        clear = (
            np.abs(diff(y) * 12.8) > 4
            if i < 2
            else (
                np.all([diff(v) > 0 for v in rates], 0)
                | np.all([diff(v) < 0 for v in rates], 0)
            )
        )
        rep = {
            "length_clear": eligible.tolist(),
            "signal_clear": clear.tolist(),
            "votes": {k: v.tolist() for k, v in score.items()},
        }
        for k, mask in [
            ("all", np.ones(len(eligible), bool)),
            ("length_gap", eligible),
            ("both_clear", eligible & clear),
        ]:
            draws = np.random.default_rng(4904).integers(
                sum(mask), size=(10000, sum(mask))
            )
            rep[k] = {
                "n": int(sum(mask)),
                "correct": {m: v[mask].sum() for m, v in score.items()},
                "delta": {
                    m: bounds((score["shorter"] - v)[mask][draws].mean(1))
                    for m, v in score.items()
                    if m != "shorter"
                },
            }
        result[name] = rep
    return result


def zou(x, l, rates):
    size = len(x)
    y = np.log1p(rates[0])
    v = z(l[0])
    rng = np.random.default_rng(4905)

    def scores(a, b, t):
        linear = b[:, None]
        curve = np.c_[a, a[:, 1:] ** 2]
        cols = {
            "control": a,
            "length": linear,
            "mean": np.ones_like(linear),
            "linked": np.c_[a, b],
            "curve": curve,
            "curve_link": np.c_[curve, b, b * b],
        }
        err = {m: fit(q, t, q)[0] - t for m, q in cols.items()}
        i = np.arange(len(b))
        err["ols"] = np.array(
            [
                np.polyval(
                    np.polyfit(b[i // 2 != j // 2], t[i // 2 != j // 2], 1), b[j]
                )
                - t[j]
                for j in i
            ]
        )
        return err

    e = scores(x, v, y)
    pairs = {
        "linked": "control",
        "curve_link": "curve",
        "vs_length": "length",
        "vs_mean": "mean",
        "vs_ols": "ols",
    }
    results = {
        m: paired(e[c], e[m if m in e else "linked"], resample(size))
        for m, c in pairs.items()
    }
    drop = []
    for j in range(size // 2):
        ok = np.arange(size) // 2 != j
        t = scores(x[ok], v[ok], y[ok])
        drop.append(gain(t["control"], t["linked"]))
    shuffled = []
    for _ in range(999):
        a = np.c_[x, v.reshape(-1, 2)[rng.permutation(size // 2)].ravel()]
        shuffled.append(np.mean((fit(a, y, a)[0] - y) ** 2))
    count = rng.multinomial(size // 2, np.full(size // 2, 2 / size), size=2000)

    def losses(a):
        fit_y = np.concatenate(
            [resampled_fit(a, y, w) for w in np.array_split(count, 40)]
        )
        return np.sum((fit_y - y) ** 2 * np.repeat(count, 2, axis=1), axis=1)

    ctrl = losses(x)
    link = losses(np.c_[x, v])
    return {
        "comparisons": results,
        "boot": bounds(100 * (1 - link / ctrl)),
        "deletion": [min(drop), max(drop)],
        "as_good": int(np.sum(shuffled <= np.mean(e["linked"] ** 2))),
        "mse": {m: np.mean(q**2) for m, q in e.items()},
    }


def run(d, chart):
    if sha256((HERE / "ROBUST.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("changed plan")
    x, l, s, rates = [
        np.asarray(d[m], float) for m in ("controls", "length", "signal", "zou")
    ]
    s = s / 12.8
    a = np.array(chart["automated"])
    alt = transfer(x, a[2:], a[:2] / 12.8)
    return trim(
        {
            "plan": PLAN,
            "chart": chart,
            "auto_gain": {k: v[-1]["linked"] for k, v in alt.items()},
            "transfer": alternatives(x, l, s),
            "order": ordered(x, l, s, rates),
            "zou": zou(x, l, rates),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    d = json.loads((HERE / "profiles.json").read_text())
    dest = HERE / "robust.json"
    if a.write and not a.folder:
        parser.error("source directory required")
    chart = (
        check(a.folder, np.array(d["length"]), np.array(d["signal"]))
        if a.folder
        else json.loads(dest.read_text())["chart"]
    )
    s = json.dumps(run(d, chart), indent=2, allow_nan=False) + "\n"
    if a.write:
        dest.write_text(s)
    if dest.read_text() != s:
        raise ValueError("changed results")
    print("Checks reproduced")
