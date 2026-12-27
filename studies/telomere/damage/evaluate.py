"""Recreate the transfer and matched tests from public plot heights."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_damage import fit, project, z

from .sources import HERE, PINS, load

COMPARISONS = {
    "linked": "control",
    "vs_mean": "mean",
    "strain": "other",
    "timing": "no_timing",
    "curve_link": "curve",
    "vs_length": "length",
}


def err(v):
    return np.mean(v**2, axis=-1)


def gain(a, b):
    return 100 * (1 - err(b) / err(a))


def bounds(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def paired(a, b, idx):
    return {"gain": gain(a, b), "paired": bounds(gain(a[idx], b[idx]))}


def resample(n):
    c = np.random.default_rng(4901).integers(n // 2, size=(10000, n // 2))
    return (2 * c[:, :, None] + [0, 1]).reshape(len(c), n)


def transfer(x, length, signal):
    out = {}
    for i, name in enumerate(["BJ", "MRC5"]):
        p, slopes = project(x, signal[1 - i], length[1 - i], length[i])
        e = {m: v - signal[i] for m, v in p.items()}
        g = {
            m: gain(e[c], e[m if m in p else "linked"]) for m, c in COMPARISONS.items()
        }
        out[name] = p, slopes, e, g
    return out


def main_results(x, l, s):
    n = len(x)
    full = transfer(x, l, s)
    drops = []
    for j in range(n // 2):
        keep = np.arange(n) // 2 != j
        drops.append(transfer(x[keep], l[:, keep], s[:, keep]))
    rng = np.random.default_rng(4902)
    perms = (
        2 * np.stack([rng.permutation(n // 2) for _ in range(999)])[:, :, None] + [0, 1]
    ).reshape(999, n)
    jitter = []
    for _ in range(1000):
        a = l + rng.integers(-2, 3, size=l.shape)
        b = s + rng.integers(-2, 3, size=s.shape) / 12.8
        sim = transfer(x, a, b)
        jitter.append([sim[name][-1]["linked"] for name in full])
    result = {}
    for i, (name, (p, slopes, e, g)) in enumerate(full.items()):
        v = z(l[i])
        shuffled = e["linked"] + slopes * (v[perms] - v)
        as_good = int(np.sum(err(shuffled) <= err(e["linked"]) + 1e-12))
        tests = {}
        for m, c in COMPARISONS.items():
            deletion = [d[name][-1][m] for d in drops]
            test = paired(e[c], e[m if m in e else "linked"], resample(n))
            tests[m] = {"against": c, **test, "drop": [min(deletion), max(deletion)]}

        def direction(pred, i=i):
            diff = lambda a: np.sign(a[::2] - a[1::2])
            match = diff(s[i]) * diff(pred)
            return [int(sum(match == q)) for q in (1, 0, -1)]

        result[name] = {
            "pass": bool(
                g["linked"] >= 5
                and g["vs_mean"] > 0
                and tests["linked"]["paired"][0] > 0
                and tests["linked"]["drop"][0] > 0
                and as_good < 50
            ),
            "mse": {m: err(v) for m, v in e.items()},
            "mae": {m: np.abs(v).mean() for m, v in e.items()},
            "predictions": {m: p[m].tolist() for m in ["linked", "control", "other"]},
            "comparisons": tests,
            "as_good": as_good,
            "jitter": bounds(np.array(jitter)[:, i]),
            "directions": {m: direction(v) for m, v in p.items()},
        }
    return result


def secondary(x, l, s, rates):
    idx = resample(len(x))

    def local(a, y):
        return fit(a, y, a)[0] - y

    delta = s[0] - s[1]
    ec = local((z(l[0]) - z(l[1]))[:, None], delta)
    out = {
        "contrast": {
            "zero": paired(-delta, ec, idx),
            "constant": paired(local(np.ones((len(x), 1)), delta), ec, idx),
        }
    }
    for i, name in enumerate(["BJ", "MRC5"]):
        c = np.c_[x, s[1 - i]]
        out[name] = paired(local(c, s[i]), local(np.c_[c, z(l[i])], s[i]), idx)

    def published(rate, keep):
        ix = resample(sum(keep))
        y = np.log1p(rate[keep])
        a = x[keep]
        null = local(a, y)
        b = local(np.c_[a, z(l[0, keep])], y)
        m = local(np.c_[a, z(l[1, keep])], y)
        bd = local(np.c_[a, z(l[0, keep]), s[0, keep]], y)
        md = local(np.c_[a, z(l[1, keep]), s[1, keep]], y)
        return {
            "length": paired(null, b, ix),
            "signal": paired(b, bd, ix),
            "other_length": paired(null, m, ix),
            "other_signal": paired(m, md, ix),
            "strain_length": paired(m, b, ix),
            "strain_both": paired(md, bd, ix),
        }

    out["zou"] = [published(rate, np.ones(len(x), bool)) for rate in rates]
    out["peak_chromosome"] = int(np.argmax(rates[0]) // 2)
    out["without_peak"] = published(
        rates[0], np.arange(len(x)) // 2 != out["peak_chromosome"]
    )
    return out


def trim(v):
    if isinstance(v, dict):
        return {k: trim(s) for k, s in v.items()}
    if isinstance(v, list):
        return [trim(s) for s in v]
    if isinstance(v, float):
        return round(float(v), 7)
    return v


def run(d):
    x, l, s, rates = [
        np.asarray(d[m], float) for m in ("controls", "length", "signal", "zou")
    ]
    s /= 12.8
    primary = main_results(x, l, s)
    other = secondary(x, l, s, rates)
    other["peak_chromosome"] = int(d["arms"][2 * other["peak_chromosome"]][:-1])
    return trim({"inputs": PINS, "primary": primary, "secondary": other})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    if not a.folder and (a.download or a.write):
        parser.error("source folder needed")
    path = HERE / "profiles.json"
    d = load(a.folder, a.download) if a.folder else json.loads(path.read_text())
    if a.write:
        path.write_text(json.dumps(d, indent=2) + "\n")
    if d != json.loads(path.read_text()):
        raise ValueError("source changes")
    result = json.dumps(run(d), indent=2, allow_nan=False) + "\n"
    if a.write:
        (HERE / "results.json").write_text(result)
    if (HERE / "results.json").read_text() != result:
        raise ValueError("score changes")
    print("Damage tests reproduced")
