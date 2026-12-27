"""Exploratory transport of between-clock contrasts."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clocks as mod

from . import sources
from .evaluate import gain, interval, us_weights


def rescale(s, rng):
    out = np.zeros((2000, len(s.y)))
    for j in np.unique(s.strata):
        ids = s.strata == j
        units, ix = np.unique(s.unit[ids], return_inverse=True)
        n = len(units)
        if n < 2:
            raise ValueError("one survey unit")
        out[:, ids] = (
            rng.multinomial(n - 1, np.full(n, 1 / n), size=2000)[:, ix] * n / (n - 1)
        )
    return out


def summary(pred, y, w):
    e = {k: p - y for k, p in pred.items()}
    n = w.sum(1)
    mse = {k: w @ v**2 / n for k, v in e.items()}
    var = {k: mse[k] - (w @ v / n) ** 2 for k, v in e.items()}

    def compare(a, b):
        return {
            "gain": interval(gain(e[a] @ e[a], e[b] @ e[b]), gain(mse[a], mse[b])),
            "variance": interval(gain(e[a].var(), e[b].var()), gain(var[a], var[b])),
        }

    return {
        "over_trend": {k: compare(k, "trend") for k in pred if k != "trend"},
        "over_all": compare("01", "local_all" if "local_all" in pred else "all"),
    }


def us(a, b, rng):
    out = {"n": len(b.y), "train": len(a.y)}
    x = np.vstack([a.x, b.x])
    ids = np.arange(len(x)) < len(a.y)
    w = us_weights(b, 2000, rng)
    for name, extra, t in [
        ("raw", [], 7),
        ("cbc", [19, 20, 21, 22], 7),
        ("inferred", [13, 14, 15, 16, 17], 7),
        ("lymph", [], 19),
    ]:
        h = np.column_stack([mod.age_terms(x), x[:, extra]])
        c, r, mean, sd = mod.adjusted(h, x[:, 8:13], x[:, t], ids)
        rules = mod.marker_rules(c[ids], r)
        p = {k: mean[~ids] + sd * (c[~ids] @ v) for k, v in rules.items()}
        p["trend"] = mean[~ids]
        out[name] = summary(p, x[~ids, t], w)
    return out


def swedish(p, rules, rng):
    n = len(p.group)
    f = mod.groups(p.group)
    h = mod.age_terms(p.trend)
    if p.trend[:, 2].max() > 0:
        h = np.column_stack([h, p.trend[:, 2]])
    y = p.y[:, 0]
    hat = {}
    noise = 0
    for j in range(5):
        tr = f != j
        c, r, mean, sd = mod.adjusted(h, p.blood[:, 1:], y, tr)
        local = mod.marker_rules(c[tr], r)
        for k, v in {
            **rules,
            "local_all": local["all"],
            "local_pair": local["01"],
        }.items():
            hat.setdefault(k, np.zeros(n))[~tr] = mean[~tr] + sd * (c[~tr] @ v)
        hat.setdefault("trend", np.zeros(n))[~tr] = mean[~tr]
        # Move intact rows among held-out participants only. Keep the recipient's age trend.
        x = p.trend[~tr]
        stratum = x[:, 1] * 10 + np.floor(x[:, 0] / 10)
        random = np.repeat(p.blood[None, ~tr, 1:], 999, axis=0)
        for s in np.unique(stratum):
            idx = np.flatnonzero(s == stratum)
            random[:, idx] = p.blood[~tr, 1:][
                rng.permuted(np.tile(idx, (999, 1)), axis=1)
            ]
        hh = np.column_stack([np.ones(n), h])
        z = p.blood[:, 1:]
        est = hh @ np.linalg.lstsq(hh[tr], z[tr], rcond=None)[0]
        alt = (random - est[~tr]) / (z[tr] - est[tr]).std(0)
        noise = noise + np.sum((mean[~tr] + sd * (alt @ rules["01"]) - y[~tr]) ** 2, 1)
    ids, ix = np.unique(p.group, return_inverse=True)
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)[:, ix]
    pairs = np.array(
        [
            np.flatnonzero(p.group == g)
            for g in ids
            if (p.group == g).sum() == 2
            and np.ptp(p.trend[p.group == g, 0]).round(3) <= 1
        ]
    )

    def order(z):
        a, b = pairs.T
        return float(np.mean(np.sign((z[a] - z[b]) * (y[a] - y[b])) * 0.5 + 0.5))

    return {
        "n": n,
        "families": len(ids),
        **summary(hat, y, w),
        "pairs": len(pairs),
        "order": {k: order(z) for k, z in hat.items()},
        "shuffles_beaten": int(np.sum(noise > np.sum((hat["01"] - y) ** 2))),
    }


def sensitivity(a, b, rng):
    f = mod.groups(a.strata * 100 + a.unit)
    err = {
        k: (mod.train(a.x, a.y, f, k, "plain")[0].predict(b.x) - b.y) ** 2
        for k in ["TC", "T", "C"]
    }
    w = rescale(b, rng)
    out = {}
    for label, weight in [("unweighted", np.ones(len(b.y))), ("weighted", b.weight)]:
        new = err["TC"] * weight
        out[label] = {}
        for k in ["T", "C"]:
            ref = err[k] * weight
            out[label][k] = interval(gain(new.sum(), ref.sum()), gain(w @ new, w @ ref))
    return out


def run(folder, download=False):
    if (
        sha256(Path(__file__).with_name("CELLS.md").read_bytes()).hexdigest()
        != "d673bd5c87c095852215194b12657d9bba3aa8e55f03caf206ee0b15bbabad31"
    ):
        raise ValueError("cells plan changed")
    folder = sources.verify(folder, download, True)
    rng = np.random.default_rng(391)
    a, b = [sources.us(folder, s) for s in (1999, 2001)]
    x = np.vstack([a.x, b.x])
    c, r, _, _ = mod.adjusted(
        mod.age_terms(x), x[:, 8:12], x[:, 7], np.ones(len(x), bool)
    )
    rules = mod.marker_rules(c, r)
    out = {
        "slopes": {k: v.tolist() for k, v in rules.items()},
        "sensitivity": sensitivity(a, b, rng),
        "reverse_sensitivity": sensitivity(b, a, rng),
    }
    a, b = [sources.us(folder, s, True) for s in (1999, 2001)]
    out.update(us=us(a, b, rng), reverse=us(b, a, rng))
    for label, p in [
        ("current", sources.sweden(folder, True)),
        ("future", sources.sweden(folder)[1]),
    ]:
        s = swedish(p, rules, rng)
        s["passed"] = (
            s["over_trend"]["01"]["gain"][1] > 0
            and s["shuffles_beaten"] >= 950
            and min(
                out[j]["raw"]["over_trend"]["01"]["gain"][0] for j in ("us", "reverse")
            )
            > 0
        )
        s["model_pass"] = s["passed"] and s["over_all"]["gain"][1] > 0
        out[label] = s
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
