"""Test the locked cross-panel load, partial models, groupings and trial shifts."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_oxidation as m

from . import sources

KEYS = ("base", "markers", "base2", "markers2")
JOINT = ("base", "markers", "joint")


def assemble(
    p,
    modes=m.MODES,
    seed=51027,
    arm=None,
    urine=False,
    order=m.ORDERS[0],
    shuffle=False,
):
    fold = m.split(p.blocks, seed, 5)
    eligible = np.ones(len(fold), bool) if arm is None else p.arm == arm
    preds = {
        k: np.full((len(fold), 6 if k.startswith("six") else 1), np.nan) for k in modes
    }
    if "base" in modes:
        preds["ols"] = np.full((len(fold), 1), np.nan)
    slopes = []
    choices = {k: [] for k in modes}
    if shuffle:
        rng = np.random.default_rng(51029)
        other = np.full((1999, len(fold)), np.nan)
    for k in range(5):
        train = np.where((fold != k) & (True if arm is None else p.arm != arm))[0]
        test = np.where((fold == k) & eligible)[0]
        if not len(test):
            raise ValueError("Empty held-out fold")
        for name in modes:
            pred, beta, idx = m.forecast(p, train, test, name, order, urine)
            preds[name][test] = pred
            choices[name].append(idx.tolist())
            if name == "joint":
                slopes.append(float(beta[-1, 0]))
                if shuffle:
                    if urine or order != m.ORDERS[0]:
                        raise ValueError("Use main fit for matching")
                    other[:, test] = m.permute(p, train, test, beta, pred, rng, 1999)
            if name == "base":
                x = m.design(p, train, name, urine=urine)
                x = np.column_stack([np.ones(len(fold)), x])
                preds["ols"][test] = (
                    x[test]
                    @ np.linalg.lstsq(x[train], p.change[train, :1], rcond=None)[0]
                )
    if any(not np.isfinite(v[eligible]).all() for v in preds.values()):
        raise ValueError("Incomplete predictions")
    return (
        {k: v[eligible] for k, v in preds.items()},
        eligible,
        slopes,
        choices,
        other[:, eligible] if shuffle else None,
    )


def draws(blocks):
    _, ix = np.unique(blocks, return_inverse=True)
    n = ix.max() + 1
    w = np.random.default_rng(51030).multinomial(n, np.full(n, 1 / n), size=5000)[:, ix]
    return np.vstack([np.ones(len(ix)), w])


def compare(w, err, new, old):
    a, b = (w @ err[k] for k in (new, old))
    delta = 100 * (1 - a / b)

    def summary(x):
        return [x[0], *np.percentile(x[1:], [2.5, 97.5])]

    if delta.shape[1] == 1:
        return summary(delta[:, 0])
    return {
        **{
            label: summary(x) for label, x in zip(m.ENDPOINTS[1:], delta.T, strict=True)
        },
        "average": summary(delta.mean(axis=1)),
    }


def primary(p, full=False, **kwargs):
    preds, keep, slopes, choices, other = assemble(p, shuffle=full, **kwargs)
    y = p.change[keep, :1]
    preds["repeat"] = np.zeros_like(y)
    err = {k: (v - y) ** 2 for k, v in preds.items()}
    w = draws(p.blocks[keep])
    report = {
        "count": len(y),
        "blocks": len(set(p.blocks[keep])),
        "rmse": {k: np.sqrt(v.mean()) for k, v in err.items()},
        "load_coefficients": slopes,
        "selected": choices,
        "versus": {k: compare(w, err, "joint", k) for k in err if k != "joint"},
        "vs_base": {k: compare(w, err, k, "base") for k in err if k != "base"},
    }
    if full:
        original = err["joint"].mean()
        shuffled = ((other - y.T) ** 2).mean(1)
        d = []
        for order in m.ORDERS:
            sim = assemble(p, ("joint",), order=order)[0]["joint"]
            d.append(((sim - y) ** 2).mean())
        if abs(d[0] - original) > 1e-12:
            raise ValueError("Order mismatch")
        report["matching"] = {
            "fraction": float((1 + sum(shuffled <= original + 1e-13)) / 2000),
            "gain": 100 * (1 - original / shuffled.mean()),
        }
        report["groupings"] = {
            "mse": d,
            "best_rank": int(1 + sum(z < original - 1e-13 for z in d)),
            "last_rank": int(sum(z <= original + 1e-13 for z in d)),
        }
        report["folds"] = []
        for k in range(5):
            subset = m.split(p.blocks, 51027, 5) == k
            report["folds"].append(
                {
                    "n": int(subset.sum()),
                    "sse": {name: v[subset].sum() for name, v in err.items()},
                }
            )
    return report


def secondary(p, **kwargs):
    preds, keep, *_ = assemble(
        p,
        tuple(n + q for n in ("six", "six_ox", "six_both") for q in ("", "2")),
        **kwargs,
    )
    err = {k: (v - p.change[keep, 1:]) ** 2 for k, v in preds.items()}
    w = draws(p.blocks[keep])
    return {
        name: {
            "oxidation": compare(w, err, "six_ox" + q, "six" + q),
            "ts": compare(w, err, "six_both" + q, "six_ox" + q),
        }
        for name, q in (("linear", ""), ("quadratic", "2"))
    }


def passed(result):
    main = result["main"]
    return (
        all(main["versus"][k][0] >= 2 and main["versus"][k][1] > 0 for k in KEYS)
        and main["matching"]["fraction"] <= 0.025
        and main["groupings"]["last_rank"] <= 2
        and all(
            result[s]["versus"][k][0] > 0
            for s in ("reverse", "transfer", "alternative", "urine")
            for k in JOINT[:2]
        )
    )


def run(p, meta):
    result = {
        "plan": sources.PLAN,
        "participants": meta,
        "main": primary(p, full=True),
        "alternative": primary(p, modes=JOINT, seed=51127),
        "urine": primary(p, modes=JOINT, urine=True),
        "transfer": primary(p, modes=JOINT, arm=1),
        "reverse": primary(p, modes=JOINT, arm=0),
        "secondary": secondary(p),
    }
    result["passed"] = bool(passed(result))
    return result


def save(result, path, write):
    result = json.loads(
        json.dumps(result, allow_nan=False), parse_float=lambda x: round(float(x), 10)
    )
    text = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if write:
        with path.open("x") as f:
            f.write(text)
    if path.read_text() != text:
        raise ValueError("Result mismatch")
    print("Reproduced", path.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    save(
        run(*sources.load(args.cache, args.download)),
        sources.HERE / "results.json",
        args.save,
    )
