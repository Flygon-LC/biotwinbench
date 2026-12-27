"""Same-donor contrasts from Shi et al. Tables 2 and 3, aggregates only."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = "1dca4c4a8e65239cfd7646aa71eb82fbcecb9fba45c36d41d9323669dae42b11"
URL = "https://www.frontiersin.org/journals/cell-and-developmental-biology/articles/10.3389/fcell.2022.890574/xml/nlm"
SHA = "a6d358d087fef5f3d76358e68b8384b8ef7a0baa1ce542b59b7fca5efcc9c948"
GRID = np.array([0.001, 0.01, 0.1, 1, 10, 100])


def fetch(cache, download):
    root = Path(cache).expanduser().resolve()
    if root.is_relative_to(HERE.parents[2]):
        raise ValueError("Use a private cache outside the checkout")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    p = root / "shi.xml"
    if root.stat().st_mode & 0o077 or p.is_symlink():
        raise ValueError("use a private cache")
    if download and not p.exists():
        with urlopen(URL, timeout=90) as handle:
            data = handle.read(4000000)
        if sha256(data).hexdigest() != SHA:
            raise ValueError("source changed")
        with NamedTemporaryFile(dir=root, delete=False) as f:
            f.write(data)
        Path(f.name).replace(p)
    data = p.read_bytes()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("unexpected source")
    return ElementTree.fromstring(data)


def read_pairs(doc):
    def rows(name):
        for r in doc.find(f".//table-wrap[@id='{name}']//tbody").iter("tr"):
            yield [
                "".join(c.itertext()).strip()
                for c in r.findall("td")
                if not c.get("rowspan")
            ]

    panel = {}
    for status, k, *features in rows("T3"):
        if k in panel or status not in ("TA+", "TA−") or len(features) != 15:
            raise ValueError("panel")
        panel[k] = (
            status == "TA+",
            np.array([np.nan if f == "—" else float(f) for f in features]),
        )
    pairs = {}
    for row, (k, age, ta, pd, *_) in enumerate(rows("T2")):
        pos, vec = panel.pop(k)
        if (ta != "—") != pos or (pos and float(ta) <= 0):
            raise ValueError("classification disagreement")
        pair = pairs.setdefault((k[0], age), {})
        if pos in pair:
            raise ValueError("duplicate clone class")
        pair[pos] = vec, float(pd), int(k[1:]), row
    if panel or len(pairs) != 6 or len({k[0] for k in pairs}) != 6:
        raise ValueError("pair inventory")
    return pairs


def contrasts(doc):
    pairs = read_pairs(doc)
    x = []
    y = []
    seen = []
    for (letter, _), pair in sorted(pairs.items()):
        x.append(pair[True][0] - pair[False][0])
        y.append(pair[True][1] - pair[False][1])
        seen.append(letter in ("B", "G"))
    return np.array(x), np.array(y), np.array(seen)


def candidates(x, y, s, train, test, kind):
    # Difference orientation stays fixed when status is reassigned.
    if kind == "joint":
        x = np.column_stack((x, s))
    offset = np.zeros(len(y))
    if kind == "partial":
        st = s[train]
        offset = s * (st @ y[train]) / (st @ st)
        x = x - np.outer(s, st @ x[train] / (st @ st))
    z = x[train]
    scale = np.sqrt(np.mean(z * z, 0))
    z = np.divide(x, scale, out=np.zeros_like(x), where=scale > 1e-10)
    v = z[train]
    u = y[train] - offset[train]
    if kind == "single":
        return (
            z[test, None, :]
            * (v.T @ u)
            / (np.sum(v * v, 0)[None, :] + len(v) * GRID[:, None])
        ).ravel()
    # Solve in the training Gram matrix. Predictions for all penalties at once.
    inv = np.linalg.solve(
        v @ v.T + len(v) * GRID[:, None, None] * np.eye(len(v)),
        np.broadcast_to(u, (len(GRID), len(v)))[:, :, None],
    )
    return offset[test] + (inv[:, :, 0] @ v) @ z[test]


def fit(x, y, s, kind, test):
    keep = np.arange(len(y)) != test
    if kind == "status":
        return s[test] * np.mean(s[keep] * y[keep])
    err = []
    for inner in np.flatnonzero(keep):
        train = keep & (np.arange(len(y)) != inner)
        err.append((candidates(x, y, s, train, inner, kind) - y[inner]) ** 2)
    best = np.argmin(np.sum(err, axis=0))
    return candidates(x, y, s, keep, test, kind)[best]


def models(x, y, s, full=True):
    names = ["status", "joint"]
    if full:
        names += ["panel", "single", "partial"]
    out = {
        key: np.array([fit(x, y, s, key, i) for i in range(len(y))]) for key in names
    }
    if full:
        out["zero"] = np.zeros(len(y))
    return out


def run(cache, download=False):
    if sha256((HERE / "CLONES.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    x, y, seen = contrasts(fetch(cache, download))
    if (
        sha256((HERE / "MISSING.md").read_bytes()).hexdigest()
        != "1b25136fd0ba5473ed5c686118c05899329a69d8a9dd556dcb3eae90b1098d20"
    ):
        raise ValueError("missingness rule")
    if not np.isfinite(x[:, :12]).all():
        raise ValueError("incomplete first 12 markers")
    return {
        "primary": score(np.nan_to_num(x, nan=0.0), y, seen),
        "complete": score(x[:, :12], y, seen),
    }


def score(x, y, seen):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite value")
    n = len(y)
    s = np.ones(n)
    pred = models(x, y, s)
    loss = {k: (p - y) ** 2 for k, p in pred.items()}
    metrics = {
        k: {
            "mse": np.mean(loss[k]),
            "mae": np.mean(abs(p - y)),
            "order": int((p * y > 0).sum()),
        }
        for k, p in pred.items()
    }
    weights = np.random.default_rng(24162).multinomial(n, np.full(n, 1 / n), 10000)
    swaps = [
        models(x, y, np.array(signs), False) for signs in product((-1, 1), repeat=n)
    ]
    refits = []
    for i in range(n):
        keep = np.arange(n) != i
        refits.append(
            {
                k: np.mean((p - y[keep]) ** 2)
                for k, p in models(x[keep], y[keep], s[keep]).items()
            }
        )
    tests = {}
    for name, ref in [("joint", "panel"), ("status", "panel"), ("status", "zero")]:
        g = np.array([100 * (1 - r[name] / r[ref]) for r in refits])
        tests[name + "_vs_" + ref] = {
            "gain": 100 * (1 - loss[name].mean() / loss[ref].mean()),
            "interval": np.percentile(
                100 * (1 - weights @ loss[name] / (weights @ loss[ref])), [2.5, 97.5]
            ).tolist(),
            "refit_range": [g.min(), g.max()],
            "reassignments_at_least_as_good": sum(
                int(np.mean((p[name] - y) ** 2) <= loss[name].mean() + 1e-10)
                for p in swaps
            ),
        }
    fixed = y[seen].mean()
    truth = y[~seen]
    mse = np.mean((fixed - truth) ** 2)
    unseen = {
        "donors": len(truth),
        "correct": int((fixed * truth > 0).sum()),
        "mse": mse,
        "zero_mse": np.mean(truth**2),
        "reassignments_at_least_as_good": sum(
            int(np.mean((fixed * np.array(signs) - truth) ** 2) <= mse + 1e-10)
            for signs in product((-1, 1), repeat=len(truth))
        ),
    }
    return {
        "plan": PLAN,
        "digest": SHA,
        "donors": n,
        "mean_difference": y.mean(),
        "ties": int((y == 0).sum()),
        "positive": int((y > 0).sum()),
        "scores": metrics,
        "comparisons": tests,
        "four_unseen": unseen,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run(args.cache, args.download)
    if args.check:
        from ..clocklink.replay import compare_json

        compare_json(
            json.loads(json.dumps(out, allow_nan=False)),
            json.loads((HERE / "clones.json").read_text()),
        )
        print(
            "Six same-donor contrasts, controls and all status reassignments reproduced."
        )
    else:
        print(json.dumps(out, allow_nan=False, indent=2))
