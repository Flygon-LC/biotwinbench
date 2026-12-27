"""Equal-weight averaging of all 21 early-history training partitions."""

from hashlib import sha256

import numpy as np

from .repeat import HERE, m, panel, read, terms, truth

PLAN = "0b20bc8be525bddb26a7d4949ab4096150beaa36a30a185f17d94a4ccd3f793d"
NAMES = ("history", "identity", "linked")
BASE = {"identity": "history", "linked": "identity"}


def ensemble(a, b, z, omit=-1):
    u, v = a.designs(z, True), b.designs(z, True)
    y = truth(a, "change")
    w = a.weights(np.arange(a.size) != omit)
    pred, choice = {}, {}
    for k in NAMES:
        values = []
        picks = []
        for seed in range(6001, 6022):
            fixed = (np.random.default_rng(seed).permutation(a.size) % 5)[a.person]
            p, j = m.predict(u[k], v[k], y, a.person, w, seed, fixed)
            values.append(p)
            picks.append(j)
        pred[k] = np.mean(values, axis=0)
        choice[k] = np.bincount(picks, minlength=13) / 21
    return pred, choice


def refit(a, b, z, choice, count):
    u, v = a.designs(z, True), b.designs(z, True)
    w, y = a.weights(count), truth(a, "change")
    rows = np.arange(len(a.person) + len(b.person)) >= len(a.person)
    out = {}
    for k in NAMES:
        both = tuple(
            np.vstack([x, t]) if x is not None else None
            for x, t in zip(u[k], v[k], strict=True)
        )
        out[k] = m.path(both, y, w, rows) @ choice[k]
    return out


def errors(b, pred, counts=None):
    w = b.weights(counts)
    return {
        k: np.bincount(b.person, w * (v - truth(b, "change")) ** 2)
        for k, v in {"zero": 0.0, **pred}.items()
    }


def gains(parts):
    return {
        k: float(100 * (1 - parts[k].sum() / parts[v].sum())) for k, v in BASE.items()
    }


def build(folder, download=False):
    if sha256((HERE / "POOL.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    keys, z, people = read(folder, download)
    a, b = [panel(r, keys) for r in people]
    t = terms(a, b, z, 6001)
    (j,) = np.flatnonzero((t[:, :-1, 0] - t[:, :-1, 1]).max(0) < 0)
    choices = []
    deleted = []
    d = {"plan": PLAN}
    sites = ("us", "italy")
    for site, q, r, i, h in [
        ("us", a, b, j, j - a.size),
        ("italy", b, a, j - a.size, j),
    ]:
        pred, choice = ensemble(q, r, z)
        choices.append(choice)
        ack = refit(q, r, z, choice, np.ones(q.size))
        for k in NAMES:
            np.testing.assert_allclose(ack[k], pred[k], atol=1e-9)
        parts = errors(r, pred)
        reduced = ensemble(q, r, z, i)[0]
        d[site] = {
            "gain": gains(parts),
            "reduced": gains(
                errors(r, reduced, (np.arange(r.size) != h).astype(float))
            ),
            "mse": {k: float(e.sum()) for k, e in parts.items()},
            "mae": {
                k: float(r.weights() @ abs(v - truth(r, "change")))
                for k, v in {"zero": 0.0, **pred}.items()
            },
            "better": {k: int((parts[k] < parts[v]).sum()) for k, v in BASE.items()},
        }
        deleted.append(
            {
                k: 100 * (1 - (parts[k].sum() - parts[k]) / (parts[v].sum() - parts[v]))
                for k, v in BASE.items()
            }
        )
    rng = np.random.default_rng(2600)
    boot = []
    for _ in range(500):
        counts = [
            np.bincount(rng.integers(q.size, size=q.size), minlength=q.size)
            for q in (a, b)
        ]
        boot.append(
            [
                gains(errors(r, refit(q, r, z, choices[i], counts[i]), counts[1 - i]))
                for i, (q, r) in enumerate(((a, b), (b, a)))
            ]
        )
    d["joint"] = {}
    for k in BASE:
        both = (deleted[0][k][:, None] + deleted[1][k][None, :]) / 2
        draws = np.array([[x[k], y[k]] for x, y in boot])
        for i, site in enumerate(sites):
            d[site].setdefault("interval", {})[k] = np.percentile(
                draws[:, i], [2.5, 97.5]
            ).tolist()
            d[site].setdefault("worst", {})[k] = float(deleted[i][k].min())
        d["joint"][k] = {
            "interval": np.percentile(draws.mean(1), [2.5, 97.5]).tolist(),
            "worst": float(both.min()),
            "losses": int((both < 0).sum()),
            "total": int(both.size),
        }
    return d
