"""Same model specification in grouped cross-validation and external comparisons."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_rearrangement import split
from biotwinbench.simulators.telomere_respiratory import loss

from . import robust, sources, transfer
from .evaluate import clean, gain

LOCK = "cac71189a4c50c28f6a2d6d791de73e4d83948b34df40ccd8689bf2002614d26"


def compare(st, seed=29552, rng=None):
    i, j = st.i, st.j
    parts = list(robust.blocks(split(st.n, seed), i, j))
    w, v = st.sample(rng)

    def err(x):
        q = robust.score(x, 0.3, w, i, j, parts)
        return float(np.average(loss(q), weights=v))

    base = err(st.z[:, :8])
    link = err(np.column_stack([st.z[:, :8], st.z[:, -1]]))
    return {
        "base": base,
        "link": link,
        "main": gain(link, base),
        "chance": gain(link, np.log(2)),
    }


def run(folder):
    if sha256((sources.HERE / "MATCH.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed plan")
    groups = {k: transfer.Group(v) for k, v in transfer.load(folder).items()}
    st = groups.pop("spain")
    rng = np.random.default_rng(2612)
    slots = [compare(st, seed) for seed in range(910, 930)]
    res = [compare(st, rng=rng) for _ in range(500)]
    # Independent computation on the original linear scale using explicit pairs.
    b = st.fit(0.3, None)
    out = {}
    for k, t in groups.items():
        y = t.z @ b[:, :2]
        prob = np.exp(-np.logaddexp(0, y[t.j] - y[t.i]))
        base, link = -np.mean(np.log(prob), axis=0)
        out[k] = {
            "base": base,
            "link": link,
            "main": gain(link, base),
            "chance": gain(link, np.log(2)),
        }
    return clean(
        {
            "plan": LOCK,
            "spain": compare(st),
            "draws": slots,
            "ranges": {
                k: np.quantile([u[k] for u in res], [0.025, 0.975])
                for k in ["main", "chance"]
            },
            "other": out,
        }
    )
