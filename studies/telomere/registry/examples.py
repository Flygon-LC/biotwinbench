"""Show two possible tables with identical two-variable summaries in each lab."""

import numpy as np

from biotwinbench.simulators.telomere_registry import loss, rates
from studies.telomere.registry.replay import flat, skill


def examples(t):
    train, test = t[:, 0], t[:, 1]
    f = test[:, 0, 0, 0]
    events = test[:, 0, :, 1].sum(1)
    k = test[:, 0, 0, 1]
    joint = loss(flat(test), rates(flat(train)))
    diag = loss(test.sum(2), rates(train.sum(2)))
    gains = skill(joint, diag)
    paths = []
    for a, b in np.unique(np.column_stack((f, events)), axis=0):
        ix = np.where((f == a) & (events == b))[0]
        if len(ix) < 3 or min(gains[ix]) >= 0 or max(gains[ix]) <= 0:
            continue
        # Favor balanced hypothetical examples with no empty strata and no tiny observed counts.
        block = t[ix]
        room = np.minimum(block[..., 1], block[..., 0] - block[..., 1])
        n, e = block[..., 0], block[..., 1]
        monotone = (e[:, :, :, 0] * n[:, :, :, 1] >= e[:, :, :, 1] * n[:, :, :, 0]).all(
            (1, 2)
        )
        ok = ix[(room.min(axis=(1, 2, 3)) >= 5) & monotone]
        if len(ok) < 3 or min(gains[ok]) >= 0 or max(gains[ok]) <= 0:
            continue
        path = ok[np.argsort(k[ok])]
        paths.append((np.ptp(gains[ok]), path))
    ix = max(paths, key=lambda pair: pair[0])[1]
    if not np.all(diag[ix] == diag[ix[0]]):
        raise ValueError("baseline changed")
    return {
        "known_diagnosis_brier": diag[ix[0]],
        "baseline": t[ix[0]].tolist(),
        "cases": [
            {"short_events": int(k[j]), "joint": joint[j], "gain": gains[j]} for j in ix
        ],
    }


def shape(t):
    from biotwinbench.simulators.telomere_registry import conditional_tail, shared_fit

    n, e = t[..., 0], t[..., 1]
    shape = (n > 0).all(axis=(1, 2, 3)) & (
        e[:, :, :, 0] * n[:, :, :, 1] >= e[:, :, :, 1] * n[:, :, :, 0]
    ).all(axis=(1, 2))
    thick = shape & (np.minimum(e, n - e).min(axis=(1, 2, 3)) >= 5)
    out = {}
    for name, i in [("replication", 0), ("discovery", 1)]:
        a, b = t[:, i], t[:, 1 - i]
        p = rates(a.sum(2))
        q = rates(a.sum(1))
        y = flat(b)
        d = loss(b.sum(2), p)
        m = loss(b.sum(1), q)
        s = loss(y, np.clip(flat_feature(shared_fit(a)), 0, 1))
        j = loss(y, rates(flat(a)))
        marker = a.sum(1)
        raw = marker[:, :, 1] / marker[:, :, 0]
        avg = loss(y, flat_feature(0.5 * p[:, :, None] + 0.5 * raw[:, None, :]))
        smooth = loss(y, flat_feature(0.5 * p[:, :, None] + 0.5 * q[:, None, :]))
        tail = conditional_tail(b)
        out[name] = {}
        for k, keep in [
            ("all", np.ones(len(t), bool)),
            ("shape", shape),
            ("thick", thick),
        ]:
            out[name][k] = {
                "n": int(keep.sum()),
                "max_tail": max(tail[keep]),
                "min_gain": {
                    model: min(skill(err[keep], d[keep]))
                    for model, err in [
                        ("marker", m),
                        ("joint", j),
                        ("shared", s),
                        ("average", avg),
                        ("smoothed", smooth),
                    ]
                },
            }
    return out


def flat_feature(x):
    return x.reshape(len(x), 4)
