"""Independent sample splits of homologous repeat-similarity features."""

from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_repeat import equal_groups, gain

from .sources import HERE

PLAN = "b52f2b7ae7fd601af89df21e4a9d7e54ae05896b0b1e99085d8cfdf2bcd8b401"
PENALTIES = (0.01, 0.1, 1.0, 10.0)


def features(arms, mask, signs, t):
    """Rebuild all similarities to the training pool. Always exclude both self copies."""
    records = []
    for (ids, y, other), matrix in arms:
        n = len(ids)
        train = mask[ids]
        if train.sum() < 8:
            continue
        sim = matrix[t].reshape(n, 2, n, 2)[:, :, train, :].astype(float)
        ok = np.isfinite(sim).all((1, 3)) & (ids[:, None] != ids[train])
        use = ok.sum(1) >= 8
        if not use.any():
            continue
        sim = np.where(ok[:, None, :, None], sim, np.nan)[use]
        tech = np.column_stack(
            [
                v[:, 0] - v[:, 1]
                for v in [
                    np.nanmean(sim, (2, 3)),
                    np.nanstd(sim, (2, 3)),
                    np.nanmax(sim, (2, 3)),
                    np.nanquantile(sim, 0.75, axis=(2, 3)),
                ]
            ]
        )
        h = signs[:, ids[train]] * y[train]
        cols = []
        for power in [1, 8]:
            s = np.nan_to_num(sim) ** power
            raw = s[:, 0, :, 0] + s[:, 1, :, 1] - s[:, 0, :, 1] - s[:, 1, :, 0]
            weights = raw / np.maximum(np.abs(raw).sum(axis=1, keepdims=True), 1e-30)
            cols.append(h @ weights.T)
        x = np.concatenate(
            [np.broadcast_to(tech, (len(signs), *tech.shape)), np.stack(cols, axis=2)],
            axis=2,
        )
        records.append((x, ids[use], y[use], other[use]))
    return tuple(
        np.concatenate(z, axis=1 if i == 0 else 0)
        for i, z in enumerate(zip(*records, strict=True))
    )


def paths(data, train, test, signs, ncols):
    x, ids, y, _ = data
    take = train[ids]
    w = equal_groups(ids[take]).mean(0)
    u = x[:, take, :ncols]
    v = signs[:, ids[take]] * y[take]
    scale = np.maximum(np.sqrt(np.einsum("ijk,j->ik", u * u, w)), 1e-9)
    z = u / scale[:, None, :]
    design = z.transpose(0, 2, 1) * w
    gram = design @ z
    rhs = (design @ v[:, :, None])[:, None, :, :]
    b = np.linalg.solve(
        gram[:, None, :, :]
        + np.eye(ncols) * np.asarray(PENALTIES)[None, :, None, None],
        rhs,
    )
    pred = (x[:, test, :ncols] / scale[:, None, :]) @ b[:, :, :, 0].transpose(0, 2, 1)
    return np.concatenate([pred, np.zeros((*pred.shape[:2], 1))], axis=-1)


def keep_samples(ids, mask):
    eligible = np.bincount(ids[mask], minlength=ids.max() + 1) >= 3
    return mask & eligible[ids]


def forecast(status, arms, t, repeats=39):
    rng = np.random.default_rng(53100)
    reference = status == 0
    signs = np.ones((1 + repeats, len(status)))
    signs[1:, reference] = rng.choice([-1, 1], (repeats, reference.sum()))
    split = np.full(len(status), -1)
    split[rng.permutation(np.flatnonzero(reference))] = np.arange(reference.sum()) % 5
    losses = {4: [], 6: []}
    for fold in range(5):
        train = reference & (split != fold)
        data = features(arms, train, signs, t)
        _, ids, y, _ = data
        test = keep_samples(ids, split[ids] == fold)
        w = equal_groups(ids[test])
        for n, store in losses.items():
            pred = paths(data, train, test, signs, n)
            err = pred - (y[test] * signs[:, ids[test]])[:, :, None]
            store.append(w @ (err * err))
    data = features(arms, reference, signs, t)
    test = status[data[1]] > 0
    estimates = []
    for n, store in losses.items():
        best = np.argmin(np.concatenate(store, axis=1).mean(1), axis=1)
        allpaths = paths(data, reference, test, signs, n)
        estimates.append(allpaths[np.arange(len(best)), :, best])
    return data[1][test], data[2][test], data[3][test], estimates


def metrics(y, ids, tech, link):
    g = equal_groups(ids)
    draws = np.random.default_rng(53200).multinomial(
        len(g), np.ones(len(g)) / len(g), 10000
    ) / len(g)
    null = g @ (y * y)
    err = g @ ((link - y) ** 2).T
    ref = g @ ((tech - y) ** 2).T
    change = 100 * (1 - err.mean(0) / ref.mean(0))
    return {
        "samples": len(g),
        "ends": len(y),
        "vs_zero": gain(null, err[:, 0], draws),
        "vs_fit": gain(ref[:, 0], err[:, 0], draws),
        "control_vs_zero": gain(null, ref[:, 0], draws),
        "shuffled_percentiles": np.percentile(change[1:], [5, 50, 95]).tolist(),
        "shuffled_as_good": int(np.sum(change[1:] >= change[0])),
        "shuffled_runs": len(change) - 1,
        "rmse": [np.sqrt(v.mean()) for v in (null, ref[:, 0], err[:, 0])],
    }


def run(status, arms):
    if sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed transfer plan")
    result = {}
    passed = True
    for t, length in enumerate([200, 500]):
        ids, y, other, (tech, link) = forecast(status, arms, t)
        panel = {}
        for k, name in [(1, "nanopore"), (2, "fiber")]:
            for obs, target in [("assembly", y), ("reads", other)]:
                keep = keep_samples(ids, (status[ids] == k) & np.isfinite(target))
                r = metrics(target[keep], ids[keep], tech[:, keep], link[:, keep])
                panel[name + "_" + obs] = r
                for comp in ("vs_zero", "vs_fit"):
                    v, lo, _ = r[comp]
                    passed = passed and (v >= 1 and lo > 0 if t == 0 else v > 0)
                passed = passed and r["vs_fit"][0] > r["shuffled_percentiles"][1]
        result[str(length)] = panel
    return {"plan": PLAN, "passed": bool(passed), "panels": result}
