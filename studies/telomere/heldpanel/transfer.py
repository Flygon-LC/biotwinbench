"""Rank transfer to independent tumor studies. Activity and RNA stay separate."""

import json
from hashlib import sha256

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators import telomere_external as prior
from biotwinbench.simulators.telomere_heldpanel import SUBSETS, fit, folds

from . import sources
from .evaluate import HERE, bootstrap, describe, gain, info, ranges


def liposarcoma():
    data = (HERE / "lipo.json").read_bytes()
    if (
        sha256(data).hexdigest()
        != "a29d9c8cb9aa577f63fa53c7bd7258808c1fd4ea08f5ee48547ae23aead4bb00"
    ):
        raise ValueError("Unexpected rank summary")
    codes = json.loads(data)
    calls = np.array(list(codes["per_rank_codes"]), int)
    if (
        len(calls) != 26
        or calls.min() < 0
        or calls.max() > 3
        or codes["ties_with_previous_zero_based"]
    ):
        raise ValueError("Unexpected codes")
    return np.column_stack([np.arange(len(calls)), calls // 2]), (calls % 2).astype(
        float
    )


def transform(x, binary):
    first = prior.sim.percentiles(x[:, 0])
    second = x[:, 1] if binary else prior.sim.percentiles(x[:, 1])
    return np.column_stack([first, second])


def transfer(x, y, target, binary):
    a, b = transform(x, binary), transform(target, binary)
    p = {"prevalence": np.full(len(b), y.mean())}
    for k, subset in SUBSETS.items():
        p[k] = fit(a[:, subset], y).predict(b[:, subset])
    return p


def uncertainty(y, groups, p, seed=6971, reps=4000):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == k) for k in ids]
    counts = np.array([len(m) for m in members])
    draws = rng.integers(len(ids), size=(reps, len(ids)))
    if np.all(counts == 1):
        idx = np.array(members).ravel()[draws]
    else:
        idx = [np.concatenate([members[z] for z in draw]) for draw in draws]
    result = {}
    for k in p:
        gains = []
        diffs = []
        if k == "both":
            continue
        for sample in idx:
            yy = y[sample]
            a, b = p[k][sample], p["both"][sample]
            gains.append(gain(np.mean((a - yy) ** 2), np.mean((b - yy) ** 2)))
            if 0 < yy.sum() < len(yy):
                # paired rank difference, including ties
                diffs.append(
                    (rankdata(b) - rankdata(a)) @ yy / (yy.sum() * (len(yy) - yy.sum()))
                )
        result[k] = {
            "gain": ranges(gains),
            "auc_difference": ranges(diffs),
            "auc_draws": len(diffs),
        }
    return result


def report(x, y, target, labels, groups, binary):
    pred = transfer(x, y, target, binary)
    result = describe(labels, pred)
    result["units"] = len(np.unique(groups))
    result["training"] = {"n": len(y), "positive": int(y.sum())}
    result["oracle"] = info(labels, np.full(len(labels), labels.mean()))
    result["paired"] = uncertainty(labels, groups, pred)
    result["passed"] = all(
        result["gain"][k] > 5
        and result["paired"][k]["gain"][0] > 0
        and result["models"]["both"]["auc"] > result["models"][k]["auc"]
        for k in ("activity", "content")
    )
    return result


def within(x, y, g):
    out = {k: np.empty(len(y)) for k in ("prevalence", *SUBSETS)}
    for _, train, test in folds(g):
        for k, p in transfer(x[train], y[train], x[test], False).items():
            out[k][test] = p
    scores = describe(y, out)
    scores["paired"] = bootstrap(y, out, g, 29639)
    return scores


def first(patients):
    return np.unique(patients, return_index=True)[1]


def frozen(x, y):
    p = prior.frozen(x[:, 0])
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "score": info(y, p),
        "oracle": info(y, np.full(len(y), y.mean())),
    }


def run(folder, download=False):
    x, y, g, flags, _ = sources.load(folder, download)
    valid = ~flags.any(axis=1)
    act, rna = sources.extra(folder, download)
    dest, labels = liposarcoma()
    r = {"plan": sha256((HERE / "TRANSFER.md").read_bytes()).hexdigest()}
    for key, threshold in [("direct", act != "Negative"), ("high", act == "Positive")]:
        a = np.column_stack([x[:, 0], threshold])
        r[key] = report(a[valid], y[valid], dest, labels, np.arange(len(labels)), True)
    keep = valid & np.isfinite(rna)
    a = np.column_stack([x[:, 0], rna])[keep]
    r["rna_source"] = within(a, y[keep], g[keep])
    target, t, id_num = sources.tumors(folder, download)
    idx = first(id_num)
    r["frozen"] = frozen(target[idx], t[idx])
    ok = np.isfinite(target[:, 1])
    target, t, id_num = target[ok], t[ok], id_num[ok]
    idx = first(id_num)
    r["rna"] = report(a, y[keep], target[idx], t[idx], id_num[idx], False)
    r["rna_all"] = report(a, y[keep], target, t, id_num, False)
    return r
