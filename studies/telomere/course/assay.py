"""Censoring, scale and healthy reference sensitivity for the same German cohort."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_course import (
    cox_scores,
    event_curves,
    followup,
    project,
    shortness,
)
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, bounds
from .sources import DE, load

PLAN = "3bb051f497ef4534d0816cbbd2bfba737b6e41f8a8c12c8f704bf884eee83572"
MONTHS = np.arange(36, 121, 12)
MODES = ("clinical", "fixed", "split", "flex", "votes", "rank", "adjusted")


def inputs(folder):
    import openpyxl

    cohort = load(folder)
    wb = openpyxl.load_workbook(
        Path(folder).expanduser() / DE, read_only=True, data_only=True
    )
    try:
        rows = list(wb["Cross-sectional"].values)[1:]
    finally:
        wb.close()
    healthy = np.array(
        [[r[8], r[9] == "Female", *r[1:4]] for r in rows if r[7] == "Healthy"], float
    )
    rr = [r for r in rows if r[7] == "RRMS"]
    paired = np.array(
        [r[1:7] for r in rr if all(isinstance(t, (int, float)) for t in r[4:7])]
    )
    if healthy.shape != (60, 5) or not np.array_equal(
        [r[1:4] for r in rr], cohort.ratios
    ):
        raise ValueError("Reference count or alignment")
    return (
        cohort,
        healthy,
        {
            "n": len(paired),
            "changed": int(
                np.sum((paired[:, :3].mean(1) < 1) != (paired[:, 3:].mean(1) < 1))
            ),
        },
    )


def terms(x, r, h, perm=None):
    a = r.mean(1)
    q = h[:, 2:].mean(1)
    ref = h[:, :2] if perm is None else h[perm, :2]
    return {
        "adjusted": shortness(q, ref, a, x[:, :2]),
        "rank": shortness(q, ref, a, x[:, :2], adjust=False),
        "votes": np.mean(r < 1, axis=1),
        "flex": np.column_stack([a, a * a, a * x[:, 0]]),
    }


def folds(record, multiplicity):
    group, held = np.nonzero(multiplicity)
    w = multiplicity[group].copy()
    w[np.arange(len(held)), held] = 0
    actual, known, survival = followup(record, w, held, MONTHS)
    raw = known * multiplicity[group, held, None]
    valid = ~np.any(known & (survival <= 0), axis=1)
    valid_group = np.bincount(group, weights=~valid, minlength=len(multiplicity)) == 0
    weights = np.divide(raw, survival, out=np.zeros_like(survival), where=survival > 0)

    def reduce(v):
        out = np.zeros((len(multiplicity), len(MONTHS)))
        np.add.at(out, group, v)
        return out

    denom = reduce(weights)
    valid_group &= (denom > 0).all(1)

    def loss(pred, weighted=True):
        factors = weights if weighted else raw
        scale = denom if weighted else reduce(raw)
        return reduce(factors * (pred - actual) ** 2) / np.where(scale > 0, scale, 1)

    return group, held, w, actual, known, valid_group, loss


def curves(x, a, record, extra, mode, group, held, w):
    if mode in extra:
        col = extra[mode]
        if col.ndim == 2:
            col = col[:, :, None]
        x = np.concatenate(
            (np.broadcast_to(x, (len(group), *x.shape)), col[group]), axis=2
        )
        mode = "clinical"
    eta = cox_scores(x, a, record, w, mode)
    return event_curves(record, w, eta, held, MONTHS)


def evaluation(x, r, h, record):
    a = r.mean(1)
    feats = terms(x, r, h)
    group, held, w, y, k, valid, loss = folds(record, np.ones((1, len(a))))
    if not valid.all():
        raise ValueError("Missing censoring support")
    bundle = {key: v[None] for key, v in feats.items()}
    preds = {m: curves(x, a, record, bundle, m, group, held, w) for m in MODES}
    status = k[:, -1]
    idx = np.r_[np.where(status)[0], np.where(~status)[0]]
    out = {}
    for m, p in preds.items():
        if m in feats:
            design = np.column_stack([x, feats[m]])
            selection = project(design, status.astype(float), a, mode="clinical")
        else:
            selection = project(x, status.astype(float), a, mode=m)
        heldout = loss(p)[0]
        out[m] = {
            "weighted": heldout.tolist(),
            "mean": heldout.mean(),
            "unweighted": loss(p, False).mean(),
            "selection": np.mean((selection - status) ** 2),
            "completion": bounds(y[status, -1], preds["clinical"][idx, -1], p[idx, -1]),
        }
    return out


def shuffle(x, r, h, record):
    rng = np.random.default_rng(8128833)
    a = r.mean(1)
    perms = np.vstack(
        [np.arange(len(h)), rng.permuted(np.tile(np.arange(len(h)), (999, 1)), axis=1)]
    )
    scores = []
    for batch in np.array_split(perms, 50):
        group, held, w, _, _, _, loss = folds(record, np.ones((len(batch), len(a))))
        extra = {
            "adjusted": np.stack([terms(x, r, h, perm)["adjusted"] for perm in batch])
        }
        pred = curves(x, a, record, extra, "adjusted", group, held, w)
        scores.extend(loss(pred).mean(1))
    return np.mean(np.array(scores[1:]) > scores[0] + 1e-12)


def refit(x, r, h, record, reps=2000):
    rng = np.random.default_rng(20261226)
    n = len(x)
    wt = rng.multinomial(n, np.ones(n) / n, size=reps)
    good = (wt[:, record[:, 1] == 1] > 0).sum(1) >= 2
    ht = rng.integers(len(h), size=(reps, len(h)))
    scores = {m: [] for m in MODES}
    for batch in np.array_split(np.where(good)[0], max(1, reps // 30)):
        group, held, w, _, _, valid, loss = folds(record, wt[batch])
        if not valid.any():
            continue
        pool = [terms(x, r, h[i]) for i in ht[batch]]
        extra = {key: np.stack([z[key] for z in pool]) for key in pool[0]}
        for m in MODES:
            pred = curves(x, r.mean(1), record, extra, m, group, held, w)
            scores[m].extend(loss(pred)[valid].mean(1))
    target = np.array(scores["adjusted"])

    def summary(v):
        return {
            "interval": np.quantile(v, [0.025, 0.5, 0.975]).tolist(),
            "positive": np.mean(v > 0),
        }

    return {
        "n": len(target),
        "adjusted": {
            m: summary(np.array(v) - target)
            for m, v in scores.items()
            if m != "adjusted"
        },
        "clinical": {
            m: summary(np.array(scores["clinical"]) - np.array(v))
            for m, v in scores.items()
            if m != "clinical"
        },
    }


def run(x, r, h, record):
    main = evaluation(x, r, h, record)
    single = [
        evaluation(x, r[:, i : i + 1], h[:, [0, 1, 2 + i]], record) for i in range(3)
    ]
    scale = {}
    for i in range(90, 111):
        factor = i / 100
        shifted = h.copy()
        shifted[:, 2:] *= factor
        v = evaluation(x, r * factor, shifted, record)
        if abs(v["adjusted"]["mean"] - main["adjusted"]["mean"]) > 1e-10:
            raise ValueError("Scale changed reference")
        scale[str(i)] = {
            "changed": int(np.sum((r.mean(1) < 1) != (r.mean(1) * factor < 1))),
            "mean": {k: a["mean"] for k, a in v.items()},
        }
    ref = refit(x, r, h, record)
    worse = shuffle(x, r, h, record)
    ok = (
        all(v["interval"][0] > 0 for v in ref["adjusted"].values())
        and all(
            v["adjusted"]["mean"] < v[m]["mean"]
            for v in single
            for m in MODES
            if m != "adjusted"
        )
        and worse >= 0.95
        and main["adjusted"]["completion"][0] > 0
    )
    return {
        "mean_run": main,
        "single": single,
        "scale": scale,
        "refit": ref,
        "shuffled_worse": worse,
        "passed": bool(ok),
    }


def analyze(folder):
    d, h, repeats = inputs(folder)
    return dict(
        plan=PLAN,
        technical_repeat=repeats,
        run_disagreements=int(np.sum((d.ratios < 1).any(1) & (d.ratios >= 1).any(1))),
        **{
            k: run(d.clinical, d.ratios, h, getattr(d, k))
            for k in ("progression", "relapse")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "ASSAY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    report = json.dumps(clean(analyze(args.folder)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "assay.json").read_text() != report:
            raise SystemExit("Assay check mismatch")
        print("Assay reference and incomplete follow-up checks matched.")
    else:
        print(report, end="")
