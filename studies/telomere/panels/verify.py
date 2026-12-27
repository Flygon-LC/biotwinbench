"""Recheck assay agreement, all main Brier scores, ranks and loss with a separate optimizer."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

from studies.telomere.panels.sources import load


def design(rows, v):
    age, stage, amp = rows[:, :3].T
    baseline = np.column_stack(
        [
            age >= 548,
            np.log1p(age),
            amp,
            amp * 0 + ((age >= 548) & (stage == 4)),
            stage == 2,
            stage == 3,
            stage == 4,
            stage == 5,
        ]
    )

    def panel(s):
        return np.array([v[k] for k in s.split()]).T

    grow = panel("TOP2A AURKA CDK2 BIRC5 FOXM1 CCNB1 CCNA2 CDC20")
    extra = panel("CD3D CD8A ALK CD163 CD68 LDHA")
    tel = panel("ACD DKC1 ATRX DAXX")
    replication = panel("BRCA1 FANCM BLM")
    gap = replication.mean(axis=1)
    other = panel("TERT POLD1 POLE") if "TERT" in v else None
    growth = np.c_[baseline, grow.mean(1) ** 2, grow.mean(1) * amp, grow]
    with_both = np.c_[growth, tel, replication]
    linked = np.c_[
        with_both, gap * (v["DKC1"] + v["ACD"]) / 2, gap * (v["ATRX"] + v["DAXX"]) / 2
    ]
    matrices = {
        "clinical": baseline,
        "growth": growth,
        "ends": np.c_[growth, tel],
        "stress": np.c_[growth, replication],
        "add": with_both,
        "linked": linked,
        "expanded": np.c_[growth, extra],
        "expanded_link": np.c_[linked, extra],
    }
    if other is not None:
        matrices.update(
            three=np.c_[growth, other],
            product=np.c_[growth, other, v["TERT"] * other[:, 1:].mean(1)],
        )
    return matrices


def subset(x, split=None):
    i = []
    y = []
    for j, (age, stage, amp, time, status, fold) in enumerate(x):
        if split and split != fold:
            continue
        if not np.isfinite([age, stage, amp, time, status]).all():
            continue
        if time < 1095 and not status:
            continue
        i.append(j)
        y.append(int(status and time <= 1095))
    return np.array(i), np.array(y)


def check(source, target, scores, dev=False):
    x, a = source
    z, b = target
    i, y = subset(x, 1 if dev else None)
    j, t = subset(z, 2 if dev else None)
    diffs = []
    for k, m in scores.items():
        raw = a[k][i]
        mean = raw.mean(0)
        d = raw.std(0)
        d[d == 0] = 1
        inputs = (raw - mean) / d

        def objective(v, x=inputs, y=y):
            u = v[0] + x @ v[1:]
            p = expit(u) - y
            return np.mean(np.logaddexp(0, u) - y * u) + 0.015 * v[1:] @ v[1:], np.r_[
                p.mean(), x.T @ p / len(y) + 0.03 * v[1:]
            ]

        res = minimize(
            objective,
            np.zeros(len(d) + 1),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-10, "ftol": 1e-15},
        )
        if max(abs(res.jac)) > 1e-6:
            raise ArithmeticError("optimizer")
        v = res.x
        eta = v[0] + ((b[k][j] - mean) / d) @ v[1:]
        pos = eta[t == 1, None] - eta[t == 0]
        stats = [
            np.mean((expit(eta) - t) ** 2),
            np.mean(np.logaddexp(0, eta) - eta * t),
            np.mean((pos > 0) + 0.5 * (pos == 0)),
        ]
        if (m["n"], m["events"]) != (len(t), sum(t)):
            raise ValueError("denominator mismatch")
        diffs.extend(
            abs(r - m[name])
            for r, name in zip(stats, ["brier", "log_loss", "auc"], strict=True)
        )
    return diffs


def residual(a, y, b, t):
    # Tall augmented system, independent of the production precision-matrix trick.
    avg = a.mean(0)
    scale = a.std(0)
    scale[scale < 1e-10] = 1
    m = np.vstack([(a - avg) / scale, np.eye(a.shape[1]) * np.sqrt(0.1 * len(a))])
    rhs = np.r_[y - y.mean(), np.zeros(a.shape[1])]
    w = np.linalg.lstsq(m, rhs, rcond=None)[0]
    return np.mean(((b - avg) / scale @ w + y.mean() - t) ** 2)


def audit_mask(src, dst, m):
    names = m["genes"]
    out = []

    def split(group):
        rows, g = group
        ok = np.isfinite(rows[:, :3]).all(1)
        return design(rows, g)["expanded"][ok], np.stack(
            [g[k][ok] for k in names], axis=1
        )

    a, y = split(src)
    b, t = split(dst)
    for k in ["own", "full"]:
        for j in range(7):
            cols = [
                i for i in range(7) if i != j and (k == "full" or (i < 4) == (j < 4))
            ]
            e = residual(np.c_[a, y[:, cols]], y[:, j], np.c_[b, t[:, cols]], t[:, j])
            out.append(abs(e - m["scores"][k]["mse"][j]))
    return out


def audit_pair(root, train):
    from studies.telomere.panels.pair import external

    tests = external(root)
    scores = json.loads(Path(__file__).with_name("pair.json").read_text())
    d = []
    for name, g in train.items():
        r = scores[name]
        for k, h in tests.items():
            for j, v in enumerate(["ATRX", "FANCM"]):
                partner = ["FANCM", "ATRX"][j]
                for label in ["ref", "linked", "broad", "broad_linked", "alone"]:
                    features = [] if label == "alone" else scores["controls"].copy()
                    if label.startswith("broad"):
                        features += r["selected"][j]
                    if label.endswith("linked") or label == "alone":
                        features.append(partner)
                    if v in features or len(features) != len(set(features)):
                        raise ValueError("leaking input")
                    a, b = [
                        np.stack([data[f] for f in features], axis=1) for data in (g, h)
                    ]
                    d.append(abs(residual(a, g[v], b, h[v]) - r[k][label][j]))
    return d


def verify(root):
    r = json.loads(Path(__file__).with_name("results.json").read_text())
    x, z, seq, ag, aff = load(root)
    va = (x, design(x, ag))
    vr = (x, design(x, seq))
    vb = (z, design(z, aff))
    d = []
    for k, src, dst in [
        ("rna_to_nrc", vr, vb),
        ("nrc_to_rna", vb, vr),
        ("array_to_nrc", va, vb),
        ("nrc_to_array", vb, va),
    ]:
        d.extend(check(src, dst, r[k]["scores"]))
    for k, src, dst in [("rna", vr, vr), ("array", va, va), ("swap", vr, va)]:
        d.extend(check(src, dst, r["same"][k]["scores"], True))
    ok = np.isfinite(x[:, :3]).all(1)
    for k, vals in r["same"].items():
        if "rho" in vals:
            d.append(abs(spearmanr(seq[k][ok], ag[k][ok]).statistic - vals["rho"]))
    mask = json.loads(Path(__file__).with_name("mask.json").read_text())
    for k, source, dest in [
        ("rna_to_nrc", (x, seq), (z, aff)),
        ("nrc_to_rna", (z, aff), (x, seq)),
        ("array_to_nrc", (x, ag), (z, aff)),
        ("nrc_to_array", (z, aff), (x, ag)),
    ]:
        d.extend(audit_mask(source, dest, dict(mask[k], genes=mask["genes"])))
    d.extend(audit_pair(root, {"NRC": aff, "RNA": seq, "Agilent": ag}))
    if not np.isfinite(d).all() or max(d) > 1e-6:
        raise ArithmeticError(max(d))
    print(
        f"Independent checks from the same loaded data: {len(d)} values, max absolute difference {max(d):.2g}."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
