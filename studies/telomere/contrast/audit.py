"""Re-solve primary fits via augmented least squares and explicit pair differences."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .sources import load

HERE = Path(__file__).parent


def columns(d, train, clinical):
    x = d["basic"].copy()
    groups = np.unique(d["project"][train])
    w = np.zeros(len(x))
    for group in groups:
        mask = train & (d["project"] == group)
        w[mask] = 1 / (mask.sum() * len(groups))
    present = np.isfinite(x[:, 0])
    x[~present, 0] = np.average(x[present, 0], weights=w[present])
    if clinical:
        x = np.column_stack((x, d["stage"]))
    x = np.column_stack((x, d["signature"], d["flags"], d["tumor"], d["host"]))
    x -= np.average(x[train], axis=0, weights=w[train])
    scale = np.sqrt(np.average(x[train] ** 2, axis=0, weights=w[train]))
    x /= np.where(scale < 1e-8, 1, scale)
    return x, w


def content(d, j, report):
    test = d["side"] == j
    x, w = columns(d, ~test, False)
    types = (d["hist"][:, None] == np.unique(d["hist"])).astype(float)
    y = d["tumor"]
    for k, v in [("context", x[:, :-2]), ("matched", np.delete(x, -2, axis=1))]:
        design = np.column_stack((types, v))
        z = design[~test] * np.sqrt(w[~test, None])
        L = np.sqrt(0.1) * np.eye(design.shape[1])[types.shape[1] :]
        par = np.linalg.lstsq(
            np.vstack([z, L]),
            np.r_[y[~test] * np.sqrt(w[~test]), np.zeros(len(L))],
            rcond=None,
        )[0]
        err = y - design @ par
        sub = [err[d["project"] == s] for s in np.unique(d["project"][test])]
        for label, agg in [("mse", np.var), ("raw", lambda a: np.mean(a**2))]:
            np.testing.assert_allclose(
                report[label][k], np.mean([agg(a) for a in sub]), rtol=0, atol=5.1e-8
            )


def ordering(d, j, report):
    allowed = ["Kidney-RCC", "Ovary-AdenoCA", "Panc-AdenoCA", "Liver-HCC"]
    ok = np.isin(d["hist"], allowed) & (d["event"] != -1) & (d["time"] > 0)
    test = (d["side"] == j) & ok
    train = (d["side"] != j) & ok
    x, _ = columns(d, train, True)

    def pair_matrix(s):
        ix = np.flatnonzero(d["project"] == s)
        idx = ix[ok[ix]]
        pairs = [
            (a, b)
            for a in idx
            if d["event"][a] == 1
            for b in idx
            if d["time"][a] < d["time"][b]
        ]
        return np.array([x[a] - x[b] for a, b in pairs])

    train_rows = [pair_matrix(s) for s in np.unique(d["project"][train])]
    test_rows = [pair_matrix(s) for s in np.unique(d["project"][test])]
    w = np.concatenate(
        [np.full(len(z), 1 / (len(z) * len(train_rows))) for z in train_rows]
    )
    for k, r in [
        ("both", slice(None)),
        ("context", slice(None, -2)),
        ("tumor", slice(None, -1)),
        ("host", np.r_[np.arange(x.shape[1] - 2), x.shape[1] - 1]),
    ]:
        z = np.vstack(train_rows)[:, r]
        b = np.zeros(z.shape[1])
        for _ in range(40):
            a = expit(-z @ b)
            g = 0.1 * b - z.T @ (w * a)
            if np.linalg.norm(g) < 1e-10:
                break
            h = 0.1 * np.eye(len(b)) + (z.T * (w * a * (1 - a))) @ z
            b -= np.linalg.solve(h, g)
        else:
            raise ValueError("Newton fit failed")
        margins = [v[:, r] @ b for v in test_rows]
        loss = np.mean([np.logaddexp(0, -v).mean() for v in margins])
        concordance = np.mean([np.mean((v > 0) + 0.5 * (v == 0)) for v in margins])
        np.testing.assert_allclose(
            [loss, concordance], report["scores"][k], rtol=0, atol=2e-6
        )


def run(folder):
    d = load(folder)
    for j, name in enumerate(["reverse", "forward"]):
        content(d, j, json.loads((HERE / "results.json").read_text())[name])
        ordering(d, j, json.loads((HERE / "ordering.json").read_text())[name])
    print("Primary errors, pair losses and concordances reproduced.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    run(cli.parse_args().folder)
