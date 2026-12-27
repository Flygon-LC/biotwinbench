"""Re-solve selected comparisons by direct least squares from paired arrays."""

import argparse
import json
from pathlib import Path

import numpy as np

from .last import final_panel
from .ratio import merge
from .sources import pcawg, tcga

HERE = Path(__file__).parent


def weight(g):
    names, counts = np.unique(g, return_counts=True)
    return np.array([1 / (len(names) * counts[np.searchsorted(names, k)]) for k in g])


def ranks(v, g):
    out = np.zeros(len(v))
    for name in set(g):
        j = (g == name) & np.isfinite(v)
        a = v[j]
        if len(a):
            out[j] = np.sign(a[:, None] - a).mean(1) * np.sqrt(3.0)
    return out


def extract(d, context=True):
    g = d["g"]
    z = {k: ranks(d[k], g) for k in ["blood", "tumor", "xtumor", "xblood"] if k in d}
    if context:
        c = d["cov"]
        a, p, q, m, b = [ranks(c[:, k], g) for k in (0, 3, 4, 6, 7)]
        x = np.column_stack(
            [
                a,
                c[:, 1:3],
                a * a,
                p,
                q,
                np.nan_to_num(c[:, 5], nan=0.5),
                m,
                b,
                m * m,
                b * b,
                p * q,
            ]
        )
        for name in set(g):
            x[g == name] -= x[g == name].mean(0)
        z["context"] = x
    z["w"] = weight(g)
    return z


def err(a, b, y, u, v, z):
    a, b = np.column_stack(a), np.column_stack(b)
    r = np.sqrt(v[:, None])
    reg = np.diag(np.sqrt(np.maximum(v @ (a**2), 1.0e-20) * 0.1))
    co = np.linalg.lstsq(
        np.vstack((r * a, reg)), np.r_[r[:, 0] * y, np.zeros(a.shape[1])], rcond=None
    )[0]
    return z @ ((b @ co - u) ** 2)


def check(folder):
    frozen = extract(pcawg(folder, False))
    table, _ = tcga(folder, False)
    extra, _ = tcga(folder, False, reserve=True)
    checks = []
    r = json.loads((HERE / "results.json").read_text())
    phase = json.loads((HERE / "disagreement.json").read_text())
    for name in ["G", "L", "additional", "last"]:
        if name in table:
            train = extract(table["L" if name == "G" else "G"])
            test = extract(table[name])
            for tag, k, y in [
                ("same", "blood", "tumor"),
                ("cross", "xblood", "tumor"),
                ("reverse", "blood", "xtumor"),
                ("bothX", "xblood", "xtumor"),
            ]:
                for i in (0, 1):
                    a = [frozen["context"], frozen["blood"]][: 1 + i]
                    b = [test["context"], test[k]][: 1 + i]
                    val = err(a, b, frozen["tumor"], test[y], frozen["w"], test["w"])
                    checks.append(val - r[name][tag]["mse"][i])
        else:
            train = extract(merge(table))
            test = extract(
                merge(extra) if name == "additional" else final_panel(folder),
                name != "last",
            )
        for mode in ("correction", "disagreement"):
            truth = (
                json.loads((HERE / "last.json").read_text())[mode]
                if name == "last"
                else phase[name][mode]["mean"]
            )
            for i in (0, 1):

                def spec(d, name=name, mode=mode, i=i):
                    cols = [] if name == "last" else [d["context"]]
                    if mode == "correction":
                        cols.append(d["xtumor"])
                    cols.append((d["blood"] + d["xblood"]) / 2)
                    if i:
                        cols.append(d["blood"] - d["xblood"])
                    return cols, d["tumor"] - (
                        d["xtumor"] if mode == "disagreement" else 0
                    )

                a, y = spec(train)
                b, u = spec(test)
                checks.append(err(a, b, y, u, train["w"], test["w"]) - truth["mse"][i])
    if len(checks) != 32 or not np.allclose(checks, 0, atol=1e-7):
        raise ValueError("audit failed")
    print("Matched 32 losses with pairwise ranks and independent least squares.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
