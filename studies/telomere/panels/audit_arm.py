"""Independent numerical check of the chromosome scores, sharing the source loader."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit_arm(root):
    """Check dual fits through the corresponding stacked primal features and SVD."""
    from studies.telomere.panels.arm import data

    d = json.loads(Path(__file__).with_name("arm.json").read_text())
    x, y, z, t, idx, arms, splits = data(root, False)
    diffs = errors(d, x, y, z, t, idx, arms, splits)
    from biotwinbench.simulators.telomere_panels import expressed
    from studies.telomere.panels.arm import TARGETS
    from studies.telomere.panels.sequence import data as read
    from studies.telomere.panels.sequence import pack

    train, m, tests = read(root, False)
    study = json.loads(Path(__file__).with_name("sequence.json").read_text())
    for i, key in enumerate(["tumor", "adjacent"]):
        batches = [d[i] for d in tests]
        (x, y), idx, arms, genes = pack(
            train, m, batches + ([d[0] for d in tests] if i else [])
        )
        z, t = [
            np.vstack([expressed(b, keys) for b in batches])
            for keys in (genes, TARGETS)
        ]
        u, v = np.split(np.arange(len(t)), 2)
        diffs.extend(
            errors(study[key], x, y, z, t, idx, arms, {"fpkm": u, "counts": v})
        )
    return diffs


def errors(d, x, y, z, t, idx, arms, splits):
    if arms != d["arms"]:
        raise ValueError("arm labels")
    diffs = []
    for j, arm in enumerate(idx):
        for name in ["all", "mix", "arm", "sparse"]:
            lam, w = d["tuning"][name][j]
            cols = np.arange(x.shape[1])
            if name == "arm":
                cols = arm
            if name == "sparse":
                corr = (x - x.mean(0)).T @ (y[:, j] - y[:, j].mean()) / x.std(0)
                cols = np.argsort(-abs(corr))[:20]

            # Form a feature matrix where local genes appear twice.
            def expand(q, cols=cols, w=w, arm=arm):
                return np.c_[
                    q[:, cols] / np.sqrt(len(cols)), q[:, arm] * np.sqrt(w / len(arm))
                ]

            a, b = expand(x), expand(z)
            gram = a @ a.T
            u, s, v = np.linalg.svd(gram, full_matrices=False)
            beta = a.T @ (v.T @ ((u.T @ (y[:, j] - y[:, j].mean())) / (s + lam)))
            error = (t[:, j] - y[:, j].mean() - b @ beta) ** 2
            for k, i in splits.items():
                diffs.append(abs(error[i].mean() - d[k]["mse"][name][j]))
    return diffs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    d = audit_arm(cli.parse_args().folder)
    if not np.isfinite(d).all() or max(d) > 1e-6:
        raise ArithmeticError(max(d))
    print(f"{len(d)} chromosome scores checked. Max absolute difference {max(d):.2g}.")
