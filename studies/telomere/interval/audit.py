"""Second implementation for subgroup predictions. All exports are aggregates."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import GROUPS, ROOT, bounds, rounded
from .shared import data
from .sources import digest

PLAN = "7630c0bc2878472e062280fddedbdb02a1d69f1d3498e3d28093d870a2d60a1f"


def build(x, y, rows, test, targets, map_terms):
    a = x[rows]
    b = x[test]
    level = a.mean(0)
    z = a - level
    t = b - level
    label = y[rows][:, targets]
    shift = label.mean(0)
    inv = np.linalg.inv(np.eye(len(a)) + z @ z.T / x.shape[1])
    output = label - shift
    v = z[:, targets]
    q = t[:, targets]
    hat = (t @ z.T / x.shape[1]) @ inv
    kernel = shift + hat @ output
    linear = shift + q * ((v * output).sum(0) / (v * v).sum(0))
    free = kernel + (q - hat @ v) * (
        (v * (inv @ output)).sum(0) / (v * (inv @ v)).sum(0)
    )
    z /= np.maximum(np.linalg.norm(z, axis=0), 1.0e-10)
    cor = (z[:, targets].T @ z).round(10)
    diagonal = (np.arange(len(targets)), targets)
    cor[diagonal] = 0
    mag = abs(cor)
    mag[diagonal] = -1
    top = np.argsort(-mag, axis=1, kind="stable")[:, :100]
    signs = np.sign(np.take_along_axis(cor, top, axis=1))

    def mean(k):
        return np.einsum("ijk,jk->ij", b[:, top[:, :k]], signs[:, :k]) / k

    def signed(c):
        c[diagonal] = -2
        idx = np.argpartition(-c, 19, axis=1)[:, :20]
        return b[:, idx].mean(2)

    own = b[:, targets]
    return np.stack(
        [
            np.ones_like(own),
            own,
            linear,
            kernel,
            free,
            mean(10),
            mean(100),
            signed(cor.copy()),
            signed(-cor),
            own**2,
            *map_terms[test].transpose(2, 0, 1),
        ],
        axis=-1,
    )


def fit(f, y):
    x = f.reshape(-1, f.shape[-1])

    def vector(index):
        b = np.zeros(x.shape[1])
        b[index] = np.linalg.lstsq(x[:, index], y.ravel(), rcond=None)[0]
        return b

    return np.stack(
        [
            vector(np.r_[0:7]),
            vector(np.r_[0:7, 10:12]),
            vector(np.r_[0:10]),
            vector(np.r_[0:12]),
        ],
        axis=1,
    )


def audit(folder):
    if digest(ROOT / "AUDIT.md") != PLAN:
        raise ValueError("audit plan")
    genes, loc, tel, x, y, slices, _ = data(folder, False)
    n = slices.pop("train").stop
    idx = np.array(
        [j for j, g in enumerate(genes) if g in tel - set().union(*GROUPS.values())]
    )
    arm = np.array([loc[g][0] for g in genes])
    near = []
    for j in idx:
        members = [i for i in range(len(genes)) if arm[j] == arm[i] and i != j]
        members.sort(key=lambda i: abs(loc[genes[j]][1] - loc[genes[i]][1]))
        near.append(
            np.stack([x[:, members].mean(1), x[:, members[:20]].mean(1)], axis=1)
        )
    h = np.stack(near, axis=1)
    train = np.arange(n)
    test = np.arange(n, len(x))
    dev = np.empty((n, len(idx), 12))
    for val in np.array_split(np.random.default_rng(4701).permutation(n), 5):
        dev[val] = build(x, y, np.setdiff1d(train, val), val, idx, h)
    labels = y[:n, idx]
    ref = json.loads((ROOT / "shared.json").read_text())

    def forecasts(rows):
        design = build(x, y, rows, test, idx, h)
        predicted = design @ fit(dev[rows], labels[rows])
        return design, predicted

    design, pred = forecasts(train)
    old = design[:, :, np.r_[0:7, 10:12]] @ ref["coefficient"]
    rng = np.random.default_rng(4704)
    out = {}
    examples = {}
    boots = {}
    for name, s in slices.items():
        t = slice(s.start - n, s.stop - n)
        valid = np.isfinite(y[s][:, idx])
        keep = valid.mean(0) >= 0.8
        target = y[s][:, idx]
        score = np.nanmean((pred[t][:, keep] - target[:, keep, None]) ** 2, axis=0)
        raw = np.nanmean((old[t][:, keep] - target[:, keep]) ** 2, axis=0).mean()
        expected = ref["reports"][name]["scores"]["telomere"]["mse"]["mapped"]
        if abs(raw - expected) > 1.0e-7:
            raise ValueError((name, raw, expected))

        def diff(q):
            return 100 * (1 - q[-1] / q[-2])

        gains = [diff(score[arm[idx[keep]] != a].mean(0)) for a in set(arm[idx[keep]])]
        out[name] = {
            "mse": score.mean(0),
            "subgroup": diff(score.mean(0)[:2]),
            "expanded": diff(score.mean(0)),
            "drop_arm": [min(gains), max(gains)],
        }
        examples[name] = (t, target[:, keep], keep)
        boots[name] = []
    print("Independent forecasts agree", flush=True)
    for _ in range(500):
        _, p = forecasts(rng.choice(train, n))
        for name, (t, target, keep) in examples.items():
            e = p[t][:, keep, 2:] - target[:, :, None]
            q = np.nanmean(e[rng.integers(len(e), size=len(e))] ** 2, axis=0).mean(0)
            boots[name].append(100 * (1 - q[1] / q[0]))
    for name, stats in out.items():
        stats["interval"] = bounds(boots[name])
        print(name, round(stats["expanded"], 3), np.round(stats["interval"], 3))
    return rounded(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    output = json.dumps(audit(a.folder), indent=2, allow_nan=False) + "\n"
    if a.output:
        a.output.write_text(output)
    elif output != (ROOT / "audit.json").read_text():
        raise ValueError("audit changed")
    else:
        print("Audit reproduced")


if __name__ == "__main__":
    main()
