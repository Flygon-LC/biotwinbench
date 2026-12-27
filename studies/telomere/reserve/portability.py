"""Compare a published PD-per-kilobase slope with later paired growth differences."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from pypdf import PdfReader
from scipy import ndimage

from .sources import table, verify

HERE = Path(__file__).resolve().parent
PLAN = "91a5d4e71e7f48f9513eec809c86655e9cee1b20fd530de53363096c89e7383d"
PDF = "https://pmc-oa-opendata.s3.amazonaws.com/PMC5288874.1/PMC5288874.1.pdf"
DIGEST = "6835f13f137089b70b8870269f43497af37db60fadf66c94ab02d74a7fd0fd8c"


def figure(folder, download):
    path = folder / "teeth.pdf"
    if path.is_symlink():
        raise ValueError("symlink")
    if not path.exists() and download:
        with urlopen(PDF, timeout=90) as handle:
            data = handle.read(8000000)
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("source changed")
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("figure changed")
    obj = PdfReader(path).pages[5]["/Resources"]["/XObject"]["/Im0"]
    grey = np.asarray(Image.open(BytesIO(obj.get_data())))
    if grey.shape != (2289, 1420):
        raise ValueError("figure dimensions")
    rows = np.flatnonzero((grey[1600:2200, 300:1100] < 235).sum(1) > 700) + 1600
    centers = np.array(
        [r.mean() for r in np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)]
    )
    if len(centers) != 11:
        raise ValueError("grid")
    units = np.polyfit(centers, np.arange(100, -1, -10), 1)
    labels, _ = ndimage.label(grey[1650:2100, 490:1130] < 165, np.ones((3, 3)))
    points = []
    for i, (s, t) in enumerate(ndimage.find_objects(labels), 1):
        if 11 <= t.stop - t.start <= 16 and 9 <= s.stop - s.start <= 11:
            y, x = ndimage.center_of_mass(labels == i)
            points.append((x + 490, np.polyval(units, y + 1650)))
    if len(points) != 6:
        raise ValueError("unexpected mark count")
    return np.array([y for x, y in sorted(points)])


def metrics(truth, estimate):
    err = estimate - truth
    return {
        "mse": np.mean(err**2),
        "mae": np.mean(abs(err)),
        "ordered": int(np.sum(truth * estimate > 0)),
    }


def gain(baseline, model):
    return 100 * (1 - model / baseline)


def difference(y, ix):
    return y[ix[0]] - y[ix[1]]


def describe(x, y, past, ix):
    u = difference(x, ix)
    v = difference(y, ix)
    b = u @ v / (u @ u)
    m = {
        "zero": metrics(v, 0 * u),
        "same_final": metrics(v, -difference(past, ix)),
        "published": metrics(v, 10 * u),
    }
    return {
        "pairs": len(v),
        "min_loss_slope": b,
        "strict_bounds": sorted([0.0, 2 * b]),
        "mse_gain_pct": gain(m["zero"]["mse"], m["published"]["mse"]),
        "scores": m,
    }


def worst_gap(truth, proposed, control, ix, radius):
    """Smallest MSE difference for independently perturbed endpoint heights."""
    D = np.eye(int(np.max(ix)) + 1)[ix[0]] - np.eye(int(np.max(ix)) + 1)[ix[1]]
    gap = np.mean((truth - proposed) ** 2 - (truth - control) ** 2)
    return gap - radius * np.abs(2 * (proposed - control) @ D / len(truth)).sum()


def dental(final):
    # Fig. 1B labels in order of horizontal position in 1C. Exclude the A3 repeat at PD55.
    x = np.array([5.6, 5.9, 7.2, 9.6, 12.8, 18.9])  # B1 A1 C2 A2 C3 A3
    pd = np.array([8, 8, 8, 12, 16, 9])
    groups = np.array([1, 0, 2, 0, 2, 0])
    r = np.corrcoef(final, x)[0, 1] ** 2
    if abs(r - 0.70276) > 0.002:
        raise ValueError("figure does not reproduce printed association")
    same = np.triu(groups[:, None] == groups[None, :], 1)
    within = np.where(same)
    y = final - pd
    result = describe(x, y, pd, within)
    margin = [
        worst_gap(difference(y, within), 10 * difference(x, within), c, within, 1)
        for c in (np.zeros(len(within[0])), -difference(pd, within))
    ]
    result["minimum_excess_mse_at_one_pd"] = {
        "zero": margin[0],
        "same_final": margin[1],
    }
    corners = [describe(x, y + e, pd, within) for e in product([-1, 1], repeat=6)]
    omit = [describe(x, y, pd, np.where(same & (groups != g))) for g in range(3)]
    result.update(
        {
            "plot_r2": r,
            "total_ordered": metrics(difference(final, within), difference(x, within))[
                "ordered"
            ],
            "all": describe(x, y, pd, np.triu_indices(6, 1)),
            "omit_gain_range": np.percentile(
                [o["mse_gain_pct"] for o in omit], [0, 100]
            ),
            "corner_gains": np.percentile(
                [o["mse_gain_pct"] for o in corners], [0, 100]
            ),
            "corner_ordered": np.percentile(
                [o["scores"]["published"]["ordered"] for o in corners], [0, 100]
            ),
        }
    )
    return result


def pair_fit(x, y, ix):
    """Predict differences, centering and fitting outside both held donors."""
    pred = []
    for i, j in zip(*ix, strict=True):
        train = ~np.isin(np.arange(len(y)), [i, j])
        sd = x[train].std(0)
        z = (x - x[train].mean(0)) / np.where(sd > 0, sd, 1.0)
        X = z[train]
        coef = np.linalg.solve(
            X.T @ X + len(X) * 0.1 * np.eye(X.shape[1]),
            X.T @ (y[train] - y[train].mean()),
        )
        pred.append((z[i] - z[j]) @ coef)
    return np.array(pred)


def observations(folder, p):
    counts, lengths = [table(folder / f"lee_s{i}.docx") for i in (1, 2)]
    rows = []
    for k in range(1, 29, 2):
        if (
            counts[k][0] != lengths[k][0]
            or lengths[k][1] != "TL (Kb)"
            or lengths[k + 1][1] != "TA (RTA)"
        ):
            raise ValueError("labels")
        idx = counts[0].index(p)
        lab = lengths[0].index(p)
        days = float(counts[k][idx])
        obs = [float(v) for v in counts[k + 1][idx:] if v]
        early = [float(lengths[l][lab].split("(")[0]) for l in (k, k + 1)]
        rows.append(
            (float(counts[k][0].split("/")[0]), days, obs[0], *early, obs[-1] - obs[0])
        )
    return np.array(rows).T


def disc(folder, p):
    age, day, pd, x, ta, y = observations(folder, p)
    n = len(y)
    i, j = ix = np.triu_indices(n, 1)
    r = describe(x, y, pd, ix)
    v = difference(y, ix)
    base = np.array([age, pd, day]).T
    options = {
        "local_length": x[:, None],
        "base": base,
        "base_length": np.column_stack((base, x)),
        "base_activity": np.column_stack((base, ta)),
        "base_both": np.column_stack((base, x, ta)),
    }
    scores = r["scores"]
    scores["age_1992"] = metrics(v, -0.2 * difference(age, ix))
    for name, u in options.items():
        scores[name] = metrics(v, pair_fit(u, y, ix))
    rng = np.random.default_rng(8516)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    weights = counts[:, i] * counts[:, j]
    keep = np.arange(n)[:, None]
    remaining = (keep != i) & (keep != j)
    loss = (v - 10 * difference(x, ix)) ** 2
    r["donors"] = n
    r["interval"] = np.percentile(gain(weights @ (v**2), weights @ loss), [2.5, 97.5])
    r["omit_gain_range"] = np.percentile(
        gain(remaining @ (v**2), remaining @ loss), [0, 100]
    )
    r["shuffles_at_least_as_good"] = int(
        sum(
            np.mean((v - 10 * difference(rng.permutation(x), ix)) ** 2) <= loss.mean()
            for _ in range(1999)
        )
    )
    return r


def check(data):
    score = data["scores"]
    b = score["published"]
    return bool(
        all(
            b[k] < m[k]
            for k in ("mae", "mse")
            for name, m in score.items()
            if name != "published"
        )
        and data["omit_gain_range"][0] > 0
        and (data["corner_gains"] if "corner_gains" in data else data["interval"])[0]
        > 0
    )


def run(cache, download=False):
    if sha256((HERE / "PORTABILITY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    folder = verify(cache, download)
    a = dental(figure(folder, download))
    b = disc(folder, "P1")
    c = disc(folder, "P3")
    return {
        "plan": PLAN,
        "figure": DIGEST,
        "historical_partial_r": (0.76 - 0.42 * 0.43)
        / np.sqrt((1 - 0.42**2) * (1 - 0.43**2)),
        "dental": a,
        "disc": b,
        "disc_later": c,
        "pass": check(a) and check(b),
    }


def clean(d):
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items()}
    if isinstance(d, (np.ndarray, list)):
        return [clean(v) for v in d]
    if isinstance(d, float):
        return round(float(d), 6)
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = clean(run(args.cache, args.download))
    if args.check:
        if data != json.loads((HERE / "portability.json").read_text()):
            raise ValueError("historical comparison differs")
        print(
            "Historical slope, pair refits, figure and sensitivity checks reproduced."
        )
    else:
        print(json.dumps(data, allow_nan=False, indent=2))
