"""Local-only paired checks of masked forecasts from public study files."""

import argparse
import csv
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import build_v2_ipop as ipop
from scripts import build_v3_physical as physical
from scripts import build_v3_vitals as vit

from .archive import HERE, clean, engine, load_maps, static_fit
from .stanford import FILES, verify

PLAN = "6654c7d1e4ddf2eba75dc33cdb6cb99b0e838307cbd16427c0ad84e8fed1d16e"
URL = "https://data.mendeley.com/public-api/zip/pfxd9j49xg/download/4"
PANELS = engine.PANELS
DRAWS = 10000


def inputs(folder, download):
    folder = verify(folder, download, FILES)
    path = folder / physical.RANCHO
    if download and not path.exists():
        with (
            urllib.request.urlopen(URL, timeout=90) as response,
            ZipFile(BytesIO(response.read())) as z,
        ):
            (name,) = [f for f in z.namelist() if Path(f).name == path.name]
            buf = z.read(name)
        if sha256(buf).hexdigest() != physical.SHA256[path.name]:
            raise ValueError("Unexpected workbook")
        with path.open("xb") as stream:
            stream.write(buf)
    if sha256(path.read_bytes()).hexdigest() != physical.SHA256[path.name]:
        raise ValueError("Workbook changed")
    if download:
        paths = list(vit._paths(folder, "B"))
        paths[0].parent.mkdir(exist_ok=True)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(vit._fetch_batch, (paths[i::6] for i in range(6))))
    rows = physical.linked._read(path, "SubjNo")
    tr, mob = physical._rancho(rows)
    keys = sorted(tr)
    demo = {
        physical._key(k): physical.linked._values(r, "v7age", "sex", "V7height")
        for k, r in rows.items()
    }
    demographics = np.array([demo[k] for k in keys], float)
    visits = ipop._metadata((folder / "visit").read_text())

    def adapt(row):
        cols = [row[k] for k in ("TBIL", "ALB", "PLT")]
        return row | dict(zip(ipop.NAMES, cols * 2, strict=True))

    with (folder / "clinical.txt").open() as f:
        series = ipop.trajectories(
            visits, [adapt(r) for r in csv.DictReader(f, delimiter="\t")]
        )
    systems = {
        k: [(math.log(a), b, math.log(c)) for a, b, c, *_ in vs]
        for k, vs in series.items()
    }
    panels = {"trajectory": [tr[k] for k in keys[160:]]}
    for k, g in [
        ("mobility", mob),
        ("systems", systems),
        ("vitals", vit._site(folder, "B")),
    ]:
        panels[k] = [g[i] for i in sorted(g)]
    return panels, [tr[k] for k in keys[:160]], demographics


def vectors(rows, m):
    x = np.asarray(rows)
    early = x[:, : x.shape[1] // 2]
    z = (x - early.mean((0, 1))) / early.std((0, 1))
    v = np.column_stack((np.ones(len(x)), z.reshape(len(x), -1)))
    if not np.allclose(v.T @ v / len(v), m, rtol=0, atol=1e-10):
        raise ValueError("Moments differ")
    return v


def demographic_losses(train, test, demo, n):
    """Exploratory covariates outside the original packet. Slopes get penalty 0.1."""
    src = demo[: len(train)]
    filled = np.where(np.isfinite(demo), demo, np.nanmean(src, 0))
    z = (filled - filled[: len(train)].mean(0)) / filled[: len(train)].std(0)
    x, y = z[: len(train)], z[len(train) :]
    w = (train.shape[1] + 1) // 2
    out = {}
    for mode in ("demo", "demo_other", "demo_local"):
        losses = []
        for j in range(w - 1):
            own = j % n
            idx = [0] + [
                i
                for i in range(1, w)
                if mode != "demo" and (((i - 1) % n == own) == (mode == "demo_local"))
            ]
            a = np.column_stack((train[:, idx], x))
            b = np.column_stack((test[:, idx], y))
            last = w - n + own
            full = mode == "demo_local"
            goal = train[:, w + j] - train[:, last] if full else train[:, last]
            penalty = np.eye(a.shape[1]) * 0.1 * len(train)
            penalty[0, 0] = 0
            pred = b @ np.linalg.solve(a.T @ a + penalty, a.T @ goal)
            if full:
                pred += test[:, last]
            losses.append((test[:, w + j] - pred) ** 2)
        out[mode] = np.array(losses).T
    return out


def interval(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


def contrasts(scores):
    names = [k for k in scores if k not in ("static", "first", "local", "ridge")]
    if len(names) != 6:
        raise ValueError("Expected six programs")
    best = np.maximum.reduce([scores[k] for k in names])
    return {
        "scores": {k: v[0] for k, v in scores.items()},
        "static_minus": {
            k: interval(scores["static"] - v)
            for k, v in (scores | {"best": best}).items()
            if k != "static"
        },
        "first_minus_best": interval(scores["first"] - best),
    }


def aggregate(groups, omit=None):
    keys = [k for k in PANELS if k != omit]
    weights = [engine.WEIGHTS[k] for k in keys]
    return {
        s: np.average([groups[k][s] for k in keys], axis=0, weights=weights)
        for s in groups[keys[0]]
    }


def replay(folder, download=False):
    if sha256((HERE / "PAIRED.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Audit plan changed")
    packet, matrices, maps = load_maps()
    archived = json.loads((HERE / "archive.json").read_text())
    panels, source, demo = inputs(folder, download)
    sizes = {k: len(v) for k, v in panels.items()}
    if list(sizes.values()) != [161, 328, 55, 606]:
        raise ValueError("Population changed")
    rng = np.random.default_rng(293)
    cohorts = {}
    details = {}
    for key in PANELS:
        p = packet["panels"][key]
        n = len(p["channels"])
        h = n * p["steps"]
        w = 1 + h
        m = np.array(p["moment"])
        v = vectors(panels[key], matrices[key])
        size = len(v)
        loss = {s: (v @ np.asarray(x[key]).T) ** 2 for s, x in maps.items()}
        for s, d in loss.items():
            if s in ("reference", "trend"):
                continue
            for cond, sel in [("full", slice(0, h)), ("hidden", slice(h, None))]:
                base = loss["reference"][:, sel].sum(0)
                score = np.mean(100 * base / (base + d[:, sel].sum(0)))
                if abs(score - archived[cond][s]["panels"][key]["points"]) > 2e-6:
                    raise ValueError("Archived points differ")
        masked = {
            s: x[:, h:] for s, x in loss.items() if s not in ("reference", "trend")
        }
        for s, q, block in [
            ("static", w, v[:, :w]),
            ("first", 1 + n, v[:, [0, *range(w - n, w)]]),
        ]:
            estimate = block @ static_fit(m[:q, :q], n).T
            masked[s] = (np.tile(estimate, (1, p["steps"])) - v[:, w:]) ** 2
        draws = np.vstack(
            (
                np.ones((1, size)),
                rng.multinomial(size, np.full(size, 1 / size), size=DRAWS),
            )
        )
        base = draws @ loss["reference"][:, h:]
        by_channel = {}
        scores = {}
        for s, l in masked.items():
            points = 100 * base / (base + draws @ l)
            by_channel[s] = dict(
                zip(p["channels"], points[0].reshape(-1, n).mean(0), strict=True)
            )
            scores[s] = points.mean(1)
        cohorts[key] = scores
        details[key] = contrasts(scores) | {"channels": by_channel}
        if key == "trajectory":
            train = vectors(source, m)
            extra = demographic_losses(train, v, demo, n)
            diag = {
                k: interval(
                    100 * (base / (base + draws @ l)).mean(1) - scores["static"]
                )
                for k, l in extra.items()
                if k != "demo_local"
            }
            b = draws @ loss["reference"][:, :h]
            full = 100 * (b / (b + draws @ loss["local"][:, :h])).mean(1)
            extra_full = 100 * (b / (b + draws @ extra["demo_local"])).mean(1)
            diag.update(
                full_gain_over_local=interval(extra_full - full),
                full_local=full[0],
                full_demo=extra_full[0],
                missing=np.sum(~np.isfinite(demo), 0).tolist(),
            )
    combined = aggregate(cohorts)
    for s, v in combined.items():
        if (
            s != "first"
            and abs(v[0] - archived["hidden"][s]["summary"]["points"]) > 2e-6
        ):
            raise ValueError("Weighted score mismatch")
    return {
        "plan": PLAN,
        "draws": DRAWS,
        "sizes": sizes,
        "all": contrasts(combined),
        "omit": {k: contrasts(aggregate(cohorts, k)) for k in PANELS},
        "panels": details,
        "trajectory_controls": diag,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    text = (
        json.dumps(
            clean(replay(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    path = HERE / "paired.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Paired results changed")
        print("All longitudinal record checks and paired results match.")
    else:
        path.write_text(text)
