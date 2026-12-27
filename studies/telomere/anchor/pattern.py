"""Exploratory test of a published cell-specific deficit profile."""

import json
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import numpy as np

from biotwinbench.simulators.telomere_anchor import local, scatter, template_rule

from .evaluate import gain, loss, rules
from .sources import load

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC3355073.1/PMC3355073.1.xml"
HASH = "84d408fe4b82432760fa88b38388f5853326512634b056823e8cc40ad2caf554"


def patterns(folder, download=False):
    path = folder / "3355073.xml"
    if download and not path.exists():
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != HASH:
            raise ValueError("unexpected training article")
        with path.open("xb") as f:
            f.write(raw)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("training article changed")
    t1, t2 = ET.fromstring(raw).findall(".//table-wrap")

    def read(t, i):
        cells = t.findall(".//tr")[i][-5:]
        vals = np.array([float("".join(c.itertext()).replace("−", "-")) for c in cells])
        return vals[[2, 3, 1, 4, 0]]

    result = {
        k: -read(t2, i)
        for i, k in enumerate(("carrier", "tert", "terc", "relatives"), 1)
    }
    result["age18"] = read(t1, 6)
    scale = result["carrier"].std()
    for k, v in [("scaled_age18", result["age18"]), ("scaled_slope", -read(t1, 3))]:
        result[k] = (v - v.mean()) * scale / v.std()
    return result


def analyze(sheets, x, p, n=5000):
    c = p["carrier"]
    other = (x.sum(0) - x) / (len(x) - 1)
    errs = {k: template_rule(x, v) - x for k, v in p.items()}
    errs["proportional"] = template_rule(x, c, True) - x
    errs["offset"] = (
        template_rule(x, np.zeros(5)) - x + other - (other @ (1 - np.eye(5))) / 4
    )
    errs["local"] = local(x)["local"] - x
    for k, b in rules(scatter(*sheets)).items():
        if k in ("average", "linked", "ols"):
            errs[k] = x @ b.T - x
    rng = np.random.default_rng(23298)
    ids = rng.integers(len(x), size=(n, len(x)))
    raw = {k: loss(e, True) for k, e in errs.items()}
    res = {k: loss(e[ids], True) for k, e in errs.items()}

    def compare(model):
        return {
            k: [
                float(gain(raw[model], v)),
                *np.percentile(gain(res[model], res[k]), [2.5, 97.5]).tolist(),
            ]
            for k, v in raw.items()
            if k != model
        }

    rounded = c + rng.uniform(-0.05, 0.05, (n, len(c)))
    r = loss(template_rule(x, rounded) - x, True)
    shuffled = loss(template_rule(x, np.array(list(permutations(c)))) - x, True)
    rank = int((shuffled <= raw["carrier"] + 1e-10).sum())
    a, b = errs["carrier"] ** 2, errs["average"] ** 2

    def drop(z):
        return z.sum() - z.sum(1)

    def ind(k):
        e, f = errs[k], errs["average"]
        return [
            float(gain(loss(e), loss(f))),
            *np.percentile(gain(loss(e[ids]), loss(f[ids])), [2.5, 97.5]).tolist(),
        ]

    gains = compare("carrier")
    return {
        "template": c.tolist(),
        "draws": n,
        "rank": rank,
        "raw_rmse": {k: float(np.sqrt(v)) for k, v in raw.items()},
        "fixed_gain": gains,
        "proportional_gain": compare("proportional"),
        "fixed_difference": ind("carrier"),
        "proportional_difference": ind("proportional"),
        "better": int((a.sum(1) < b.sum(1)).sum()),
        "by_cell_gain": gain(a.sum(0), b.sum(0)).tolist(),
        "worst_omission": float(min(gain(drop(a), drop(b)))),
        "rounding_gain_range": np.percentile(
            gain(r, raw["average"]), [0, 100]
        ).tolist(),
        "passed": bool(
            rank == 1
            and all(
                gains[k][1] > 0
                for k in (
                    "average",
                    "scaled_age18",
                    "scaled_slope",
                    "ols",
                    "offset",
                    "local",
                )
            )
        ),
    }


def run(folder, download=False):
    if (
        sha256(Path(__file__).with_name("PATTERN.md").read_bytes()).hexdigest()
        != "ed2a0b9cbb5be72f7972e6567cd5b77be61ca724b58d94c452ba26a359fab7df"
    ):
        raise ValueError("exploration plan changed")
    return analyze(*load(folder, download), patterns(folder, download))


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
