"""Cross-specimen IPF follow-up, without patient-level linkage or identifier output."""

import csv
import gzip
import itertools
import os
from collections import defaultdict
from hashlib import sha256
from urllib.request import urlopen

import numpy as np

from biotwinbench.simulators.telomere_respiratory import (
    build,
    fit,
    loss,
    standardize,
    tune,
)

from . import sources as s
from .evaluate import clean, interval, pct, resample

LOCK = "b52785ba1bde51e27cc319b4f5bd9f744ba5ad07a7724967d77d37ddbdfba0e4"
TABLES = {
    "14550": (
        "731bbe713198e0d2bde3e2e04c22090450f945dc919e9de10dd2509cb27d21fe",
        "bf45c63879d9cf113e23cc6f32d7425d4cd01fea4fd068564e85f7395ddba9e1",
    ),
    "17077": (
        "46ede10832db7fa63b88a76727a69c9bfe957182a4705e80bb9258508db17e77",
        "50309d915ce778d8f6905f39d0248a40e8e41a3fddbd7c9c1e2b061fa1ceddb4",
    ),
}


def get(folder, name, url, digest, download, annot=False):
    path = folder / name
    if download and not path.exists():
        with urlopen(url, timeout=120) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    raw = data
    if annot:
        raw = (
            data.replace(b"\r\n", b"\n")
            .split(b"!platform_table_begin\n")[1]
            .split(b"!platform_table_end")[0]
        )
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Check " + name)
    if not path.exists():
        with path.open("xb") as f:
            os.chmod(path, 0o600)
            f.write(data)
    return raw


SIX = ["ANKRD22", "BMP6", "IBSP", "LOC284751", "S100A14", "STAB1"]


def load(folder, download=False, with_six=False):
    if sha256((s.HERE / "LUNG.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed lung plan")
    centers = {}
    extra = {}
    wanted = s.GENES.union(SIX) if with_six else s.GENES
    for k, (sha, anno) in TABLES.items():
        file = f"GSE70866-GPL{k}_series_matrix.txt.gz"
        get(
            folder,
            file,
            s.BASE + "series/GSE70nnn/GSE70866/matrix/" + file,
            sha,
            download,
        )
        tab = get(
            folder,
            "a" + k + ".txt",
            f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL{k}&targ=self&form=text&view=full",
            anno,
            download,
            True,
        )
        lookup = {}
        for row in tab.decode("latin1").splitlines():
            fields = row.split("\t")
            if len(fields) > 6 and fields[6] in wanted:
                lookup[fields[0]] = fields[6]
        d = []
        with gzip.open(folder / file, "rt", encoding="latin1") as fh:
            for r in csv.reader(fh, delimiter="\t"):
                if r and r[0] == "!Sample_characteristics_ch1":
                    d.append([v.partition(": ")[2] for v in r[1:]])
                if r and r[0] == "!Sample_geo_accession":
                    order = r[1:]
                if r and r[0] == "ID_REF":
                    if order != r[1:] or len(set(order)) != len(order):
                        raise ValueError("Mismatched IDs")
                    break
            groups = defaultdict(list)
            for i, (_, dx, city, *_) in enumerate(zip(*d, strict=True)):
                if dx == "IPF":
                    groups[city.lower()].append(i)
            raw = defaultdict(list)
            for line in fh:
                row = line.rstrip().split("\t")
                key = row[0].strip('"')
                if key in lookup:
                    raw[lookup[key]].append(np.array(row[1:], dtype=float))
        for city, where in groups.items():
            genes = {}
            for gene, probes in raw.items():
                cols = [
                    v for row in probes if (v := s.rank_probe(row[where])) is not None
                ]
                genes[gene] = standardize(np.mean(cols, axis=0))
            if set(genes) != wanted:
                raise ValueError("Inconsistent coverage")
            meta = np.array(
                [
                    [float(d[3][i]) / 10, float(d[4][i]), float(d[5][i]), int(d[6][i])]
                    for i in where
                ]
            )
            if with_six:
                extra[city] = np.column_stack([genes[k] for k in SIX])
            gap = np.array([float(d[7][i]) for i in where])
            if not np.isfinite(gap).all():
                raise ValueError("Invalid GAP")
            centers[city] = (s.study((meta, genes, None)), gap)
    if {k: len(st.time) for k, (st, gap) in centers.items()} != {
        "freiburg": 62,
        "siena": 50,
        "leuven": 64,
    }:
        raise ValueError("Changed centers")
    return (centers, extra) if with_six else centers


def matrix(st, x):
    return [(st, x[st.i] - x[st.j], st.folds[st.i], st.folds[st.j])]


def weights(st, name, counts=None):
    if name == "other":
        design = matrix(st, st.features("add")[:, :7])
    else:
        design = build([st], name)
    return tune(design, [counts])[0]


def design(center, model, coef=None):
    st, gap = center
    clinical = np.column_stack([st.demo, gap])
    if model == "clinical":
        return clinical
    base = st.features("add" if model == "other" else model)[:, 2:]
    if model == "other":
        base = base[:, :5]
    if coef is not None:
        base = standardize(base @ coef[2:])
    return np.column_stack([clinical, base])


def concordance(margins):
    return np.mean((margins > 0) + 0.5 * (margins == 0))


def summarize(margins):
    return {"loss": loss(margins).mean(), "c": concordance(margins)}


def predict(source, target, name, coef=None, counts=None, extra=False):
    st = source[0]
    des = matrix(st, design(source, name, coef))
    b, p = tune(des, [counts])
    x = matrix(target[0], design(target, name, coef))[0][1]
    if not extra:
        return loss(x @ b)
    _, train, *_ = des[0]
    details = summarize(x @ b)
    details["penalty"] = p
    details["loading"] = b[-1]
    for label, mult in (("half", 0.5), ("double", 2)):
        beta = fit(train, st.weights(), p * mult)
        details[label] = loss(x @ beta).mean()
    return loss(x @ b), details


CONTROLS = ("clinical", "immune", "add")


def compare(blood, centers, city, blood_fits, fixed_errors, perf):
    source = centers["freiburg"]
    target = centers[city]
    test = target[0]
    base = fixed_errors["blood_immune"]

    def gains(w):
        return [pct(w @ base, w @ fixed_errors[k]) for k in CONTROLS]

    nominal = gains(np.ones(len(base)))
    rng = np.random.default_rng(25_12_26)
    deleted = np.min(
        [gains(test.weights(1 - row)) for row in np.eye(len(test.time))], axis=0
    )
    boot = np.array([gains(test.weights(resample(rng, test))) for _ in range(2000)])
    # Train each cohort once per draw. Coefficients use the original rank transformation.
    both = []
    for _ in range(500):
        coeff = weights(blood, "immune", resample(rng, blood))
        cnt = resample(rng, source[0])
        w = test.weights(resample(rng, test))
        current = w @ predict(source, target, "immune", coeff, cnt)
        both.append(
            [pct(current, w @ predict(source, target, k, None, cnt)) for k in CONTROLS]
        )
    beta = blood_fits["immune"]
    alt = []
    for perm in itertools.permutations(beta[2:]):
        for signs in itertools.product([-1, 1], repeat=3):
            changed = np.r_[beta[:2], np.asarray(perm) * signs]
            alt.append(predict(source, target, "immune", changed).mean())
    best = perf["blood_immune"]
    tail = float(np.mean(np.asarray(alt) <= best["loss"] + 1e-10))
    comparisons = {}
    for i, k in enumerate(CONTROLS):
        comparisons[k] = {
            "gain": nominal[i],
            "drop": deleted[i],
            "fixed": interval(boot[:, i]),
            "refit": interval(np.array(both)[:, i]),
            "half": pct(best["half"], perf[k]["half"]),
            "double": pct(best["double"], perf[k]["double"]),
        }
    criteria = {
        "clinical": nominal[0] >= 5,
        "all": min(nominal) > 0 and best["loss"] < np.log(2),
        "loading": best["loading"] > 0,
        "ordering": best["c"] > perf["clinical"]["c"],
        "specificity": tail <= 0.05,
        "deletions": min(deleted) > 0,
        "ranges": min(min(r["refit"][0], r["fixed"][0]) for r in comparisons.values())
        > 0,
    }
    return {"comparisons": comparisons, "tail": tail, "criteria": criteria}


def run(blood, centers):
    blood_fits = {
        k: weights(blood, k) for k in ("demo", "immune", "add", "link", "other")
    }
    source = centers["freiburg"]
    out = {}
    for city, target in centers.items():
        st = target[0]
        row = {
            "n": len(st.time),
            "events": st.status.sum(),
            "pairs": len(st.i),
            "direct": {
                k: summarize(st.pairs(k) @ b)
                for k, b in blood_fits.items()
                if k != "other"
            },
        }
        if city != "freiburg":
            errors = {}
            perf = {}
            for name in (
                *CONTROLS,
                "link",
                "blood_immune",
                "blood_add",
                "blood_link",
                "blood_other",
            ):
                k = name.removeprefix("blood_")
                b = blood_fits[k] if k != name else None
                errors[name], perf[name] = predict(source, target, k, b, extra=True)
            row["fitted"] = perf
            row.update(compare(blood, centers, city, blood_fits, errors, perf))
        out[city] = row
        print("Verified sample", city, flush=True)
    return clean(out)
