"""Independent temporal check of fixed scores on lung function changes."""

import csv
import gzip
from collections import defaultdict
from hashlib import sha256
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np

from biotwinbench.simulators.telomere_respiratory import loss, standardize

from . import checks, lung
from . import sources as s
from .evaluate import clean, interval


def get(path, url, download):
    if download and not path.exists():
        part = path.with_suffix(".partial")
        with urlopen(url, timeout=180) as response, part.open("wb") as fh:
            copyfileobj(response, fh)
        part.replace(path)
    return path


def mapping(path):
    digest = sha256()
    selected = {}
    with path.open("rb") as fh:
        for line in fh:
            if line.startswith(b"!platform_table_begin"):
                break
        header = next(fh).rstrip(b"\r\n")
        idx = header.split(b"\t").index(b"Gene Symbol")
        digest.update(header + b"\n")
        for line in fh:
            if line.startswith(b"!platform_table_end"):
                break
            row = line.rstrip(b"\r\n")
            digest.update(row + b"\n")
            fields = row.split(b"\t", idx + 1)
            gene = fields[idx].decode("latin1")
            if gene in s.GENES:
                selected[fields[0].decode()] = gene
    if (
        digest.hexdigest()
        != "708b367671a480bb06984c9c48db24a84acee66e917ae754d47c5ee25466bf96"
    ):
        raise ValueError("Annotation changed")
    return selected


def load(folder, download=False):
    checks.verify()
    path = get(
        folder / "comet.gz",
        s.BASE + "series/GSE132nnn/GSE132607/matrix/GSE132607_series_matrix.txt.gz",
        download,
    )
    if (
        sha256(path.read_bytes()).hexdigest()
        != "a877aaa84f4c30e8e73f6548206a36432c5a4e6e82275e3f9fdbd05b4c8ff9a2"
    ):
        raise ValueError("COMET source mismatch")
    probes = mapping(
        get(
            folder / "a15207.txt",
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL15207&targ=self&form=text&view=full",
            download,
        )
    )
    fields = []
    rows = defaultdict(list)
    with gzip.open(path, "rt", encoding="latin1") as f:
        for r in csv.reader(f, delimiter="\t"):
            if not r:
                continue
            if r[0] == "!Sample_characteristics_ch1":
                fields.append(r[1:])
            if r[0] == "!Sample_geo_accession":
                order = r[1:]
            if r[0] == "ID_REF":
                if r[1:] != order or len(set(order)) != len(order):
                    raise ValueError("Order")
                break
        for line in f:
            row = line.rstrip().split("\t")
            key = row[0].strip('"')
            if key in probes:
                rows[probes[key]].append(np.array(row[1:], dtype=float))
    dates = ("Baseline", "4mo", "12mo")
    visits = {k: {} for k in dates}
    fns = {}
    for i, values in enumerate(zip(*fields, strict=True)):
        meta = dict(field.split(": ", 1) for field in values if ": " in field)
        who, when = meta["comet_id"], meta["follow-up time"]
        if when not in dates:
            continue
        if not who or who in visits[when]:
            raise ValueError("Repeated person")
        visits[when][who] = i
        fns[i] = [float(meta.get(k, "nan")) for k in ("fvc_pp", "dlco_pp")]
    baseline = {}
    for when in dates[:2]:
        where = list(visits[when].values())
        genes = {}
        for gene in s.GENES:
            vals = [q for v in rows[gene] if (q := s.rank_probe(v[where])) is not None]
            if not vals:
                raise ValueError("Unmeasured " + gene)
            genes[gene] = standardize(np.mean(vals, axis=0))
        x = []
        for panel in s.PANELS.values():
            x.append(
                standardize(
                    np.mean(
                        [genes[g] * (-1 if g == "LMNB1" else 1) for g in panel.split()],
                        axis=0,
                    )
                )
            )
        x.append(standardize(x[-1] * x[-2]))
        baseline.update(zip(where, np.array(x).T, strict=True))
    match = []
    for person in visits["Baseline"]:
        if not all(person in v for v in visits.values()):
            continue
        ids = [v[person] for v in visits.values()]
        if np.isfinite([fns[i] for i in ids]).all():
            match.append(ids)
    return np.array([[baseline[a], baseline[b]] for a, b, _ in match]), np.array(
        [[fns[i] for i in ids] for ids in match]
    )


def evaluate(values, coeffs):
    x, y = values
    n = len(x)
    out = {"n": n}
    counts = np.random.default_rng(225).multinomial(n, np.ones(n) / n, size=2000)
    for j, window in enumerate(["baseline", "early_change"]):
        z = x[:, 0] if not j else x[:, 1] - x[:, 0]
        out[window] = {}
        for a, key in enumerate(["FVC", "DLCO"]):
            decline = y[:, j, a] - y[:, 2, a]
            i, k = np.where(decline[:, None] > decline[None, :])
            w = counts[:, i] * counts[:, k]
            table = {}
            for label, coef in coeffs.items():
                where = {
                    "immune": [0, 1, 2],
                    "no_polymerase": list(range(6)),
                    "no_shelterin": [0, 1, 2, 3, 4, 6],
                    "link": list(range(8)),
                    "add": list(range(7)),
                }[label]
                v = z[:, where] @ coef[2:]
                pred = v[i] - v[k]
                wins = (pred > 0) + 0.5 * (pred == 0)
                table[label] = {
                    "loss": loss(pred).mean(),
                    "c": wins.mean(),
                    "range": interval((w @ wins) / w.sum(axis=1)),
                }
            out[window][key] = {"pairs": len(i), "scores": table}
    return clean(out)


def run(folder, blood, download=False):
    coef = {
        key: lung.weights(blood, key)
        for key in ("immune", "add", "link", "no_polymerase", "no_shelterin")
    }
    return evaluate(load(folder, download), coef)
