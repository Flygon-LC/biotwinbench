"""Cross-panel checks for the observation component. All outputs are aggregates."""

import csv
from contextlib import closing
from hashlib import sha256

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators import telomere_progression as sim

from .evaluate import HERE, cli
from .sources import FILES, get

ROOT = "https://raw.githubusercontent.com/NNoureen/EXTEND_datacodes/03d15d887077d34cb04e13f476976a44edda3557/Fig1/"
TABLES = {
    "glioma": (
        "GSC_Data_Fig1a.txt",
        "a5fe2ab5488530bb48f041790a32a4de7256beec57b9cff5952cb8dc385e1dbb",
        28,
    ),
    "bladder": (
        "BCL_Data_Fig1b.txt",
        "ce52045a013f583284dd69ceb0b9d10138de7e65f1b37b888c756d219ae32153",
        11,
    ),
    "lung": (
        "NSLC_Data_Fig1c.txt",
        "3dc82c413324d78ecb522dca76f52f551512d0ea173fbdcbe5b5ad4a14a4c8a3",
        15,
    ),
}
PLANS = {
    "BRIDGE.md": "6197c4070f7942f4e310f885c215f351123d7a5609e59f4a049d2be710fa2199",
    "ASSAYS.md": "6f08936214499b6b60e069b0f0d8c66de54a7fb503173feaeaa4d46f1589f9bb",
}


def load_panels(folder, download):
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(file, url, digest):
        p = folder / file
        if download and not p.exists():
            body = get(url)
            if sha256(body).hexdigest() != digest:
                raise ValueError("New assay source")
            p.write_bytes(body)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Source changed")
        return p

    for name, digest in PLANS.items():
        if sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Bridge plan changed")
    with closing(
        load_workbook(
            fetch("ext11.xlsx", *FILES["ext11.xlsx"]), read_only=True, data_only=True
        )
    ) as f:
        rows = list(f.worksheets[0].values)
    panels = []
    alternative = []
    keys = set()
    for name, (file, digest, n) in TABLES.items():
        with fetch(file, ROOT + file, digest).open() as f:
            source = list(csv.reader(f, delimiter="\t"))[1:]
        j = 0 if name == "glioma" else 6
        available = {
            r[j]: r
            for r in rows
            if isinstance(r[j + 3 if not j else j + 2], (int, float))
        }
        labels = [r[0] for r in source]
        if len(set(labels)) != n or len(labels) != n or keys.intersection(labels):
            raise ValueError("Panel overlap")
        keys.update(labels)
        a = np.array(
            [
                [available[k][i] for i in ([4, 1, 3] if not j else [9, 10, 8])]
                for k in labels
            ],
            float,
        )
        b = np.array(
            [[r[i] for i in ([4, 1, 3] if not j else [3, 4, 2])] for r in source], float
        )
        if not np.array_equal(a[:, 1:], b[:, 1:]) or (
            np.sum(a[:, 0] != b[:, 0]) != (11 if name == "bladder" else 0)
        ):
            raise ValueError("Conflicting measurements")
        panels.append(a)
        alternative.append(b)
    return panels, alternative


def cross(panels):
    errors = []
    for k, test in enumerate(panels):
        train = panels[:k] + panels[k + 1 :]
        weights = [
            np.zeros(2),
            np.ones(2) / 2,
            sim.enzyme_weights(train, (0,)),
            sim.enzyme_weights(train, (1,)),
            sim.enzyme_weights(train),
        ]
        x = sim.calibrated(test, test)
        errors.append(np.mean((x[:, :2] @ np.array(weights).T - x[:, 2:]) ** 2, axis=0))
    return np.array(errors)


def analyze(panels):
    names = ["none", "equal", "rna", "extend", "linked"]
    risk = cross(panels)
    rng = np.random.default_rng(499)
    draws = np.array(
        [
            cross([p[rng.integers(len(p), size=len(p))] for p in panels]).mean(axis=0)
            for _ in range(2000)
        ]
    )
    gains = 100 * (1 - draws[:, [-1]] / draws[:, :-1])
    bounds = {
        k: np.quantile(gains[:, i], [0.025, 0.975]).tolist()
        for i, k in enumerate(names[:-1])
    }
    return {
        "weights": sim.enzyme_weights(panels).tolist(),
        "mse": {
            name: dict(zip(names, err, strict=True))
            for name, err in zip(
                [*TABLES, "average"], [*risk, risk.mean(axis=0)], strict=True
            )
        },
        "gain": dict(
            zip(
                names[:-1],
                100 * (1 - risk[:, -1].mean() / risk[:, :-1].mean(axis=0)),
                strict=True,
            )
        ),
        "ranges": bounds,
        "omit": {
            k: dict(
                zip(
                    names[:-1],
                    100
                    * (
                        1
                        - np.delete(risk, i, axis=0)[:, -1].mean()
                        / np.delete(risk, i, axis=0)[:, :-1].mean(axis=0)
                    ),
                    strict=True,
                )
            )
            for i, k in enumerate(TABLES)
        },
        "met": bool(
            (risk[:, [-1]] < risk[:, 2:4]).all()
            and min(bounds[k][0] for k in ["rna", "extend"]) > 0
        ),
    }


def run(folder, download):
    a, b = load_panels(folder, download)
    return {"plans": PLANS, "paper": analyze(a), "authors": analyze(b)}


if __name__ == "__main__":
    cli(run, "assay.json")
