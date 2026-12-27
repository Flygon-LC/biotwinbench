"""Read verified public summary trees and colony assays, without exporting individual data."""

import csv
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from studies.telomere.colonylink.sources import CML, A
from studies.telomere.colonylink.sources import FILES as CML_FILES
from studies.telomere.tissues.colonies import FILE, SOURCE
from studies.telomere.tissues.sources import verify

HERE = Path(__file__).parent
RDS = {
    "PDD_A.RDS": "ffea2d977f85d9aefde064b5cfec2deb0cd1c0e1c311572b65bb1151574bd5af",
    "PDD_B.RDS": "f00047e1282a0a49791af2ebced861bfaaf087161fd98c3701bbbbc71c35e2c4",
}
TREES = {
    "tree_AX001_4_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_AX001_4_01_standard_rho01.tree",
        "7a4e3b07cd63b6c9b01cb2b3505c7d23f8c86fb0aba92d178972fa7334ee639b",
    ),
    "tree_KX001_4_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_KX001_4_01_standard_rho01.tree",
        "9554e4cedf38b1fe24af304d018fef158545cd9d67614ad9da3f81deace101df",
    ),
    "tree_KX002_2_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_KX002_2_01_standard_rho01.tree",
        "e6ab936ec465f427dd332b97cb74fd39d5548fdec992ccbc46a0a8e41087ea99",
    ),
    "tree_KX003_5_01_standard_rho01_final.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_KX003_5_01_standard_rho01_final.tree",
        "ea04fd56a3d8ecd4a80d5c385b72919a7b0093dff7291f3a82df10a867bd83c9",
    ),
    "tree_KX004_4_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_KX004_4_01_standard_rho01.tree",
        "f4b5ba31c977764f4a2784962308b0f084020293ef8dcb010e65352ad4268730",
    ),
    "tree_KX007_2_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_KX007_2_01_standard_rho01.tree",
        "477c1c1d43b69de3fba580af8764e013bfeb65acc6bb0cb50e130a528c6e0c3c",
    ),
    "tree_KX008_2_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_KX008_2_01_standard_rho01.tree",
        "bb0b83b31e733db089f14f562212d28b183e0ace5cc17462813c87992fac77d9",
    ),
    "tree_SX001_5_01_standard_rho01.tree": (
        "https://raw.githubusercontent.com/emily-mitchell/normal_haematopoiesis/23d221e8d125d78c1e8bcbe05d41d0f3594b0cfb/8_driver_modelling/input/tree_SX001_5_01_standard_rho01.tree",
        "0840f6bb495d7ee7ade5c39d0dfce8f708dcd6174b768191f94d9280dc6a1ef2",
    ),
}
FILES = {
    A: CML_FILES[A],
    FILE: SOURCE,
    **TREES,
    **{f: (CML + "cache/" + f, h) for f, h in RDS.items()},
}


def newick(line):
    """Parse the unquoted Newick subset in the pinned summaries."""
    tokens = re.findall(r"[(),:;]|[^(),:;\s]+", line)
    edges = []
    i = 0

    def visit(parent):
        nonlocal i
        node = i
        label = ""
        if tokens[i] == "(":
            i += 1
            visit(node)
            while tokens[i] == ",":
                i += 1
                visit(node)
            if tokens[i] != ")":
                raise ValueError("Unclosed clade")
            i += 1
            if tokens[i] not in (":", ";", ",", ")"):
                i += 1
        else:
            label = tokens[i]
            i += 1
        if parent is not None:
            if tokens[i] != ":":
                raise ValueError("Missing length")
            edges.append((parent, node, float(tokens[i + 1]), label))
            i += 2

    visit(None)
    if tokens[i:] != [";"]:
        raise ValueError("Unexpected suffix")
    return edges


def cml_trees(folder):
    raw = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            str(HERE / "extract.R"),
            *[str(folder / f) for f in RDS],
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pieces = raw.split("TREE\n")
    if len(pieces) != 10 or pieces[0]:
        raise ValueError("Unexpected CML tree archive")
    for part in pieces[1:]:
        yield [
            (int(u), int(v), float(length), label)
            for u, v, length, label in (line.split("\t") for line in part.splitlines())
        ]


def paths(trees):
    """Recover each tip's path of branch identifiers and nonnegative lengths."""
    index = {}
    for tree_id, edges in enumerate(trees):
        parents = {v: (u, w) for u, v, w, _ in edges}
        roots = {u for u, _, _, _ in edges} - set(parents)
        if len(roots) != 1 or len(parents) != len(edges):
            raise ValueError("Not a tree")
        for _, tip, _, label in edges:
            if not label:
                continue
            if label in index:
                raise ValueError("Duplicate tip")
            ancestors = {}
            while tip in parents:
                u, w = parents[tip]
                if tip in ancestors or not np.isfinite(w) or w < 0:
                    raise ValueError("Invalid path")
                ancestors[tip] = w
                tip = u
            index[label] = (tree_id, ancestors)
    return index


@dataclass
class Block:
    donor: str
    x: np.ndarray
    y: np.ndarray
    mutation: np.ndarray
    topology: np.ndarray
    distance: np.ndarray
    earlier: int = 0


def block(data, earlier=0):
    patients, ids, ancestry, values = zip(*data)
    if len(set(patients)) != 1 or len(set(ids)) != 1:
        raise ValueError("Crossed donor or tree")
    vertices = sorted(set().union(*ancestry))
    lookup = {v: i for i, v in enumerate(vertices)}
    z = np.zeros((len(data), len(vertices)))
    t = np.zeros_like(z)
    for i, chain in enumerate(ancestry):
        for branch, w in chain.items():
            z[i, lookup[branch]] = np.sqrt(w)
            t[i, lookup[branch]] = 1

    def gram(a):
        h = a @ a.T
        lengths = np.diag(h)
        if min(lengths) <= 0:
            raise ValueError("Missing path length")
        return h / np.sqrt(np.outer(lengths, lengths)), lengths[
            :, None
        ] + lengths - 2 * h

    k, dist = gram(z)
    age = gram(t)[0]
    matrix = np.log(np.array(values))
    return Block(patients[0], matrix[:, :2], matrix[:, 2], k, age, dist, earlier)


def groups(rows, trees, cml, *, diagnostic=False):
    metadata = {}
    key = "Sample" if cml else "PDID"
    counts = Counter(r[key] for r in rows)
    pooled = defaultdict(list)
    series = defaultdict(lambda: defaultdict(list))
    donor_trees = {}
    matches = 0
    for r in rows:
        if counts[r[key]] != 1 or r[key] not in trees:
            continue
        tree, chain = trees[r[key]]
        matches += 1
        if cml:
            donor = r["Patient"]
            visit = float(r["age_at_sample_exact"])
            status = "BCR::ABL1" in r["driver3"]
            label = donor, visit, r["run_id.uniq"], status
            cols = ("Seq.X", "nsub_adj", "Length")
        else:
            if r["cell_type"] != "HSC":
                continue
            donor = r["donor_id"]
            label = donor, r["platform"], r["sample_type"], r["timepoint"]
            cols = ("mean_depth", "sub_adj", "tel_length")
        if donor_trees.setdefault(donor, tree) != tree:
            raise ValueError("Ambiguous donor")
        if any(r[c] in ("NA", "") for c in cols):
            continue
        obs = [float(r[c]) for c in cols]
        if min(obs) <= 0 or not np.isfinite(obs).all():
            continue
        line = donor, tree, chain, obs
        if diagnostic:
            metadata[id(line)] = [
                float(r[k]) for k in ("Insert_mean", "Insert_sd", "Read_length")
            ]
        pooled[label].append(line)
        if cml:
            series[donor, status][visit].append(line)
    if len(set(donor_trees.values())) != len(donor_trees):
        raise ValueError("Ambiguous tree")
    if cml and matches != 834:
        raise ValueError("Missing CML tips")
    if diagnostic:
        return {k: v for k, v in pooled.items() if len(v) >= 6}, metadata
    late = []
    for split in series.values():
        if len(split) != 2:
            continue
        a, b = [split[t] for t in sorted(split)]
        if len(a) >= 6 and len(b) >= 3:
            late.append(block(a + b, len(a)))
    return [block(v) for v in pooled.values() if len(v) >= 6], late


def load(folder, download=False):
    folder = verify(folder, download, FILES)
    with (folder / FILE).open() as f:
        stem, _ = groups(
            list(csv.DictReader(f)),
            paths(newick((folder / k).read_text()) for k in TREES),
            False,
        )
    with (folder / A).open() as f:
        cml, late = groups(list(csv.DictReader(f)), paths(cml_trees(folder)), True)
    return stem, cml, late
