"""Standalone, retrospective cross-domain measurement prediction. No composite points."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
from random import Random, SystemRandom
from statistics import fmean, median, pstdev

from ..loader import repo_root
from .rounds import digest, read, write

PROTOCOL = "measurement-transfer-1"
PANELS = {
    "nhanes": {
        "suite": "clinical_longitudinal",
        "files": ("clin01_nhanes_train_2011_2012.tsv", "clin01_nhanes_test_2015_2016.tsv"),
        "counts": (600, 180),
        "description": "Selected 2011-12 to perturbed 2015-16 NHANES-derived measurements",
        "target": "hba1c_pct",
        "features": "glucose_mg_dl albumin_g_dl sbp_mmhg dbp_mmhg pulse_bpm "
        "creatinine_mg_dl bun_mg_dl alt_u_l ast_u_l wbc_k_ul "
        "mcv_fl rdw_pct hgb_g_dl platelets_k_ul",
    },
    "gtex": {
        "suite": "wholebody_organs",
        "files": ("org01_gtex_train_liver_kidney.tsv", "org01_gtex_brain_test.tsv"),
        "counts": (212, 45),
        "description": "GTEx v8 liver to donor-disjoint brain cortex, log2(TPM + 1)",
        "target": "GDF15",
        "features": "CDKN1A DUSP1 CCL2 COL1A1 COL3A1 IRF1 HMOX1 LMNB1 SESN1 "
        "DDB2 ZMAT3 G6PD TLR3 ATM PSMB10 FOS",
    },
}
PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def _load(name):
    spec = PANELS[name]
    folder = repo_root() / "benchmarks" / spec["suite"] / "data"
    checks = read(folder / "PROVENANCE.json")["bundled_data_files_sha256"]
    features, target = spec["features"].split(), spec["target"]
    if target in features or len(set(features)) != len(features):
        raise ValueError("invalid feature whitelist")
    panels, ids, covariates = [], set(), set()
    for j, filename in enumerate(spec["files"]):
        path = folder / filename
        if sha256(path.read_bytes()).hexdigest() != checks[filename]["sha256"]:
            raise ValueError("cohort provenance mismatch")
        observations = []
        with path.open(encoding="utf8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if name == "gtex":
                    if not j and row["organ"] == "kidney_cortex":
                        continue  # use one training tissue, no repeated donor across tissues
                    if row["organ"] != ("liver", "brain_cortex")[j]:
                        raise ValueError("unexpected tissue")
                    uid = row[("train_sample_id", "brain_donor_id")[j]]
                    block = uid
                else:
                    uid = row["sample_id"]
                    block = (row["age_yr"], row["sex"])
                x = tuple(float(row[k]) for k in features)
                y = float(row[target])
                if not all(map(isfinite, (*x, y))) or not uid or uid in ids or x in covariates:
                    raise ValueError("duplicate identifier, repeated predictor row or invalid value")
                ids.add(uid)
                covariates.add(x)
                observations.append((list(x), y, block))
        if len(observations) != spec["counts"][j]:
            raise ValueError("unexpected cohort size")
        panels.append(observations)
    return panels


def _packet(name, rng):
    train, test = _load(name)
    spec = PANELS[name]
    # Fixed training order keeps ridge tuning independent of packet randomization.
    blocks = {g: i for i, g in enumerate(dict.fromkeys(row[2] for row in test))}
    rng.shuffle(test)
    masked, outcomes = {}, {}
    for i, (x, y, group) in enumerate(test):
        token = f"r{i:03d}"
        masked[token] = x
        outcomes[token] = [y, blocks[group]]
    public = dict(
        description=spec["description"],
        target=spec["target"],
        features=spec["features"].split(),
        train=[[x, y] for x, y, _ in train],
        test=masked,
    )
    return public, outcomes


def new(folder, practice_seed=None):
    rng = SystemRandom() if practice_seed is None else Random(practice_seed)
    mode = "blind" if practice_seed is None else "practice"
    public = dict(
        protocol=PROTOCOL,
        mode=mode,
        panels={},
        prompt=(
            "Predict one finite target per anonymous test row using train [features,target] pairs. "
            "The metric is mean absolute error per panel. No external data, lookup, linking "
            "or repository access. Return {packet_id, predictions:{panel:{row_id:number}}}. "
            "Research exercise on retrospective data only."
        ),
    )
    keys = {}
    for name in PANELS:
        public["panels"][name], keys[name] = _packet(name, rng)
    packet_id = digest(public)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    (folder / "public").mkdir()
    (folder / "private").mkdir(mode=0o700)
    write(folder / "public/packet.json", dict(packet_id=packet_id, **public))
    write(folder / "private/key.json", dict(packet_id=packet_id, labels=keys, checksum=digest(keys)))
    return dict(packet_id=packet_id, mode=mode, sizes={k: len(v) for k, v in keys.items()})


def _solve(matrix):
    """Partial-pivot elimination for a small positive definite ridge system."""
    for j in range(len(matrix)):
        k = max(range(j, len(matrix)), key=lambda i: abs(matrix[i][j]))
        matrix[k], matrix[j] = matrix[j], matrix[k]
        pivot = matrix[j][j]
        matrix[j] = [x / pivot for x in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j:
                matrix[i] = [v - row[j] * c for v, c in zip(row, matrix[j])]
    return [row[-1] for row in matrix]


def _fit(rows, penalties):
    cols = list(zip(*(x for x, _ in rows)))
    mu, sd = list(map(fmean, cols)), [pstdev(c) or 1.0 for c in cols]
    z = [[(x - m) / s for x in col] for col, m, s in zip(cols, mu, sd)]
    response = [y for _, y in rows]
    intercept = fmean(response)
    center = [y - intercept for y in response]
    equations = [[fsum(a * b for a, b in zip(left, right)) for right in z + [center]] for left in z]
    for penalty in penalties:
        matrix = [row.copy() for row in equations]
        for i, row in enumerate(matrix):
            row[i] += penalty
        weights = [w / s for w, s in zip(_solve(matrix), sd)]
        yield lambda x, w=weights: intercept + fsum((a - b) * c for a, b, c in zip(x, mu, w))


def _ridge(train):
    # Deterministic five-fold assessment using only the source sample.
    order = list(train)
    Random(703).shuffle(order)
    loss = [0.0] * len(PENALTIES)
    for f in range(5):
        holdout = order[f::5]
        fit = [item for i, item in enumerate(order) if i % 5 != f]
        for i, predict in enumerate(_fit(fit, PENALTIES)):
            loss[i] += fsum(abs(y - predict(x)) for x, y in holdout)
    penalty = PENALTIES[loss.index(min(loss))]
    return next(_fit(order, [penalty])), penalty


def baseline(packet, method="ridge"):
    if method not in ("ridge", "median"):
        raise ValueError("unknown prediction method")
    predictions = {}
    for name, panel in packet["panels"].items():
        if method == "ridge":
            predict, _ = _ridge(panel["train"])
        else:
            value = median(y for _, y in panel["train"])
            predict = lambda x: value
        predictions[name] = {k: predict(x) for k, x in panel["test"].items()}
    return dict(packet_id=packet["packet_id"], predictions=predictions)


def _score(panel, keys, predictions, draws):
    predict, penalty = _ridge(panel["train"])
    constant = median(y for _, y in panel["train"])
    blocks = defaultdict(list)
    for k, x in panel["test"].items():
        y, block = keys[k]
        blocks[block].append((abs(predictions[k] - y), abs(predict(x) - y), abs(constant - y)))

    def metrics(sample):
        errors = [pair for group in sample for pair in group]
        candidate, ridge, med = map(fmean, zip(*errors))
        return candidate, ridge, med, 1 - candidate / ridge, ridge - candidate, med - candidate

    grouped = [blocks[i] for i in sorted(blocks)]
    candidate, ridge, med, skill, difference, median_gain = metrics(grouped)
    rng = Random(202612)
    pairs = [metrics(rng.choices(grouped, k=len(grouped)))[3:] for _ in range(draws)]

    def interval(i):
        v = sorted(row[i] for row in pairs)
        return [v[int(0.025 * draws)], v[int(0.975 * draws)]]

    ridge_interval, median_interval = interval(1), interval(2)
    return dict(
        rows=len(keys),
        blocks=len(blocks),
        candidate_mae=candidate,
        ridge_mae=ridge,
        train_median_mae=med,
        ridge_penalty=penalty,
        skill_vs_ridge=skill,
        paired_skill_ci95=interval(0),
        mae_reduction_vs_ridge=difference,
        paired_ridge_gain_ci95=ridge_interval,
        mae_reduction_vs_median=median_gain,
        paired_median_gain_ci95=median_interval,
        both_gain_intervals_positive=min(ridge_interval[0], median_interval[0]) > 0,
    )


def grade(folder, submission, draws=2000):
    if type(draws) is not int or draws < 100:
        raise ValueError("need at least 100 bootstrap draws")
    packet = read(folder / "public/packet.json")
    key = read(folder / "private/key.json")
    pid = packet.pop("packet_id")
    if (
        digest(packet) != pid
        or key["packet_id"] != pid
        or digest(key["labels"]) != key["checksum"]
        or submission.get("packet_id") != pid
    ):
        raise ValueError("wrong or modified transfer packet")
    outputs = submission.get("predictions")
    if not isinstance(outputs, dict) or outputs.keys() != PANELS.keys():
        raise ValueError("submit both panels")
    for name, values in outputs.items():
        if (
            not isinstance(values, dict)
            or values.keys() != packet["panels"][name]["test"].keys()
            or not all(type(v) in (int, float) and abs(v) < 1e12 for v in values.values())
        ):
            raise ValueError("missing, extra or invalid prediction")
    if packet["mode"] == "blind":
        receipt = folder / "private/submission.json"
        if not receipt.exists():
            write(receipt, submission)
        elif digest(read(receipt)) != digest(submission):
            raise ValueError("blind submission already frozen")
    return dict(
        protocol=PROTOCOL,
        packet_id=pid,
        mode=packet["mode"],
        submission=digest(submission),
        paired_bootstrap_draws=draws,
        panels={n: _score(p, key["labels"][n], outputs[n], draws) for n, p in packet["panels"].items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("new")
    start.add_argument("folder", type=Path)
    start.add_argument("--practice-seed", type=int)
    control = sub.add_parser("baseline")
    control.add_argument("packet", type=Path)
    control.add_argument("--method", choices=("ridge", "median"), default="ridge")
    score = sub.add_parser("grade")
    score.add_argument("folder", type=Path)
    score.add_argument("submission", type=Path)
    args = parser.parse_args()
    if args.action == "new":
        out = new(args.folder, args.practice_seed)
    elif args.action == "baseline":
        out = baseline(read(args.packet), args.method)
    else:
        out = grade(args.folder, read(args.submission))
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
