"""Two separately reported follow-up tests."""

import csv
import gzip
import hashlib
from collections import defaultdict
from urllib.request import urlretrieve

import numpy as np

from .sources import GENES, GEO, PANELS


def array_profile(folder, download=False):
    files = {
        "array.gz": (
            GEO.replace("series/", "platforms/")
            + "GPL10nnn/GPL10558/annot/GPL10558.annot.gz",
            "c914fdbe1130906ce3b9c97f5a75280591c89c617c168fb687c641f683e76b45",
        ),
        "41714.mat.gz": (
            GEO + "GSE41nnn/GSE41714/matrix/GSE41714_series_matrix.txt.gz",
            "cdc406b62ffb45c95328e557976fe547adb99190331d65e1ccfe6dd790545aa2",
        ),
    }
    for file, (url, h) in files.items():
        path = folder / file
        if download and not path.exists():
            urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != h:
            raise ValueError("Array input changed")
    with gzip.open(folder / "array.gz", "rt") as f:
        names = {
            r[0]: r[2]
            for r in csv.reader(f, delimiter="\t")
            if len(r) > 2 and r[0].startswith("ILMN") and r[2] in GENES
        }
    parts = defaultdict(list)
    with gzip.open(folder / "41714.mat.gz", "rt") as f:
        for r in csv.reader(f, delimiter="\t"):
            if (
                r
                and r[0] == "!Sample_characteristics_ch1"
                and r[1].startswith("doubling time")
            ):
                labels = [x.split(": ")[1] for x in r[1:]]
            if r and r[0] in names:
                parts[names[r[0]]].append(np.array(r[1:], float))
    if (
        labels != ["2", "2", "3", "5", "7", "10", "12", "14", "15", "20", "30", ">30"]
        or set(parts) != GENES
    ):
        raise ValueError("Incomplete array coverage")
    values = {
        k: np.mean(v, axis=0) * (-1 if k == "LMNB1" else 1) for k, v in parts.items()
    }
    a = np.stack(
        [np.mean([values[g] for g in p.split()], axis=0) for p in PANELS.values()],
        axis=1,
    )
    return np.vstack([a[:2].mean(axis=0), a[2:]]).tolist()


def examples(series):
    result = []
    for i, s in enumerate(series):
        history = []
        sen = None
        cov = None
        for v in s["visits"]:
            p, div = v["p"], v["div"]
            t, marker, growth = v["assays"]
            if marker is not None:
                sen = (p, marker)
            if t is None:
                continue
            if t <= 0:
                raise ValueError("Invalid T/S")
            if len(history) >= 2 and cov is not None:
                gap = p - history[-1][0]
                if 1 <= gap <= 4:
                    result.append(((s["line"], i), list(history), gap, cov, t))
            history.append((p, div, t))
            cov = None
            if len(history) > 1 and sen is not None and growth is not None:
                prev, _, before = history[-2]
                cov = (
                    v["day"],
                    growth,
                    sen[1],
                    p - sen[0],
                    before,
                    t - before,
                    p - prev,
                )
    return result


def filtered_fit(training, test):
    from biotwinbench.simulators.telomere_dynamics import SignalFilter, train

    if {s["line"] for s in training} & {s["line"] for s in test}:
        raise ValueError("Line was reused")
    rows = examples(training)
    n = len(rows)
    rows.extend(examples(test))
    group, histories, gaps, cov, y = zip(*rows, strict=True)
    day, growth, sen, lag, before, change, elapsed = np.array(cov).T
    p, d, last = np.array([h[-1] for h in histories]).T
    y = np.array(y)
    # Add no information from the eventual assay beyond the requested horizon.
    base = np.column_stack([p, day, gaps, last, change, elapsed])
    more = np.column_stack([growth, sen, lag])

    def correction(x, raw):
        fn = train(x[:n], y[:n] - raw[:n], group[:n])
        return raw[n:] + fn(x[n:])[:, 0]

    local = np.column_stack([base, d])
    forecasts = {
        "last": last[n:],
        "average": (last[n:] + before[n:]) / 2,
        "local": correction(local, last),
        "passage_only": correction(base, last),
        "local_markers": correction(np.column_stack([local, more]), last),
    }
    for clock in ("flat", "p", "div"):
        model = SignalFilter.calibrate(training, clock)
        raw = np.array([model.forecast(h, g) for h, g in zip(histories, gaps)])
        forecasts[clock] = raw[n:]
        x = local if clock == "div" else base
        forecasts[clock + "_corrected"] = correction(x, raw)
        forecasts[clock + "_markers"] = correction(np.column_stack([x, more]), raw)
    return group[n:], {k: pred - y[n:] for k, pred in forecasts.items()}


def filter_test(series):
    from biotwinbench.simulators.telomere_dynamics import weights

    dev = [s for s in series if s["part"] != "1"]
    test = [s for s in series if s["part"] == "1"]
    scores = defaultdict(dict)
    counts = {}
    for line in sorted({s["line"] for s in series}):
        group, errors = filtered_fit(
            [s for s in dev if s["line"] != line],
            [s for s in series if s["line"] == line],
        )
        counts[line] = len(group)
        for k, e in errors.items():
            scores[k][line] = weights(group) @ e**2
    holdout = {s["line"] for s in test}
    metrics = {}
    for k, v in scores.items():
        metrics[k] = {
            "development": np.mean([m for l, m in v.items() if l not in holdout]),
            "part1": np.mean([m for l, m in v.items() if l in holdout]),
            "by_line": v,
        }
    return {"n": counts, "scores": metrics}


def direct_checks(series, external):
    """Direct horizon-specific rules trained on the same two-visit input."""
    from biotwinbench.simulators.telomere_dynamics import train

    groups, states = [], []
    for i, s in enumerate(series):
        values = np.array([r["rna"] for r in s["visits"] if r["rna"] is not None])
        for j in range(len(values) - 3):
            groups.append((s["line"], i))
            states.append(values[j + 1 : j + 4] - values[j])
    a = np.array(states)
    report = {k: {} for k in external}
    for mask in (True, False):
        mode = "missing" if mask else "full"
        for method in ("own", "cycling", "linked"):
            rules = []
            for j in range(4):
                idx = [] if mask else [j]
                if method == "linked":
                    idx += [h for h in range(4) if h != j]
                if method == "cycling":
                    idx += [4]
                ref = 0.0 if mask else a[:, 0, j, None]
                rules.append(
                    (idx, train(a[:, 0, :][:, idx], a[:, 1:, j] - ref, groups))
                )
            for name, visits in external.items():
                v = np.asarray(visits)
                errors = []
                for i in range(len(v) - 3):
                    diffs = v[i + 1] - v[i]
                    origin = []
                    for j, (idx, rule) in enumerate(rules):
                        pred = v[i + int(not mask), j] + rule(diffs[idx])
                        origin.append((pred - v[i + 2 : i + 4, j]) ** 2)
                    errors.append(origin)
                report[name].setdefault(mode, {})[method] = np.mean(errors)
    return report
