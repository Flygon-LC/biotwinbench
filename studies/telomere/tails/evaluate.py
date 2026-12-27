"""Read the pinned studies, perform the transfer, and write aggregate diagnostics only."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_tails as m
from studies.telomere.boundary import reference, sources

HERE = Path(__file__).resolve().parent
PLAN = "252c9e5ca8da2dbcc77d1d2a2aff08deb550b71b74dd5dbc23017df0077b6f86"
COMPARATORS = ("assembly", "pooled")
TESTS = {
    "main": (5, 0.25),
    "three": (3, 0.25),
    "ten": (10, 0.25),
    "low": (5, 0.15),
    "high": (5, 0.35),
}


def check_plan():
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    manifest = json.loads(Path(sources.__file__).with_name("sources.json").read_text())
    left, right = (
        {Path(k).name.split(".")[0] for k in manifest if k.startswith(prefix)}
        for prefix in sources.OTHER.values()
    )
    if left & right or len(left) != 51 or len(right) != 22:
        raise ValueError("Overlapping or missing samples")


def reference_data(folder, download):
    _, a, b = reference.read(reference.get_inputs(folder, download))

    def as_table(block):
        result = {}
        for name, v in block.items():
            match = re.fullmatch(r"(\d+)([pq])([PM])", name)
            if not match or int(match[1]) not in range(1, 23):
                continue
            chrom = int(match[1])
            if match[2] == "p" and chrom not in m.SIDES:
                continue
            mat = np.zeros((len(v), 7))
            mat[:, 0] = v
            if not np.isfinite(mat).all() or np.any(mat[:, 0] <= 0):
                raise ValueError("Bad reference")
            result[
                chrom, b"-" if match[2] == "p" else b"+", 1 if match[3] == "P" else 2
            ] = mat
        return result

    return [(as_table(a), as_table(b), 0)]


def loss(g, y, p):
    return m.weights(g) @ ((y - p) ** 2)


def gain(base, new):
    return 100 * (1 - new / base)


def scores(panel, y, preds):
    w = m.weights(panel.sample)
    return {
        name: {
            "rmse_pp": 100 * np.sqrt(loss(panel.sample, y, p)),
            "direction_pct": 100
            * w
            @ (0.5 + 0.5 * np.sign(np.round(y, 11) * np.round(p, 11))),
        }
        for name, p in preds.items()
    }


def compare(panel, y, new, base):
    group = panel.sample
    g = np.unique(group)
    err = np.column_stack(((y - base) ** 2, (y - new) ** 2))
    risks = np.array([err[group == k].mean(axis=0) for k in g])
    rng = np.random.default_rng(5031)
    draws = risks[rng.integers(len(g), size=(9999, len(g)))].mean(axis=1)
    wins = risks[:, 0] - risks[:, 1]
    signed = rng.choice([-1.0, 1.0], size=(9999, len(g))) @ wins
    limits = []
    for column in [group, panel.chromosome]:

        def omit(k, column=column):
            keep = column != k
            return gain(*(m.weights(group[keep]) @ err[keep]))

        limits.append(min(omit(k) for k in np.unique(column)))
    return {
        "gain": gain(*risks.mean(axis=0)),
        "range": np.percentile(gain(*draws.T), [2.5, 97.5]).tolist(),
        "flip": (1 + int(np.sum(signed >= wins.sum() - 1e-12))) / 10000,
        "improved": int(sum(wins > 0)),
        "worst_sample": limits[0],
        "worst_chromosome": limits[1],
    }


def matching(panel, model, base):
    if not panel.sides:
        return {
            "swap_gain": gain(
                loss(panel.sample, panel.y, 2 * base - model),
                loss(panel.sample, panel.y, model),
            )
        }
    # Mismatch the incremental prediction, preserving its exact chromosome and baseline.
    ok = []
    wrong = []
    for j, c in enumerate(panel.chromosome):
        peers = (panel.chromosome == c) & (panel.sample != panel.sample[j])
        if peers.any():
            ok.append(j)
            wrong.append(np.mean((panel.y[j] - base[j] - (model - base)[peers]) ** 2))
    w = m.weights(panel.sample[ok])
    return {
        "pairs": len(ok),
        "swap_gain": gain(w @ wrong, w @ ((panel.y[ok] - model[ok]) ** 2)),
    }


def experiment(data, external, sides):
    output = {}
    for name, (depth, cutoff) in TESTS.items():
        train, test = [
            m.make(data[k], sides, depth, cutoff) for k in ("nanopore", "fiber")
        ]
        row = {
            "development": [len(set(train.sample)), len(train.y)],
            "transfer": [len(set(test.sample)), len(test.y)],
        }
        output[name] = row
        if len(set(train.sample)) < 3:
            continue
        fits = {k: m.fit(train, k) for k in m.MODELS}
        pred = m.predict(test, fits)
        row["comparison"] = {
            k: gain(
                loss(test.sample, test.y, pred[k]),
                loss(test.sample, test.y, pred["linked"]),
            )
            for k in COMPARATORS
        }
        if name != "main":
            continue
        row["penalty"] = {k: v[1] for k, v in fits.items()}
        row["scores"] = scores(test, test.y, pred)
        row["paired"] = {
            k: compare(test, test.y, pred["linked"], pred[k])
            for k in COMPARATORS + ("equal", "technical", "mean")
        }
        row["specificity"] = {
            k: matching(test, pred["linked"], pred[k]) for k in COMPARATORS
        }
        row["content"] = {
            k: compare(test, test.content, pred["linked"], pred[k]) for k in COMPARATORS
        }
        ext = m.make(external, sides, depth, cutoff)
        independent = m.predict(
            ext, {k: fits[k] for k in ("length", "length_curve", "curve")}
        )
        row["reference"] = {
            "pairs": len(ext.y),
            "scores": scores(ext, ext.y, independent),
        }
    primary = output["main"]
    for k in COMPARATORS:
        d = primary["paired"][k]
        d["passes"] = bool(
            d["gain"] >= 5
            and min(
                d["range"][0],
                d["worst_sample"],
                d["worst_chromosome"],
                primary["specificity"][k]["swap_gain"],
                primary["content"][k]["gain"],
            )
            > 0
            and d["flip"] <= 0.0125
            and all(
                v["comparison"][k] > 0 for v in output.values() if "comparison" in v
            )
        )
    return output


def run(data, external):
    check_plan()
    raw = {
        "plan": PLAN,
        **{
            name: experiment(data, external, name == "sides")
            for name in ("sides", "copies")
        },
    }
    return json.loads(
        json.dumps(raw, allow_nan=False), parse_float=lambda x: round(float(x), 6)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    check_plan()
    report = run(
        sources.load(args.cache, args.download),
        reference_data(args.cache, args.download),
    )
    path = HERE / "results.json"
    text = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if args.save:
        with path.open("x") as f:
            f.write(text)
    if path.read_text() != text:
        raise ValueError("Replay mismatch")
    print("Verified both contrasts, sensitivities and reference transfer.")


if __name__ == "__main__":
    main()
