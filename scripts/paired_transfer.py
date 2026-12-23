"""Reproduce the unranked, paired BioTwinBench 3.0 comparisons from local records."""

import argparse
from pathlib import Path

from biotwinbench.challenge import transfer
from biotwinbench.challenge import transfer_engine as engine
from biotwinbench.challenge.twin_v2 import read, serialized
from scripts import build_transfer

ROOT = Path("evals/transfer_v3")
SEED = 20261223
RESAMPLES = 2000


def resample(clusters, forecasts):
    """Return original then resampled MSEs by model and outcome, with fixed maps."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    samples = {}
    for k in (*engine.PANELS, "crypt"):
        # Both assays share a donor. Average *squared* errors within donor
        # before drawing, so having more crypts never increases donor weight.
        coefficients = np.asarray(
            [
                m["telomere"] + m["polymerase"] if k == "crypt" else m[k]
                for m in forecasts
            ]
        ).transpose(0, 2, 1)
        losses = np.array(
            [
                np.square(np.asarray(record) @ coefficients).mean(axis=1)
                for record in clusters[k]
            ]
        )
        n = len(losses)
        draws = np.empty((RESAMPLES + 1, *losses.shape[1:]))
        draws[0] = losses.mean(axis=0)
        for draw in draws[1:]:
            # One set of indices across models, persistence, modes and horizons.
            draw[:] = losses[rng.integers(n, size=n)].mean(axis=0)
        if k == "crypt":
            samples["telomere"] = draws[:, :, :1]
            samples["polymerase"] = draws[:, :, 1:]
        else:
            samples[k] = draws
    return samples


def scores(loss, baseline, target):
    """Use the same per-component and weighted six-place rounding as replay."""
    unmasked = transfer.diagnose(loss, baseline, target)["unmasked"]["score"]
    return unmasked, transfer.weighted(engine.combine(loss, baseline)[1])


def series(forecasts, target, clusters):
    import numpy as np

    samples = resample(clusters, forecasts.values())
    moments = {k: v["moment"] for k, v in target.items()}
    reference = engine.errors(forecasts["reference"], moments)
    ref = list(forecasts).index("reference")
    baseline = [
        {k: v[i, ref].tolist() for k, v in samples.items()}
        for i in range(RESAMPLES + 1)
    ]
    result = {}
    for j, (name, maps) in enumerate(forecasts.items()):
        values = np.array(
            [
                scores({k: v[i, j].tolist() for k, v in samples.items()}, base, target)
                for i, base in enumerate(baseline)
            ]
        )
        point = scores(engine.errors(maps, moments), reference, target)
        # The published moments have 12 decimal places. Allow one last-place
        # point difference, then use the official point for the reported gain.
        if not np.allclose(values[0], point, rtol=0, atol=1.01e-6):
            raise ValueError(f"Direct and aggregate points disagree for {name}")
        values[0] = point
        result[name] = values
    return result


def comparison(differences):
    import numpy as np

    low, high = np.percentile(differences[1:], [2.5, 97.5], method="linear")
    return {
        "delta": round(float(differences[0]), 6),
        "lower": round(float(low), 6),
        "upper": round(float(high), 6),
    }


def summarize(slug, values):
    row = {"slug": slug}
    comparators = {"off": (slug, "off"), "local": "local", "ridge": "ridge"}
    for i, metric in enumerate(("unmasked", "overall")):
        row[metric] = {
            label: comparison(values[slug][:, i] - values[key][:, i])
            for label, key in comparators.items()
        }
    row["passes"] = all(
        row["unmasked"][key]["delta"] > 0 and row["unmasked"][key]["lower"] > 0
        for key in ("off", "local")
    )
    return row


def pairwise(scored, values):
    """Supplementary Overall gaps for every ranked pair, with no effect on ranks."""
    return [
        {
            "first": a["slug"],
            "second": b["slug"],
            **comparison(values[a["slug"]][:, 1] - values[b["slug"]][:, 1]),
        }
        for i, a in enumerate(scored)
        for b in scored[i + 1 :]
    ]


def build(folder, root):
    packet, starter, _, manifest, target = transfer.verify(root)
    board = read(root / "results.json")
    files = manifest["files"]
    rows = board["rows"]
    if (
        board["packet_id"] != packet["packet_id"]
        or len(rows) != len(files)
        or {r["slug"] for r in rows} != files.keys()
    ):
        raise ValueError("Results disagree with the frozen packet or roster")
    forecasts = {
        name: engine.predictions(packet, starter, control=name)
        for name in ("reference", "local", "ridge")
    }
    scored = [r for r in rows if r["score"] is not None]
    for row in scored:
        slug = row["slug"]
        if slug in forecasts or Path(slug).name != slug or not files[slug]:
            raise ValueError("Invalid scored submission")
        answer = read(
            root / "submissions" / f"{slug}.json", files[slug], transfer.LIMIT
        )
        forecasts[slug] = engine.predictions(packet, answer)
        forecasts[slug, "off"] = engine.predictions(packet, answer, isolated=True)

    development, held, clusters = build_transfer.build(Path(folder))
    if development != packet or held != target:
        raise ValueError("Rebuilt sources disagree with the frozen summaries")
    values = series(forecasts, target, clusters)
    for row in scored:
        slug = row["slug"]
        if (
            row["score"] != values[slug][0, 1]
            or row["unlinked"] != values[slug, "off"][0, 1]
        ):
            raise ValueError(f"Archived scores disagree for {slug}")
    return {
        "packet_id": packet["packet_id"],
        "seed": SEED,
        "resamples": RESAMPLES,
        "method": (
            "Entrant minus comparator in points. Resample whole records within each "
            "panel and donors jointly for both assays. Recompute persistence in each "
            "draw. Linear 2.5th and 97.5th percentiles condition on fixed scaling, "
            "fits and cohort selection. They exclude model selection, refitting "
            "and new sites. The exploratory check requires positive "
            "unmasked longitudinal gains and lower limits against both the same "
            "entry without links (off) and local ridge. Joint ridge (ridge) is "
            "reported separately. Supplementary pairwise Overall gaps are first "
            "minus second, with no multiple-comparison adjustment. "
            "These comparisons do not affect ranks or "
            "establish causality."
        ),
        "pairwise": pairwise(scored, values),
        "rows": [summarize(r["slug"], values) for r in scored],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    raw = serialized(build(args.folder, ROOT))
    path = ROOT / "paired.json"
    if path.is_symlink():
        raise ValueError("Unexpected link at paired.json")
    if args.check:
        if not path.is_file() or path.read_bytes() != raw:
            raise SystemExit("Paired summary mismatch")
        print("Paired summary matches")
    else:
        path.write_bytes(raw)


if __name__ == "__main__":
    main()
