"""Check the linked scores on local observations and bootstrap fixed paired forecasts."""

import argparse
from pathlib import Path

from biotwinbench.challenge import linked_engine as engine
from biotwinbench.challenge.twin_v2 import draw_seed, read, serialized
from scripts import build_linked_panel as builder

SEED = 20261223
RESAMPLES = 2000


def losses(rows, name, panel, seed, policies):
    """Held-out squared errors indexed by person, policy, input set and outcome."""
    import numpy as np

    n = len(rows)
    if n != panel["count"] or len({r[0] for r in rows}) != n:
        raise ValueError("Unexpected participant count or duplicate")
    p = len(panel["clinical"]) + len(panel["extra"])
    outcomes = len(panel["targets"])
    result = np.full((n, len(policies), 2, outcomes), np.nan)
    for train, held in builder.split(rows, name, seed):
        columns, _, scale = builder.columns(rows, panel["binary"], train)
        # Recreate the registered estimator's rounded training inputs. Held-out
        # data enter the calculation directly, never through a test moment.
        fold = {"train": builder.matrix(columns, train), "n": len(train)}
        observed = np.asarray(columns).T[held]
        design = np.column_stack((np.ones(len(held)), observed[:, :p]))
        for i, rules in enumerate(policies):
            for j, include in enumerate((True, False)):
                weights = [
                    engine.weights(panel, fold, k, rules[name], include)
                    for k in range(outcomes)
                ]
                residual = design @ np.asarray(weights).T - observed[:, p:]
                result[held, i, j, :] = (residual * scale) ** 2
    if not np.isfinite(result).all():
        raise ValueError("Incomplete or nonfinite held-out errors")
    return result


def points(mse):
    """Apply equal outcome weights after pooling errors within one panel."""
    import numpy as np

    # Policy zero is the starter, input set one is clinical only. Its error
    # must also be recomputed on every participant resample.
    baseline = mse[..., :1, 1:2, :]
    denominator = baseline + mse
    if (denominator <= 0).any():
        raise ValueError("Undefined score for two zero errors")
    return np.mean(100 * baseline / denominator, axis=-1)


def resample(errors, rng, count):
    """Draw whole participants together across every outcome and input set."""
    import numpy as np

    n = len(errors)
    samples = np.empty((count, *errors.shape[1:3]))
    # Batch the index arrays to bound peak memory on larger panels.
    for start in range(0, count, 64):
        stop = min(start + 64, count)
        indices = rng.integers(n, size=(stop - start, n))
        samples[start:stop] = points(errors[indices].mean(axis=1))
    return samples


def _entries(root, packet, files, results):
    """Put ridge first so the common reference is present in each resample."""
    controls = {row["slug"]: row for row in results["controls"]}
    ridge, clinical = controls["ridge"], controls["clinical"]
    reference = {
        "slug": "ridge",
        "followup": ridge["followup"],
        "clinical": clinical["followup"],
        "parts": ridge["parts"],
        "without": clinical["parts"],
    }
    starter = read(root / "starter.json")
    if any(rule != engine.DEFAULT for rule in starter["rules"].values()):
        raise ValueError("Unexpected starter parameters")
    yield reference, engine.compile_policy(packet, starter)

    seen = {"ridge"}
    for row in results["rows"]:
        slug = row["slug"]
        if row.get("followup") is None:
            continue
        if slug in seen or not files.get(slug) or Path(slug).name != slug:
            raise ValueError("Invalid scored submission")
        seen.add(slug)
        answer = read(root / "submissions" / f"{slug}.json", files[slug], 8192)
        yield row, engine.compile_policy(packet, answer)


def _verify(actual, expected):
    import numpy as np

    # Official test moments and scales have 12 decimals. Published point
    # scores have six. Allow a single unit of the last published place.
    if not np.allclose(actual, expected, rtol=0, atol=1.01e-6):
        raise ValueError("Raw paired forecasts disagree with results.json")


def build(folder, root):
    """Produce only aggregate point estimates and paired percentile intervals."""
    import numpy as np

    packet = read(root / "packet.json")
    files = read(root / "manifest.json")["files"]
    seed = draw_seed(files)
    entries = list(_entries(root, packet, files, read(root / "results.json")))
    policies = [rules for _, rules in entries]
    data = builder.sources.load(folder) | builder.walk.load(folder)
    rng = np.random.default_rng(SEED)
    panel_points = []
    sampled = np.zeros((RESAMPLES, len(entries), 2))
    for name, panel in sorted(packet["panels"].items()):
        errors = losses(data[name], name, panel, seed, policies)
        scores = points(errors.mean(axis=0))
        _verify(scores, [[r["parts"][name], r["without"][name]] for r, _ in entries])
        panel_points.append(scores.round(6))
        sampled += resample(errors, rng, RESAMPLES).round(6)

    pooled = np.mean(panel_points, axis=0)
    _verify(pooled, [[r["followup"], r["clinical"]] for r, _ in entries])
    # Apply the same six-place study and overall rounding as for point estimates.
    sampled = (sampled / len(panel_points)).round(6)
    gains = sampled[:, :, 0] - sampled[:, :, 1]
    low, high = np.percentile(gains, [2.5, 97.5], axis=0)
    rows = [
        {
            "slug": row["slug"],
            "followup": row["followup"],
            "clinical": row["clinical"],
            "delta": round(row["followup"] - row["clinical"], 6),
            "lower": round(float(low[i]), 6),
            "upper": round(float(high[i]), 6),
        }
        for i, (row, _) in enumerate(entries)
    ]
    return {
        "seed": SEED,
        "resamples": RESAMPLES,
        "method": (
            "Follow-up minus clinical points. Resample participants with replacement "
            "within each panel, keeping all outcomes and models together. Report the "
            "2.5th and 97.5th percentiles with fixed held-out predictions. "
            "Intervals omit uncertainty from refitting, fold assignment and model selection."
        ),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("evals/linked_v21"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = serialized(build(args.folder, args.archive))
    destination = args.archive / "paired.json"
    if args.check:
        if raw != destination.read_bytes():
            raise SystemExit("Paired summary mismatch")
        print("Paired summary matches")
    else:
        destination.write_bytes(raw)
