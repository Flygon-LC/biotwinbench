"""Retrospective whole-blood telomere transfer check. Only aggregates leave run()."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

PLAN_SHA256 = "45cdd98bd37572d10fec20a5b5d74dd50c30ed0f0d04e4cab23b7167ca7f9b3f"
FILES = {
    "mmc2.xlsx": "c31ee2b2a9ba40b2584ceaf90ce44babaed59bd562afca2f4f6b7b97dbf21ae0",
    "mmc3.xlsx": "519ae0113d48f1e72eb083b1e2c126b0e2c27b17ac4ba5ffbdaf1b530aa1e907",
}
ARMS = {"Revaccination": 16, "Single Dose": 13, "High Dose": 13, "Placebo": 5}
METHODS = ("persistence", "mean_change", "level", "additive", "interaction")
GROUPS = ("standard", "high", "placebo")
REPEATS = 2000
SEED = 12341624


def _read(folder, filename):
    data = (folder / filename).read_bytes()
    if sha256(data).hexdigest() != FILES[filename]:
        raise ValueError(f"Source changed: {filename}")
    discovery = filename == "mmc2.xlsx"
    book = load_workbook(BytesIO(data), read_only=True, data_only=True)
    try:
        sheet = book["300BCG Telomere Length" if discovery else "Validation Study TL"]
        rows = sheet.iter_rows(max_col=7, values_only=True)
        fields = ("Age", "Sex", "Status") if discovery else ("Group", "Age", "Sex")
        if next(rows) != ("Subject ID", *fields, "d0", "d90", "d180"):
            raise ValueError("Unexpected column layout")
        codes, people = set(), []
        for code, a, b, c, first, middle, last in rows:
            if code is None and all(v is None for v in (a, b, c, first, middle, last)):
                continue
            if code is None or str(code) in codes:
                raise ValueError("Missing or duplicate participant")
            codes.add(str(code))
            group, age, sex = ("discovery", a, b) if discovery else (a, b, c)
            if sex not in ("Male", "Female"):
                raise ValueError("Unexpected sex code")
            people.append((group, age, int(sex == "Female"), first, middle, last))
    finally:
        book.close()
    expected = {"discovery": 100} if discovery else ARMS
    if Counter(p[0] for p in people) != expected:
        raise ValueError("Unexpected participant counts")
    # Preserve workbook order inside each arm. Discard codes and discovery status.
    groups = {
        g: np.array([p[1:] for p in people if p[0] == g], dtype=float) for g in expected
    }
    return codes, groups


def _pairs(discovery, arms):
    # Numeric arrays contain age, female, first, middle, last in that order.
    train = discovery[:, [2, 0, 1, 4]]
    early, late = [2, 0, 1, 3], [3, 0, 1, 4]
    single = arms["Single Dose"]
    tests = {
        "standard": np.vstack((arms["Revaccination"][:, early], single[:, late])),
        "high": arms["High Dose"][:, late],
        "placebo": np.vstack((arms["Placebo"][:, early], single[:, early])),
    }
    for x in (train, *tests.values()):
        if not np.isfinite(x).all() or (x[:, [0, 1, 3]] <= 0).any():
            raise ValueError("Invalid measurement in selected visits")
    return train, tests


def _forecast(train, inputs):
    """Fit once in discovery. Test columns contain no later measurement."""
    x, y = train[:, :3], train[:, 3]
    center = x.mean(axis=0)

    def design(data):
        z = data - center
        return np.column_stack((z, z[:, 0:1] * z[:, 1:]))

    raw = design(x)
    avg, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale == 0] = 1
    z = (raw - avg) / scale
    v = (design(inputs) - avg) / scale
    pred = [inputs[:, 0], inputs[:, 0] + (y - x[:, 0]).mean()]
    for width in (1, 3, 5):
        a = z[:, :width]
        w = np.linalg.solve(a.T @ a + 5 * np.eye(width), a.T @ (y - y.mean()))
        pred.append(y.mean() + v[:, :width] @ w)
    return np.column_stack(pred)


def _metrics(train, tests):
    output = {}
    forecasts = _forecast(train, np.vstack([data[:, :3] for data in tests.values()]))
    offset = 0
    for group, data in tests.items():
        error = forecasts[offset : offset + len(data)] - data[:, 3:4]
        offset += len(data)
        mse = np.mean(error**2, axis=0)
        variance = error.var(axis=0)
        if (mse[:-1] <= 0).any() or (variance[:-1] <= 0).any():
            raise ValueError("Undefined relative gain")
        # One entry per model, with the final model compared against each control.
        output[group] = {
            "bias_kb": error.mean(axis=0),
            "rmse_kb": np.sqrt(mse),
            "centered_rmse_kb": np.sqrt(variance),
            "mse_gain_pct": 100 * (1 - mse[-1] / mse[:-1]),
            "centered_gain_pct": 100 * (1 - variance[-1] / variance[:-1]),
        }
    output["specificity"] = {
        k: output["standard"][k][-1] - output["placebo"][k][-1]
        for k in ("mse_gain_pct", "centered_gain_pct")
    }
    return output


def _draw(rng, discovery, arms):
    def sample(group):
        return group[rng.integers(0, len(group), size=len(group))]

    # Sample Single Dose only once. Its two pairs must survive or drop together.
    return _pairs(sample(discovery), {key: sample(arms[key]) for key in ARMS})


def _summarize(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [round(float(x), 6) for x in (point, lo, hi)]


def run(folder: Path) -> dict:
    """Return summary triples [estimate, lower 95%, upper 95%] and design counts."""
    ids, source = _read(folder, "mmc2.xlsx")
    other_ids, arms = _read(folder, "mmc3.xlsx")
    if ids.intersection(other_ids):
        raise ValueError("Overlapping workbook codes")
    discovery = source["discovery"]
    train, tests = _pairs(discovery, arms)
    point = _metrics(train, tests)
    rng = np.random.default_rng(SEED)
    draws = [_metrics(*_draw(rng, discovery, arms)) for _ in range(REPEATS)]
    out = {
        "plan_sha256": PLAN_SHA256,
        "discovery_n": len(train),
        "validation_n": len(other_ids),
        "standard_placebo_overlap_n": len(arms["Single Dose"]),
        "bootstrap": REPEATS,
        "seed": SEED,
    }
    lower = []
    for group in GROUPS:
        out[group] = {"n": len(tests[group])}
        for key, values in point[group].items():
            samples = np.array([d[group][key] for d in draws])
            out[group][key] = {
                METHODS[i]: _summarize(value, samples[:, i])
                for i, value in enumerate(values)
            }
            if group == "standard" and key.endswith("_gain_pct"):
                lower.extend(np.percentile(samples, 2.5, axis=0))
    specificity = {}
    for key, value in point["specificity"].items():
        samples = [d["specificity"][key] for d in draws]
        specificity[key.replace("_pct", "_pp")] = _summarize(value, samples)
        lower.append(np.percentile(samples, 2.5))
    out["standard_minus_placebo_vs_additive"] = specificity
    out["passes_transfer_and_specificity"] = bool(min(lower) > 0)
    # Post-scoring audit of the reported summary only. No effect on decisions.
    start, end = tests["standard"][:, 0], tests["standard"][:, 3]
    out["posthoc_source_check"] = {
        "mean_of_individual_declines_pct": round(
            float(100 * np.mean((start - end) / start)), 6
        ),
        "decline_of_means_pct": round(float(100 * (1 - end.mean() / start.mean())), 6),
    }
    return out
