"""Rebuild the public inputs or the held-out measurements from the two source files."""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biotwinbench.challenge.passage_program import FEATURES, LINES, WINDOWS

CSV_SHA = "d17808caa67130a4758dd681ad033f4ffbcdb8b73b384aaa5c3f0b5451883949"
GROUP = dict(zip(("hFB6", "hFB7", "hFB8", "hFB12", "hFB13", "hFB14"), LINES))
FIELDS = dict(zip(FEATURES[3:], ("Doubling_Rate_DI", "Cell_Size", "Telomere_Length")))
RULES = [
    "Build ONE executable mathematical model of replicative aging for all six human fibroblast lines. A-C have a mitochondrial disease background (group=1), D-F are reference lines (group=0). All series are controls. Passage number indexes observations, not days or population doublings. Missing values are omitted.",
    "early contains P14-22. Forecast P23-32 recursively. Only the initial early summary and state are available. No line IDs as inputs, per-line parameters, lookup tables or encoded answers. Fit on early data and use scientific priors as desired. No external data. Disclose remembered source values.",
    "Each 10x brightfield field is divided into 24 central tiles. Image measurements average 12 randomly selected tiles. contrast = grayscale population SD / mean. scale = mean absolute pixel difference at distance 16 divided by that at 2 (horizontal and vertical). alignment = mean local gradient tensor coherence over 32x32 patches. Higher values indicate more directional structure. Density, optics and focus can affect all three.",
    "growth = population doublings per day, diameter = cell diameter in micrometers, telomere = relative telomere length (T/S). These three published assays are withheld after P22. Later image tiles will be drawn after entries freeze. These observables cannot uniquely identify molecular rates or senescent cell fractions.",
    "Write answer.json with exactly packet_id (copy), hypothesis (1-1200 chars), initial, rates, readout, radius. Each of the last four is an object whose exact keys are listed in blocks. Each value is a number or a formula string. No other keys. Run python3 passage_program.py to check all constraints.",
    "Base inputs for each feature k are k = mean of last THREE available early values, avg_k = mean of all available early values, slope_k = ordinary least squares slope per passage with intercept over all available early values. E.g. growth, avg_growth, slope_growth. Also group. No other inputs to initial.",
    "initial gives state at P22. stress and arrest are fractions. cycling = 1-stress-arrest must start at least 0.1. tel is positive telomere reserve, burden is nonnegative accumulated damage, x a free latent state. rates, readout and radius can use all base inputs and the six state names cycling, stress, arrest, tel, burden, x. No sibling outputs. No passage number.",
    "At each passage compute rates simultaneously from old state. tel += extension-loss. burden += errors*(1-proof)*(1-repair) for copying errors escaping proofreading and repair. damage moves cycling to stress, recover stress to cycling, lock stress to arrest, renew arrest to cycling via turnover. These are absolute transfers each step. Cannot overspend. All rates except next_x nonnegative, proof and repair in [0,1]. x becomes next_x. Check driver for bounds.",
    "readout predicts each feature AFTER each step. radius gives half widths for central 80% intervals, in the same units. Centers and radii must be nonnegative. For each line and feature we average centers, radii and observations separately within P23-25,26-28,29-32 over passages with measurements. Score each observed window using absolute error e and mean radius r as (0.5*e + 0.1*(2*r + 10*max(0,e-r)))/(1.5*scales[k]). Lower is better. scales are pooled early population SDs. Equal weights for features then lines then nonempty windows. Repeated spatial sampling and frozen pools are diagnostics.",
    "Sensitivity gates use mean absolute differences across all 60 predictions. Halving initial tel and separately adding 1 to initial burden must each shift arrest by >=0.001 on average. Moving 0.1 initially from cycling to arrest must shift growth by >=0.05 early SDs and image outputs by >=0.05 SDs on average across all three. All runs including freezing the three pools at P22 must be valid.",
    "Formulas use ASCII + - * / ** (literal integer exponents -4..4), min/max (2..6 args), abs, sqrt, exp, log. Up to 400 characters and 128 AST nodes including contexts, operators and wrapper. See aging_math.py. Do not submit Python.",
]


def assays(source, early):
    if hashlib.sha256(source.read_bytes()).hexdigest() != CSV_SHA:
        raise ValueError("Unexpected Cellular Lifespan Study table")
    data = {line: {} for line in LINES}
    with source.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            line = GROUP.get(r["Cell_Line"])
            if not line or (r["Study_Part"], r["Treatment"], r["Replicate_Line"]) != (
                "2",
                "Control_21",
                "1",
            ):
                continue
            p = int(r["Passage"])
            if not 14 <= p <= 32 or early != (p <= 22):
                continue
            if str(p) in data[line]:
                raise ValueError("Duplicate assay record")
            data[line][str(p)] = {
                k: float(r[f]) for k, f in FIELDS.items() if r[f] not in ("", "NA")
            }
    return data


def merge(raw, images, half):
    return {
        line: {
            p: images[line].get(p, {}).get(half, {}) | raw[line].get(p, {})
            for p in sorted(set(images[line]) | set(raw[line]), key=int)
        }
        for line in LINES
    }


def packet(series):
    from biotwinbench.challenge.passage_program import BLOCKS

    scales = {
        k: round(
            statistics.pstdev(
                r[k] for d in series.values() for r in d.values() if k in r
            ),
            10,
        )
        for k in FEATURES
    }
    body = {
        "track": "aging-passages-1",
        "rules": RULES,
        "blocks": BLOCKS,
        "windows": WINDOWS,
        "scales": scales,
        "early": series,
    }
    key = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"packet_id": key, **body}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("early", "late"))
    parser.add_argument("table", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    early = args.phase == "early"
    raw = assays(args.table, early)
    images = json.loads(args.images.read_bytes())
    primary = merge(raw, images, "primary")
    result = (
        packet(primary)
        if early
        else {"primary": primary, "repeat": merge(raw, images, "repeat")}
    )
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
