"""Build a self-contained study explorer from the replay outputs."""

import argparse
import json
from html import escape
from math import exp
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / f"{name}.json").read_text())


def label(n):
    return f"{n:.1f}".replace("-", "−")


def bounds(run):
    lo, hi = run["refit_interval"]
    return f"{label(lo)} to {label(hi)}%"


def plot(values):
    short = {
        "Neurological/psychiatric": "Neuro / psychiatric",
        "injuries & poisonings": "Injuries / poisons",
        "pregnancy complications": "Pregnancy",
        "congenital anomalies": "Congenital",
        "circulatory system": "Circulatory",
        "endocrine/metabolic": "Endocrine / metabolic",
    }
    gap = 22 if len(values) > 10 else 34
    height = gap * len(values) + 12
    scale = 1.0 if len(values) < 10 else 2.1
    zero = 239 if len(values) < 10 else 187
    out = f'<div class="plot"><div class="legend"><span>← Higher error</span><b>Lower error →</b></div><svg viewBox="0 0 382 {height}" role="img" aria-label="Error reduction by disease category"><path stroke="#bdd0c9" d="M{zero} 0V{height}"/>'
    for i, (k, val) in enumerate(sorted(values.items(), key=lambda r: -r[1])):
        y = gap * (i + 0.5) + 6
        x = zero + scale * val
        if not 143 < x < 338:
            raise ValueError(k)
        color = "#94e5c7" if val >= 0 else "#ffd28d"
        out += f'<text x="0" y="{y + 5}" font-size="13">{escape(short.get(k, k[:1].upper() + k[1:]))}</text><rect fill="{color}" rx="2" x="{min(x, zero):.2f}" y="{y - 5}" height="10" width="{abs(x - zero):.2f}"/><text x="381" y="{y + 5}" text-anchor="end" fill="{color}">{label(val)}%</text>'
    return out + "</svg></div>"


def sites():
    r = read("extension")["main"]["US to UK"]
    out = f'<div class="view" style="opacity:1;visibility:visible"><aside><small>Held out together</small><div class="number">{label(r["gain"]["main"]["adjusted"])}%</div><b>Lower squared error</b><p>The rank test failed even though the average error fell.</p></aside><div class="plot"><div class="legend"><b>■ Predicted</b><span>● UK estimate</span></div><svg viewBox="0 0 362 236" role="img" aria-label="Seven UK cancer hazard ratios compared with predictions">'

    def pos(t):
        return 170 + 375 * (t - 1)

    for v in (0.9, 1, 1.2, 1.4):
        out += f'<path stroke="{"#bed4cc" if v == 1 else "#49676a"}" d="M{pos(v):.1f} 8V210"/><text x="{pos(v):.1f}" y="229" text-anchor="middle">{v}</text>'
    for i, (k, z) in enumerate(
        sorted(r["heldout"].items(), key=lambda item: -item[1]["observed"])
    ):
        y = 22 + i * 29
        a, b = pos(exp(z["both"])), pos(exp(z["observed"]))
        out += f'<g><title>{k} · {exp(z["both"]):.3f} predicted · {exp(z["observed"]):.3f} observed</title><text x="0" y="{y + 5}">{k}</text><path stroke="#dce9e0" d="M{a:.2f} {y}H{b:.2f}"/><rect x="{a - 5:.2f}" y="{y - 5}" width="10" height="10" fill="#94e5c7"/><circle cx="{b:.2f}" cy="{y}" r="5" fill="#ffd28d" stroke="#12333b"/></g>'
    return out + "</svg></div></div>"


def render():
    uk = read("organs")["main"]
    us = read("hospitals")
    stress = read("stress")
    ii, ll, css = tabs(
        "test",
        {
            "raw": "UK Biobank",
            "scaled": "Vanderbilt",
            "refit": "Marshfield",
            "cap": "Stress test",
        },
        ".pages",
    )
    ia, la, ca = tabs(
        "control",
        {"repeat": "Original baseline", "regression": "Add genetic score"},
        ".bars",
    )
    pages = ""
    for key, dest, title, note in [
        (
            "raw",
            "UK",
            "62 conditions · UK",
            "The US estimates helped in six of nine categories. The baseline knew case counts and which diseases affect one sex. UK records came after the blood test.",
        ),
        (
            "scaled",
            "Vanderbilt",
            "1,006 codes · Tennessee",
            "The baseline already knew the Marshfield findings, case counts, uncertainty and which conditions involve cell growth. Adding All of Us helped in {wins} of 17 categories.",
        ),
        (
            "refit",
            "Marshfield",
            "1,006 codes · Wisconsin",
            "We reversed the hospitals. When we kept one code per diagnosis family, the gain fell to 1.8%. Both US hospitals measured existing diagnoses.",
        ),
        (
            "cap",
            "UK with genetics",
            "62 conditions · UK",
            "We added a genetic score to the comparison. This helped explain some of the pattern. With just nine categories the range now includes zero.",
        ),
    ]:
        if key in ("raw", "cap"):
            values = {
                k: v["extra" if key == "cap" else "adjusted"]
                for k, v in uk["by_group"].items()
            }
        else:
            values = {k: v["gain"] for k, v in us[dest]["categories"].items()}
        r = stress[dest]
        note = note.format(wins=sum(v > 0 for v in values.values()))
        pages += f'<article class="view {key}"><aside><small>{title}</small><div class="number">{label(r["main"])}%</div><b>Lower squared error</b><p class="ci">95% range &nbsp; {bounds(r)}</p><p>{note}</p></aside>{plot(values)}</article>'
    bars = ""
    for key, note in [
        (
            "repeat",
            "Both hospitals improved when All of Us joined the other hospital’s results. The gain was smaller at Marshfield.",
        ),
        (
            "regression",
            "Only Vanderbilt’s range stays above zero in this comparison. Each hospital also served as a predictor for the other, so the two checks share data.",
        ),
    ]:
        rows = ""
        for k in ("UK", "Vanderbilt", "Marshfield"):
            r = stress[
                k
                if key == "repeat"
                else k + (" with genetics" if k == "UK" else " with score")
            ]
            rows += f'<div class="pair"><b>{k}</b><div><strong>{label(r["main"])}%</strong><span>{bounds(r)}</span></div><div>{label(r["nested"])}%</div></div>'
        bars += f'<article class="barpage {key}"><div class="pair"><small>Study</small><b>Error cut</b><b>Retuned</b></div>{rows}<p>{note}</p><p class="caption">Retuned lets each model choose its own penalty using only the training categories.</p></article>'
    t = (HERE / "layout.html").read_text()
    for k, v in {
        "inputs": ii,
        "labels": ll,
        "css": css + ca,
        "views": pages,
        "other": ia,
        "radio": la,
        "bars": bars,
        "cancer": sites(),
    }.items():
        t = t.replace("%%" + k + "%%", v)
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if p.parse_args().check:
        if render() != path.read_text():
            raise SystemExit("Demo changed")
        print("Demo matches saved results.")
    else:
        path.write_text(render())
