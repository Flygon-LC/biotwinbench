"""A local comparison of aggregate association estimates."""

import argparse
import json
from math import exp, log
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def plot(profile, key):
    constant = key == "refit"
    mean = sum(row[1] for row in profile.values()) / len(profile)
    korea = "Best constant" if constant else "Korean prediction"
    out = f'<div><div class="legend"><b>■ {korea}</b><span>● Japan</span></div><svg viewBox="0 0 362 332" role="img" aria-label="Comparison by cancer type. Squares represent {korea} and circles represent estimates from Japan.">'

    def pos(z):
        x = 186 + 97 * z
        if not 85 < x < 360:
            raise ValueError("Outside plot")
        return x

    for val in [0.5, 1, 2, 4]:
        x = pos(log(val))
        color = "#bed4cc" if val == 1 else "#49676a"
        out += f'<path stroke="{color}" d="M{x:.2f} 16V305"/><text text-anchor="middle" x="{x:.2f}" y="325">{val}</text>'
    for i, (label, (u, v, se)) in enumerate(
        sorted(profile.items(), key=lambda p: -p[1][0])
    ):
        y = 30 + 26 * i
        omitted = key == "scaled" and label in ("Thyroid", "Lung")
        out += f'<text x="1" y="{y + 5}" fill="{"#9cacae" if omitted else "#fcfaf1"}">{label}</text>'
        if omitted:
            out += f'<text x="199" y="{y + 5}">omitted</text>'
            continue
        x, z = pos(mean if constant else u), pos(v)
        lo, hi = pos(v - 1.96 * se), pos(v + 1.96 * se)
        if key == "cap":
            out += f'<path stroke="#ffd28d" stroke-width="1.6" d="M{lo:.2f} {y + 4} H{hi:.2f}"/>'
        out += f'<path stroke="#98a9ac" d="M{x:.2f} {y - 4}L{z:.2f} {y + 4}"/><rect x="{x - 4:.2f}" y="{y - 8}" width="8" height="8" fill="#94e5c7"/><circle cx="{z:.2f}" cy="{y + 4}" r="4.3" fill="#ffd28d"><title>{label}, odds ratio {exp(v):.2f}</title></circle>'
    return out + "</svg></div>"


def render():
    data = json.loads((HERE / "stress.json").read_text())
    runs = json.loads((HERE / "results.json").read_text())["comparisons"]
    ii, ll, css = tabs(
        "test",
        {
            "raw": "All 11 types",
            "scaled": "Drop thyroid + lung",
            "refit": "One value for all",
            "cap": "Show uncertainty",
        },
        ".pages",
    )
    ia, la, ca = tabs(
        "origin", {"repeat": "British source", "regression": "Korean sources"}, ".bars"
    )
    pages = ""
    for key, title, note in [
        (
            "raw",
            "Korea to Japan",
            "We used no Japanese estimates to make the predictions. Even the biggest miss, larynx, went in the right direction.",
        ),
        (
            "scaled",
            "Nine remaining types",
            "Remove the two highest Japanese estimates and recompute the best constant. A smaller advantage remains.",
        ),
        (
            "refit",
            "Best constant",
            "This benchmark gets to see every Japanese estimate. It uses their mean on the log scale as the same prediction for all cancers.",
        ),
        (
            "cap",
            "Japanese intervals",
            "Gold bars approximate 95% intervals. With noise added to all three studies, the middle 95% of error reductions spans −37% to +85%.",
        ),
    ]:
        comp = (
            data["omissions"]["Lung+Thyroid"]
            if key == "scaled"
            else data["methods"]["IVW to IVW"]
        )
        gain = comp["site"]["oracle"] if key != "refit" else 0
        pages += f'<article class="view {key}"><aside><small>{title}</small><div class="number">{gain:.1f}%</div><b>Lower error vs best constant</b><p>{note}</p></aside>{plot(data["profile"], key)}</article>'
    bars = ""
    for key, tests, note in [
        (
            "repeat",
            ["UK to KCPS", "UK to KoGES", "UK to Japan"],
            "Both primary tests fell short. The British estimates use a different genetic score and different cancer definitions.",
        ),
        (
            "regression",
            ["KCPS to KoGES", "KCPS to Japan", "Korea to Japan"],
            "The strongest agreement is within the same publication. The last row combines both Korean estimates before comparison with Japan.",
        ),
    ]:
        rows = ""
        for name in tests:
            r = runs[name]
            lo, _, hi = r["uncertainty"][0]
            title = name.replace("Korea to", "Pooled to").replace("KCPS", "KCPS-II")
            bounds = f"{lo:.2f} to {hi:.2f}".replace("-", "−")
            rows += f'<div class="pair"><b>{title}</b><div>{len(r["sites"])}</div><div><strong>{r["rho"]:.2f}</strong><span>{bounds}</span></div></div>'
        bars += f'<article class="barpage {key}"><div class="pair"><small>Comparison</small><b>Types</b><b>Rank correlation</b></div>{rows}<p>{note}</p></article>'
    t = (HERE / "layout.html").read_text()
    for k, v in {
        "inputs": ii,
        "labels": ll,
        "css": css + ca,
        "views": pages,
        "other": ia,
        "radio": la,
        "bars": bars,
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
