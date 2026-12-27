"""Offline exploration of two separate donor strata."""

import argparse
import json
from math import expm1
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def plot(data, metric, other):
    labels = {"fixed": "Forecast", "reversed": "Rates swapped"}
    bound = 10 if metric == "Hemoglobin" else 4
    out = f'<svg viewBox="0 0 370 230" role="img" aria-label="Mean relative {metric} changes each week after donation"><text x="52" y="16">{metric} change</text>'
    for i in range(5):
        y = 40 + i * 36
        out += f'<path d="M52 {y}h297" stroke="#517178"/><text x="45" text-anchor="end" y="{y + 5}">{-bound * i / 4:g}%</text>'
    for j in range(8):
        out += f'<text x="{57 + j * 41}" y="205" text-anchor="middle">{j + 1}</text>'
    out += '<text x="201" y="228" text-anchor="middle">Weeks after donation</text>'
    for key, color in [(other, "#94e5c7"), ("observed", "#ffd28d")]:
        pts = []
        for j, v in enumerate(data[key]):
            value = 100 * expm1(v)
            if not -bound <= value <= 0:
                raise ValueError("Graphic out of range")
            pts.append((57 + j * 41, 40 - 144 * value / bound))
        seq = " ".join(f"{x},{y:.2f}" for x, y in pts)
        style = 'stroke-dasharray="4 5"' if key == "observed" else ""
        out += f'<polyline points="{seq}" stroke="{color}" stroke-width="2.5" fill="none" {style}/>'
        if key == "observed":
            out += "".join(
                f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>' for x, y in pts
            )
    return (
        out
        + f'</svg><div class="legend"><b>━ {labels[other]}</b><span>● Observed</span></div>'
    )


def render():
    d = json.loads((HERE / "perturb.json").read_text())["donation"]["groups"]
    h = json.loads((HERE / "history.json").read_text())["groups"]
    ii, ll, css = tabs(
        "population",
        {
            "raw": "No diabetes",
            "scaled": "Type 2 diabetes",
            "refit": "Swap the rates",
            "cap": "Hemoglobin",
        },
        ".pages",
    )
    ia, la, ca = tabs(
        "history",
        {"repeat": "Week 1 known", "regression": "Weeks 1 + 2 known"},
        ".bars",
    )
    pages = ""
    for key, group, note in [
        (
            "raw",
            "Without",
            "The model catches the dip. It predicts a smaller fall than we see late in the study.",
        ),
        (
            "scaled",
            "With",
            "The forecast drops too far. The interval includes both lower and higher error.",
        ),
        (
            "refit",
            "Without",
            "Swapping who recovers faster barely moves the group average. It makes individual forecasts much worse.",
        ),
        (
            "cap",
            "Without",
            "The model predicts too steep a fall. We compare circulating mass to a concentration, which can also vary with fluid volume.",
        ),
    ]:
        hb = key == "cap"
        sample = d[group]
        target = sample["hemoglobin" if hb else "composite"]
        swap = key == "refit"
        r = target["raw"]["fixed"]["reversed" if swap else "retain"]
        comparison = "swapped rates" if swap else "no change"
        title = "with type 2 diabetes" if group == "With" else "without diabetes"
        graphic = plot(
            target["curves"],
            "Hemoglobin" if hb else "HbA1c",
            "reversed" if swap else "fixed",
        )
        a, b = r["range"]
        pages += f"""<article class="view {key}"><aside><small>{sample["n"]} donors {title}</small><div class="number">{signed(r["gain"])}%</div>
        <b>Error reduction vs {comparison}</b><p class="ci">95% range &nbsp; {signed(a)} to {signed(b)}%</p><p>{note}</p></aside><div>{graphic}</div></article>"""
    bars = ""
    for key, lag, note in [
        (
            "repeat",
            "1",
            "Ferritin helped both fits in the 23 donors without diabetes. Neither gain was clear in the 21 donors with type 2 diabetes.",
        ),
        (
            "regression",
            "2",
            "With two weeks available, the answer depends on which inputs we include. One donor with diabetes lacked a second reading, leaving 20.",
        ),
    ]:
        cells = ""
        for base, name in [("own", "HbA1c"), ("blood", "HbA1c + hemoglobin")]:
            cells += f'<div class="pair"><b>{name}</b>'
            for group in ("Without", "With"):
                v = h[group][lag][base + "_flag"][base]["raw"]
                a, b = v["range"]
                cells += f"<div><strong>{signed(v['gain'])}%</strong><span>{signed(a)} to {signed(b)}</span></div>"
            cells += "</div>"
        bars += f'<article class="barpage {key}"><div class="pair"><small>Inputs</small><b>No diabetes</b><b>Type 2 diabetes</b></div>{cells}<p>{note}</p></article>'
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
