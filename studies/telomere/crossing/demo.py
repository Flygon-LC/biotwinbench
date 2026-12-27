"""Build a script-free explorer using only published aggregate scores."""

import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent


def tabs(group, labels, cls):
    inputs = buttons = css = ""
    for i, (key, label) in enumerate(labels.items()):
        inputs += f'<input type="radio" name="{group}" id="{key}" {"checked" if i == 0 else ""}>'
        buttons += f'<label for="{key}">{label}</label>'
        css += f"""#{key}:checked~.tabs label[for="{key}"]:before{{opacity:1}}
#{key}:focus-visible~.tabs label[for="{key}"]{{outline:3px solid #bb5024}}
#{key}:checked~{cls} .{key}{{opacity:1;visibility:visible;transition-delay:0s}}
"""
    return inputs, buttons, css


def pct(v):
    return f"{v:.2f}%".replace("-", "−")


def plot(estimate, lo, hi):
    if not -8 <= lo < hi <= 8:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 17.5

    svg = '<svg role="img" aria-label="Error reduction with paired resampling interval" viewBox="0 0 348 159">'
    svg += '<text x="8" y="18" fill="#ffd28d">More error</text><text x="340" y="18" text-anchor="end" fill="#a2e5cd">Less error</text>'
    svg += '<path stroke="#9ab7c3" stroke-width="1" d="M20 117 H328 M174 26 V77" stroke-dasharray="3 3"/>'
    for t in [-8, -4, 0, 4, 8]:
        svg += f'<text x="{loc(t)}" y="139" text-anchor="middle">{t}%</text>'
    for a, b, color in [
        (lo, max(lo, min(0, hi)), "#ffd28d"),
        (min(hi, max(0, lo)), hi, "#a2e5cd"),
    ]:
        svg += f'<path stroke="{color}" d="M{loc(a)} 66 H{loc(b)}" stroke-width="5"/>'
    for n in [lo, hi]:
        svg += f'<path stroke="#fffdf6" d="M{loc(n)} 58 v16" stroke-width="2"/>'
    svg += f'<text x="174" y="98" text-anchor="middle">95% interval  {pct(lo)} to {pct(hi)}</text>'
    return (
        svg
        + f'<circle cx="{loc(estimate)}" cy="66" r="4" fill="#fffdf6" stroke="#182e41" stroke-width="3"/><text x="{loc(estimate)}" y="46" fill="#fffdf6" text-anchor="middle">{pct(estimate)}</text></svg>'
    )


def render():
    primary, old, new = [
        json.loads((HERE / (f + ".json")).read_text())
        for f in ("results", "earlier", "later")
    ]
    first = primary["Costa Rica"]
    inputs, labels, css = tabs(
        "contrast",
        {
            "raw": "Telomere length",
            "scaled": "Routine blood",
            "refit": "Best single test",
            "cap": "Flexible refit",
        },
        ".pages",
    )
    views = ""
    for key, result, source, summary, extra in [
        (
            "raw",
            first["comparisons"]["plainT"],
            "US → Costa Rica · 573 people",
            "Add telomere length to the three blood tests and health questions.",
            "The interval crosses zero. The reverse test in the US also showed little gain.",
        ),
        (
            "scaled",
            first["comparisons"]["plainB"],
            "US → Costa Rica · 573 people",
            "Add CRP, creatinine and glucose to the health questions.",
            "The gain held across three model types. Including adults aged 85 and over erased it in this sample.",
        ),
        (
            "refit",
            old["main"]["comparisons"]["plain"],
            "Costa Rica → US · 3,418 people",
            "Add CRP to the stronger single marker, creatinine, in the 1988–94 survey.",
            "The pair won by a small margin. Choose Flexible refit to see whether it survives a stronger comparison.",
        ),
        (
            "cap",
            old["main"]["comparisons"]["rich"],
            "Costa Rica → US · 3,418 people",
            "Let both models use curved responses and account for differences by age.",
            "The advantage reversed and the interval crosses zero. We cannot give the pair credit across model types.",
        ),
    ]:
        value = result["gain"]
        views += f'<article class="view {key}"><div><small>{escape(source)}</small><div class="number">{pct(value)}</div>{escape(summary)}</div><div class="plot">{plot(value, *result["interval"])}</div><div class="extra">{escape(extra)}</div></article>'
    choices, names, css2 = tabs(
        "direction",
        {"repeat": "Test in Costa Rica", "regression": "Test in the US"},
        ".bars",
    )
    bars = ""
    for key, (name, r) in zip(["repeat", "regression"], primary.items(), strict=True):
        rows = '<div class="pair"><span>Inputs</span><span>Mean risk</span><span>Error ↓</span></div>'
        for lab, k in [
            ("Questions", "plainF"),
            ("+ Blood", "plainFB"),
            ("+ Telomere", "plainFBT"),
        ]:
            m = r["metrics"][k]
            rows += f'<div class="pair"><div>{lab}</div><strong>{pct(m["mean"] * 100)}</strong><strong>{m["brier"]:.5f}</strong></div>'
        bars += f'<div class="barpage {key}">{rows}<p>In {escape(name if name != "United States" else "the US")}, {r["events"]:,} of {r["n"]:,} participants died within five years ({pct(r["observed"] * 100)}).</p></div>'
    tiles = "".join(
        f"<div><small>{y}–{(int(y) + 1) % 100:02d}</small><b>{pct(new[y]['comparisons']['plain']['gain'])}</b>{new[y]['n']:,} people</div>"
        for y in ("2003", "2005", "2007", "2009")
    )
    r = new["2009"]
    drift = f"The blood model estimated {pct(100 * r['metrics']['plainCKG']['mean'])} mortality in the 2009–10 group. The observed share was {pct(100 * r['events'] / r['n'])}. Lower error still left a substantial overestimate."
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "inputs": inputs,
        "labels": labels,
        "views": views,
        "css": css + css2,
        "choices": choices,
        "names": names,
        "bars": bars,
        "tiles": tiles,
        "drift": drift,
    }.items():
        layout = layout.replace("%%" + k + "%%", v)
    if "%%" in layout:
        raise ValueError("unfilled page")
    return layout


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
