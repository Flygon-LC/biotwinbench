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
    return f"{v:.1f}%".replace("-", "−")


def plot(a, key):
    def loc(v):
        return 92 + 2.95 * v

    svg = '<svg role="img" aria-label="Error reduction compared with amount alone" viewBox="0 0 354 207"><path stroke="#99b2b8" d="M92 26V175 M18 175H337" stroke-dasharray="3 4"/>'
    for x in [-20, 0, 20, 40, 60, 80]:
        svg += f'<text x="{loc(x)}" y="197" text-anchor="middle">{x}%</text>'
    for i, k in enumerate(["PanNET", "melanoma"]):
        y = 52 + i * 80
        lo, hi = a[k]["bounds"][key]
        val = a[k]["values"][key]
        if not -25 < lo < val < hi < 80:
            raise ValueError("Check plot range")
        color = "#85e4cc" if lo > 0 else "#ffd18b"
        svg += f'<text x="10" y="{y - 25}">{k.capitalize() if i else k}</text><text x="340" y="{y - 25}" fill="{color}" text-anchor="end">{pct(val)} less error</text>'
        svg += f'<path stroke="{color}" stroke-width="4" d="M{loc(lo)} {y} H{loc(hi)}"/><circle cx="{loc(val)}" cy="{y}" r="7" fill="#fff" stroke="#182639" stroke-width="2"/>'
        for v in (lo, hi):
            svg += f'<path stroke="{color}" stroke-width="2" d="M{loc(v)} {y - 6} v12"/><text x="{loc(v)}" y="{y + 22}" text-anchor="middle">{pct(v)}</text>'
    return svg + "</svg>"


def render():
    d = json.loads((HERE / "results.json").read_text())["frozen"]
    a = json.loads((HERE / "calibration.json").read_text())
    summary = '<div class="pair"><small>Test group</small><small>Predicted</small><small>Observed</small></div>'
    for k in ["PanNET", "melanoma"]:
        s = d[k]
        summary += f'<div class="pair"><b>{k.capitalize() if k == "melanoma" else k}<span>{s["positive"]} of {s["n"]}</span></b><strong>{pct(100 * s["scores"]["amount"]["mean"])}</strong><strong>{pct(100 * s["positive"] / s["n"])}</strong></div>'
    ii, ll, css = tabs(
        "chapter",
        {
            "raw": "No adjustment",
            "scaled": "Adjust odds",
            "refit": "Match rates",
            "cap": "Equal mix",
        },
        ".pages",
    )
    pages = ""
    for tag, m, title, note in [
        (
            "raw",
            "raw",
            "Use the original fit",
            "The model sees only the training group’s results. Both error reductions stay positive across the 95% ranges.",
        ),
        (
            "scaled",
            "odds",
            "Assume a shift in frequency",
            "Correct each model’s odds using the true positive rates in both groups. This assumes the measurements within each class behave the same way across cancers.",
        ),
        (
            "refit",
            "match",
            "Give away the answer on average",
            "Shift each model’s predictions until its average matches the test group’s true rate. Both ranges now cross zero. This check uses the test labels.",
        ),
        (
            "cap",
            "balanced",
            "Weight both classes equally",
            "Use only the training frequency to adjust predictions to a 50% prior. Give positives and negatives equal total weight when scoring.",
        ),
    ]:
        pages += f'<div class="view {tag}"><div><small>Predicting each group</small><h2 style="margin:14px 0">{escape(title)}</h2><p>{escape(note)}</p></div><div class="plot">{plot(a, m + " vs amount")}</div></div>'
    ia, la, ca = tabs(
        "contrast", {"repeat": "No adjustment", "regression": "Match rates"}, ".bars"
    )
    bars = ""
    for tag, m in [("repeat", "raw"), ("regression", "match")]:
        bars += f'<div class="barpage {tag}"><div class="pair"><small>Test group</small><small>One repeat</small><small>All 19</small></div>'
        for i, k in enumerate(["PanNET", "melanoma"]):
            lo, hi = a[k]["bounds"][m + " vs single"]
            v = a[k]["values"]
            bars += f'<div class="pair"><b>{k.capitalize() if i else k}</b><strong>{v[m + " error single"]:.3f}</strong><strong>{v[m + " error profile"]:.3f}</strong></div><p>Error reduction {pct(v[m + " vs single"])} (95% range {pct(lo)} to {pct(hi)}).</p>'
        bars += "</div>"
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
        "summary": summary,
    }.items():
        layout = layout.replace("%%" + k + "%%", v)
    if "%%" in layout:
        raise ValueError("Unfilled demo")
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
