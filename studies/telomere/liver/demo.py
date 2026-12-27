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


def interval(a):
    return " to ".join(pct(v) for v in a)


def plot(estimate, lo, hi):
    if not -19 <= lo < 0 < hi <= 19:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 7.45

    svg = '<svg role="img" aria-label="Error reduction with participant resampling interval" viewBox="0 0 348 159">'
    svg += '<text x="8" y="18" fill="#ffd28d">More error</text><text x="340" y="18" text-anchor="end" fill="#a2e5cd">Less error</text>'
    svg += '<path stroke="#9ab7c3" stroke-width="1" d="M20 117 H328 M174 28 V120" stroke-dasharray="3 3"/>'
    for t in [-18, -9, 0, 9, 18]:
        svg += f'<text x="{loc(t)}" y="139" text-anchor="middle">{t}%</text>'
    for a, b, color in [(lo, 0, "#ffd28d"), (0, hi, "#a2e5cd")]:
        svg += f'<path stroke="{color}" d="M{loc(a)} 66 H{loc(b)}" stroke-width="5"/>'
    for n in [lo, hi]:
        svg += f'<path stroke="#fffdf6" d="M{loc(n)} 58 v16" stroke-width="2"/><text x="{loc(n)}" y="96" text-anchor="middle">{pct(n)}</text>'
    return (
        svg
        + f'<circle cx="{loc(estimate)}" cy="66" r="8" fill="#fffdf6" stroke="#182e41" stroke-width="3"/><text x="{loc(estimate)}" y="46" fill="#fffdf6" text-anchor="middle">{pct(estimate)}</text></svg>'
    )


def render():
    d = json.loads((HERE / "results.json").read_text())
    e = json.loads((HERE / "events.json").read_text())
    tabs1 = {
        "raw": "Korean rule",
        "scaled": "Tumor",
        "refit": "Nearby tissue",
        "cap": "Both tissues",
    }
    ii, ll, css = tabs("chapter", tabs1, ".pages")
    ia, la, ca = tabs(
        "contrast",
        {"repeat": "Fixed penalty", "regression": "Learn the penalty"},
        ".bars",
    )
    pages = ""
    for tag, method, desc in [
        (
            "raw",
            "linked",
            "Use the published hazard ratio for groups split at the average reading ratio, then fit a clinical correction.",
        ),
        (
            "scaled",
            "tumor",
            "Let the model learn how tumor readings relate to the outcome.",
        ),
        (
            "refit",
            "nearby",
            "Use the tissue beside the tumor. This gave the lowest average error.",
        ),
        (
            "cap",
            "joint",
            "Learn separate weights for the tumor and the tissue next to it.",
        ),
    ]:
        k = method + " vs clinical"
        gain = d["gains"][k]
        lo, hi = d["bounds"][k]
        direction = "less" if gain > 0 else "more"
        color = "#a2e5cd" if gain > 0 else "#ffd28d"
        pages += f'<div class="view {tag}"><div><small>{escape(tabs1[tag])}</small><div class="number" style="color:{color}">{pct(abs(gain))}</div><p>{direction} error</p><p class="ci">{escape(desc)}</p></div><div class="plot">{plot(gain, lo, hi)}</div></div>'
    bars = ""
    for tag, key in [("repeat", "main"), ("regression", "tuned")]:
        a = e[key]["event"]
        delta = a["clinical"] - a["nearby"]
        bars += f'<div class="barpage {tag}"><div class="pair"><small>Model</small><small>Clinical</small><small>+ Nearby</small></div><div class="pair"><b>Log gain</b><strong>{-a["clinical"]:.3f}</strong><strong>{-a["nearby"]:.3f}</strong></div>'
        bars += f"<p>Adding the nearby sample {'raised' if delta > 0 else 'lowered'} the score by {abs(delta):.4f} per death.</p></div>"
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "css": css + ca,
        "views": pages,
        "inputs": ii,
        "labels": ll,
        "choices": ia,
        "names": la,
        "bars": bars,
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
