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
    if not -20 <= lo < hi <= 20:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 7

    svg = '<svg role="img" aria-label="Error reduction with participant resampling interval" viewBox="0 0 348 159">'
    svg += '<text x="8" y="18" fill="#ffd28d">More error</text><text x="340" y="18" text-anchor="end" fill="#a2e5cd">Less error</text>'
    svg += '<path stroke="#9ab7c3" stroke-width="1" d="M20 117 H328 M174 28 V120" stroke-dasharray="3 3"/>'
    for t in [-20, -10, 0, 10, 20]:
        svg += f'<text x="{loc(t)}" y="139" text-anchor="middle">{t}%</text>'
    for a, b, color in [
        (lo, max(lo, min(0, hi)), "#ffd28d"),
        (min(hi, max(0, lo)), hi, "#a2e5cd"),
    ]:
        svg += f'<path stroke="{color}" d="M{loc(a)} 66 H{loc(b)}" stroke-width="5"/>'
    for n in [lo, hi]:
        svg += f'<path stroke="#fffdf6" d="M{loc(n)} 58 v16" stroke-width="2"/><text x="{loc(n)}" y="96" text-anchor="middle">{pct(n)}</text>'
    return (
        svg
        + f'<circle cx="{loc(estimate)}" cy="66" r="8" fill="#fffdf6" stroke="#182e41" stroke-width="3"/><text x="{loc(estimate)}" y="46" fill="#fffdf6" text-anchor="middle">{pct(estimate)}</text></svg>'
    )


def render():
    d = json.loads((HERE / "results.json").read_text())
    extra = json.loads((HERE / "novel.json").read_text())["new"]
    surv = json.loads((HERE / "ordering.json").read_text())
    ii, ll, css = tabs(
        "split",
        {
            "raw": "Other projects",
            "scaled": "Swap sides",
            "refit": "New cancers",
            "cap": "Simple control",
        },
        ".pages",
    )
    ia, la, cs = tabs(
        "event", {"repeat": "Other projects", "regression": "Swap sides"}, ".bars"
    )
    pages = bars = ""
    projects = {}
    for key, part, title, desc in [
        (
            "raw",
            d["forward"],
            "Test on 462 people",
            "Train on the largest project for each of eight cancer types. Test on the ten other projects. The matched reading helped in eight.",
        ),
        (
            "scaled",
            d["reverse"],
            "Test on 766 people",
            "Train on the ten smaller projects. Test on the eight larger ones. The matched reading helped in seven.",
        ),
        (
            "refit",
            extra,
            "Test on 691 people",
            "Train on all 18 original projects. Test on 12 different cancer types. Seven improved. This follow-up used the same sequencing resource.",
        ),
        (
            "cap",
            extra,
            "Test on 691 people",
            "Both models now get the match. The simpler one uses only age, sex, cancer type and that reading. Adding tumor genome features gave no clear gain.",
        ),
    ]:
        ctrl = (
            "over_simple"
            if key == "cap"
            else ("matched" if key == "refit" else "context")
        )
        g = part["gain"][ctrl]
        lo, hi = part["bounds"][ctrl]
        color = "#a2e5cd" if g > 0 else "#ffd28d"
        pages += f'<div class="view {key}"><div><small>{title}</small><div class="number" style="color:{color}">{abs(g):.2f}%</div><p>{"less" if g > 0 else "more"} squared error</p><p class="ci">95% range {interval((lo, hi))}</p></div><div class="plot">{plot(g, lo, hi)}</div><div class="extra">{desc}</div></div>'
    for tag, name in [("repeat", "forward"), ("regression", "reverse")]:
        projects.update(
            {k: v["gain"]["context"] for k, v in d[name]["project"].items()}
        )
        s = surv[name]
        n = sum(v[0] for v in s["test"].values())
        lo, hi = s["bounds"]["context"]
        bars += f"""<div class="barpage {tag}"><div class="pair"><small>Equal odds</small><small>Context</small><small>+ Both</small></div><div class="pair"><strong>0.693</strong><strong>{s["scores"]["context"][0]:.3f}</strong><strong>{s["scores"]["both"][0]:.3f}</strong></div><p>In {n} test participants, adding both telomere readings increased log loss by {-s["gains"]["context"]:.3f}. The 95% range for this increase was {-hi:+.3f} to {-lo:+.3f}.</p></div>"""
    tiles = "".join(
        f'<div class="{"loss" if v < 0 else ""}"><small>{escape(k)}</small><b>{v:+.1f}%</b></div>'
        for k, v in sorted(projects.items(), key=lambda a: -a[1])
    )
    layout = (HERE / "layout.html").read_text()
    for k, v in {
        "tiles": tiles,
        "inputs": ii,
        "labels": ll,
        "css": css + cs,
        "views": pages,
        "choices": ia,
        "names": la,
        "bars": bars,
    }.items():
        layout = layout.replace("%%" + k + "%%", v)
    if "%%" in layout:
        raise ValueError("Unfilled page")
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
