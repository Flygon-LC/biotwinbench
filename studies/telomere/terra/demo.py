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
    if not -20 <= lo < hi <= 20:
        raise ValueError("Recheck interval scale")

    def loc(x):
        return 174 + x * 7

    svg = '<svg role="img" aria-label="Error reduction with uncertainty interval" viewBox="0 0 348 159">'
    svg += '<text x="8" y="18" fill="#ffd28d">More error</text><text x="340" y="18" text-anchor="end" fill="#a2e5cd">Less error</text>'
    svg += '<path stroke="#9ab7c3" stroke-width="1" d="M20 117 H328 M174 26 V77" stroke-dasharray="3 3"/>'
    for t in [-20, -10, 0, 10, 20]:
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
    r, a, b, c, f = [
        json.loads((HERE / (k + ".json")).read_text())
        for k in ["results", "insertions", "reserve", "rotation", "families"]
    ]
    inp, labels, css = tabs(
        "tests",
        {
            "raw": "First test",
            "scaled": "New samples",
            "refit": "Rotation",
            "cap": "RNA test",
        },
        ".pages",
    )
    y = r["A to B"]
    views = ""
    for key, num, ci, title, summary, extra in [
        (
            "raw",
            a["effects"]["panel"],
            a["interval"]["panel"],
            "1,435 primary tumors",
            "Add telomere features to the broad model.",
            "The interval crosses zero. Results worsened in the combined set of Japanese and Chinese projects.",
        ),
        (
            "scaled",
            b["all"]["effects"]["panel"],
            b["interval"]["panel"],
            "289 excluded samples",
            "Use the simpler model on small projects and on recurrent or metastatic tumors.",
            "Average error fell in both groups. The interval still includes a loss.",
        ),
        (
            "refit",
            c["effects"]["mixture"],
            c["interval"]["mixture"],
            "Exploratory · 32 projects",
            "Train on all but one project and evaluate on the one left out. Repeat for each project.",
            "We chose this test after seeing earlier results. The interval resamples projects with predictions fixed.",
        ),
        (
            "cap",
            y["effects"]["DNA"],
            y["interval"]["DNA"],
            "341 tumors · DNA to RNA",
            "Use DNA content to estimate an RNA signal called TERRA.",
            "The effect changed direction between training groups. Test error increased both ways. The first direction is shown.",
        ),
    ]:
        views += f'<article class="view {key}"><div><small>{escape(title)}</small><div class="number">{pct(num)}</div>{escape(summary)}</div><div class="plot">{plot(num, *ci)}</div><div class="extra">{escape(extra)}</div></article>'
    choices, names, css2 = tabs(
        "display", {"repeat": "First test", "regression": "New samples"}, ".bars"
    )
    bars = ""
    for key, d, models, desc in [
        (
            "repeat",
            a["mse"],
            [("Broad", "base", "baseFull"), ("Simpler", "lean", "leanFull")],
            "Both fits used 646 US tumors. The simpler fit transferred better on average.",
        ),
        (
            "regression",
            b["all"]["mse"],
            [("Broad", "base", "baseFull"), ("Simpler", "lean", "leanFull")],
            "Both fits used 2,081 primary tumors. The two sample groups get equal weight.",
        ),
    ]:
        body = '<div class="pair"><span>Error ↓</span><span>Without</span><span>With</span></div>'
        for title, l, h in models:
            body += f'<div class="pair"><div>{title}</div><strong>{d[l]:.4f}</strong><strong>{d[h]:.4f}</strong></div>'
        bars += f'<div class="barpage {key}">{body}<p>{desc}</p></div>'
    projects = sorted(
        [(v["effects"]["mixture"], k) for k, v in c["projects"].items()], reverse=True
    )
    tiles = "".join(
        f'<div class="{("lost" if v < 0 else "won")}"><small>{escape(k)}</small><b>{format(v, "+.2f" if abs(v) < 0.05 else "+.1f")}%</b></div>'
        for v, k in projects
    )
    headline = f"<b>Results depend on the test.</b> The first two junction tests fell short. In an exploratory comparison, telomere measurements reduced average error by {pct(c['effects']['mixture'])}. They helped in {sum(v > 0 for v, k in projects)} of {len(projects)} projects."
    repeat = "These predictions average a regression and a tree model. In each project both models were trained on the other 31 projects. The fit with telomere inputs beat all 999 checks that swapped those inputs between similar samples."
    family = f"We grouped related tumors, then held out each of {len(f['full']['groups'])} families in turn. Average error reduction was {pct(f['full']['gain'])}. Refitting after removing one family at a time gave an approximate 95% interval of {pct(f['interval'][0])} to {pct(f['interval'][1])}."
    family += f" Removing bone and soft tissue from training and testing left {pct(f['omitBest'])} after refitting."
    calls = json.loads((HERE / "second.json").read_text())
    main, reduced = calls["all"]["new"], calls["restricted"]["new"]
    second = f"Using their labels, the average error reduction was {pct(main['gain'])}. Without bone and soft tissue it fell to {pct(reduced['gain'])}, with a 95% interval from {pct(reduced['interval'][0])} to {pct(reduced['interval'][1])}."
    ex = json.loads((HERE / "lines.json").read_text())["exome"]
    before, after = json.loads((HERE / "line_audit.json").read_text())["auc"][0]
    low, high = ex["interval"][0]
    lines = f"We held out each of {ex['sites']} tissue groups in turn. Across {ex['n']} cell lines, a separate telomere measurement helped rank which lines had new chromosome ends. The ranking score (AUC) rose from {before:.3f} to {after:.3f}, where 0.5 is chance. Probability error fell by {ex['gains'][0]:.2f}% (95% interval for improvement from {pct(low)} to {pct(high)})."
    external = json.loads((HERE / "lung.json").read_text())
    first = external["primary"]
    before, after = first["auc"][0]
    low, high = external["refitted"]["interval"][0]
    lung = f"No clear gain. We trained fresh models on {external['training'][0]:,} tumors from other tissues and tested them on {first['n']} lung tumors outside the original dataset. Adding telomere measurements lowered AUC from {before:.3f} to {after:.3f}. Probability error fell by {first['gains'][0]:.2f}%, with a 95% interval for improvement from {pct(low)} to {pct(high)}."
    page = (HERE / "layout.html").read_text()
    for k, v in {
        "second": second,
        "lines": lines,
        "lung": lung,
        "inputs": inp,
        "labels": labels,
        "css": css + css2,
        "views": views,
        "choices": choices,
        "names": names,
        "bars": bars,
        "map": tiles,
        "headline": headline,
        "family": family,
        "repeat": repeat,
    }.items():
        page = page.replace("%%" + k + "%%", v)
    if "%%" in page:
        raise ValueError("Unfilled page")
    return page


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
