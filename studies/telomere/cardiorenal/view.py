"""Render an offline, progressively enhanced research figure from aggregate scores."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
YEARS = {"2001": "2001–02", "2003": "2003–04"}


def toggle(name, panels):
    controls = "".join(f'<button type="button">{label}</button>' for label, _ in panels)
    views = "".join(f'<article class="layer">{html}</article>' for _, html in panels)
    return f'<nav class="buttonset" aria-label="{name}">{controls}</nav><div class="stack" aria-live="polite">{views}</div>'


def pct(v):
    return f"{v:.2f}%".replace("-", "−")


def plot(group, n, r):
    a, b = r["pct_ci"]
    v = r["pct"]
    if not -4 <= a <= v <= b <= 16:
        raise ValueError("Inspect plot range")
    cls = "cross" if a <= 0 <= b else "positive"
    return f"""<div class="plot {cls}"><div class="spread"><span class="desc">{group} · {n:,} people</span><strong class="kpi">{pct(v)}</strong></div>
    <div class="track" aria-hidden="true"><span class="line" style="left:{(4 + a) * 5:.4f}%;width:{(b - a) * 5:.4f}%"></span><span class="dot" style="left:{(4 + v) * 5:.4f}%"></span></div>
    <div class="meta">95% interval from {pct(a)} to {pct(b)}</div></div>"""


def forest(d):
    base = d["main"]["flexible"]
    wide = d["challenge"]["expanded"]["tests"]
    tree = d["tree"]["test"]
    panels = []
    for label, results, key, title, note in [
        (
            "All three",
            base,
            "joint_vs_routine",
            "Heart and kidney markers together",
            "Add NT-proBNP, troponin T and cystatin C to 17 routine inputs, including age, smoking and blood chemistry.",
        ),
        (
            "25 inputs",
            wide,
            "joint_vs_routine",
            "Start with a stronger comparison",
            "Add the same three tests after including eight more inputs, such as blood pressure and prior heart disease. This check came after the first scores.",
        ),
        (
            "Trees",
            tree,
            "joint_vs_routine",
            "Change the forecasting method",
            "Use boosted trees in place of regression. These intervals hold the trained models fixed. The other views refit on each draw.",
        ),
        (
            "Heart",
            base,
            "joint_vs_cystatin",
            "Add the two heart markers last",
            "Start with routine inputs and cystatin C. The gain from adding the heart markers is uncertain in the second survey.",
        ),
        (
            "Kidney",
            base,
            "joint_vs_cardiac",
            "Add the kidney marker last",
            "Start with routine inputs and both heart markers. The gain from adding cystatin C is uncertain in the first survey.",
        ),
        (
            "Interaction",
            base,
            "linked_vs_joint",
            "Do the markers work differently together?",
            "Let the effect of the heart readings change with cystatin C. This extra term did not improve either forecast.",
        ),
        (
            "Telomeres",
            base,
            "joint_ts_vs_joint",
            "Add blood telomere length last",
            "Both models already use all three markers. The small difference leaves open whether telomere length improves prediction.",
        ),
    ]:
        html = f'<h3>{title}</h3><p class="note">{note}</p><div class="figure">'
        for year, group in YEARS.items():
            if key in results[year]["contrasts"]:
                n = wide[year]["n"] if results is wide else d["panel"][year]["n"]
                html += plot(group, n, results[year]["contrasts"][key])
            else:
                html += '<div class="skip"><b>2003–04</b><br>No telomere readings available.</div>'
        html += '<div class="axis"><span>−4%</span><span>0%</span><span>4%</span><span>8%</span><span>12%</span><span>16%</span></div></div>'
        panels.append((label, html))
    return toggle("Ten-year comparisons", panels)


def rank(d):
    data = d["graz"]["all"]
    panels = []
    for k, name in [
        ("all", "Graz"),
        ("2001", "U.S. 2001–02"),
        ("2003", "U.S. 2003–04"),
    ]:
        if k == "all":
            m = {k: v["auc"] for k, v in data["models"].items()}
            n = data["n"]
            note = "The pair gained just 0.14 percentage points over the model with troponin as its only heart marker. Its 95% interval ran from −3.33 to +3.57 points."
        else:
            m = data["survey"][k]["models"]
            n = d["challenge"]["expanded"]["tests"][k]["n"]
            note = "These smaller models use the same coefficients as in Graz. They were trained once in the U.S. survey of 1999–2000."
        html = f'<h3>{name} · {n:,} people</h3><div class="rates">'
        for key, label in [
            ("base", "Basic model"),
            ("bnp", "+ NT-proBNP"),
            ("tnt", "+ Troponin T"),
            ("both", "+ Both"),
        ]:
            v = 100 * m[key]
            html += f'<div class="rate"><span>{label}</span><div class="bar"><span class="fill" style="width:{v:.4f}%"></span></div><b>{v:.1f}%</b></div>'
        panels.append((name, html + f'</div><p class="note">{note}</p>'))
    return toggle("Select a cohort", panels)


def render():
    d = json.loads((HERE / "results.json").read_text())
    return (
        (HERE / "template.html")
        .read_text()
        .replace("@@FOREST@@", forest(d))
        .replace("@@RANK@@", rank(d))
    )


def check():
    if render() != (HERE / "demo.html").read_text():
        raise ValueError("Offline graphic differs")


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
