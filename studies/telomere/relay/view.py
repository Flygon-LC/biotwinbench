"""Render a self-contained comparison using the replayed aggregate scores."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def switch(heading, items):
    controls = "".join(f'<button type="button">{key}</button>' for key in items)
    body = "".join(f'<div class="layer">{value}</div>' for value in items.values())
    return f'<div class="switcher"><nav aria-label="{heading}">{controls}</nav><div class="stack" aria-live="polite" aria-atomic="true">{body}</div></div>'


def row(label, score, limit):
    if not 0 <= score <= limit:
        raise ValueError("Value outside chart scale")
    return f"""<div class="row"><span>{label}</span><div class="track"><i class="bar" style="--w:{100 * score / limit:.3f}%"></i></div><strong>{score:.3f}</strong></div>"""


def build():
    d = json.loads((ROOT / "results.json").read_text())
    sw = d["matches"]["swiss"]
    left, right = sw["means"]
    hero = f"""<div class="finding"><div class="stat">
<div><div class="eyebrow">Swiss study · 10–32 years later</div>
<p>Recipients had the shorter reading</p></div>
<div class="number">{sw["shorter"]} / {sw["n"]}</div></div>
<div>{row("Donors", left, 0.8)}{row("Recipients", right, 0.8)}</div>
<p class="note push">Mean relative telomere length in granulocytes, in T/S units. Each bar starts at zero.</p></div>"""
    proof = d["press"]["swiss"]
    floors = {}
    for name, path, result, note in [
        (
            "Straight line",
            "M9 13 L96 60",
            proof["percent_floor"],
            f"After removing any one pair, the lower bound stays above {int(proof['delete_floor'] * 100) / 100:.2f}%.",
        ),
        (
            "Bend at 60",
            "M9 13 L51 20 L96 60",
            proof["age_bases"]["hinge60"][1],
            "Allow a change in slope at age 60 and the guaranteed advantage shrinks.",
        ),
        (
            "Quadratic",
            "M9 13 Q78 6 96 60",
            proof["age_bases"]["quadratic"][1],
            "With a curved age trend, these figures leave open which model has lower error.",
        ),
    ]:
        number = "Unresolved" if result is None else f"≥ {int(result * 100) / 100:.2f}%"
        line = (
            "No positive lower bound" if result is None else "lower mean squared error"
        )
        floors[name] = f"""<p class="eyebrow">{name} · held-out pairs</p>
<div class="line signal"><svg class="curve" viewBox="0 0 106 78" aria-hidden="true"><path d="M6 4V69H102" stroke="#a0b6ae" fill="none" stroke-width="1.5"/><path d="{path}" stroke="#006e60" stroke-width="4" fill="none" stroke-linecap="round"/></svg>
<div><div class="big {"muted" if result is None else ""}">{number}</div><p class="tag">{line}</p></div></div>
<p class="mini">{note} The sketch illustrates the model shape.</p>"""
    khan = {}
    obj = d["press"]["blood"]
    old, shift, learn = obj["mse"]
    age = d["shift"]["reported_age"]["blood"]
    for name, base, adj, gain, note in [
        (
            "Age line",
            old,
            shift,
            obj["shift_vs_age"],
            "Estimate one common age slope from the remaining 29 pairs.",
        ),
        (
            "Flexible age",
            age["mse"]["curve"],
            age["mse"]["curve_shift"],
            age["percent_mse"]["curve"]["gain"],
            "Fit any decreasing curve on age. The adjustment still helps.",
        ),
        (
            "Age + role",
            learn,
            shift,
            obj["shift_vs_learned"],
            "A simple regression that estimates its own group difference wins.",
        ),
    ]:
        khan[name] = f"""<div class="eyebrow">{name} · 30 pairs</div>
<div class="keyrow signal"><div class="big {"rust" if gain < 0 else ""}">{abs(gain):.1f}%</div><p><b>{"More" if gain < 0 else "Less"} error.</b> {note}</p></div>
<p class="note push">Mean squared error (kb²)</p>
{row(name, base, 0.75)}{row("Fixed adjustment", adj, 0.75)}"""
    cord = {}
    for day in ("28", "100", "180", "365"):
        t = d["cord"]["days"][day]
        err = t["rmse"]
        third = "mean" if day == "28" else "copy"
        name = "Training mean" if third == "mean" else "Copy day 28"
        lo, _, hi = t["bootstrap"]
        cord[f"Day {day}"] = f"""<div class="eyebrow">Day {day} · {t["n"]} people</div>
<p class="mini">{"Only one model knows which unit took over." if day == "28" else "Both models also see the recipient’s day 28 measurement."}</p>
<p class="note push">Root mean squared error (kb)</p>
{row("Both lengths", err["unordered"], 2.5)}{row("Add unit label", err["role"], 2.5)}{row(name, err[third], 2.5)}
<p class="mini"><b>Change in error with the label</b> &nbsp; {abs(t["gain"]):.1f}% {"lower" if t["gain"] > 0 else "higher"}. The range runs from {abs(lo):.1f}% higher to {hi:.1f}% lower.</p>"""
    return (
        (ROOT / "template.html")
        .read_text()
        .replace("@@SWISS@@", hero)
        .replace("@@FLOOR@@", switch("Age model", floors))
        .replace("@@KHAN@@", switch("Comparison", khan))
        .replace("@@CORD@@", switch("Time since transplant", cord))
    )


def check():
    if (ROOT / "demo.html").read_text() != build():
        raise ValueError("Demo changed")


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(build())
