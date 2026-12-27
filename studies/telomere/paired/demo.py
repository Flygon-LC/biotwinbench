"""Build a self-contained comparison from the checked aggregates."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(label, r):
    def value(x):
        return f"{x:+.2f}".replace("-", "−")

    lo, hi = r["interval"]
    x = r["gain"]
    if not -50 < lo < x < hi < 50:
        raise ValueError("Check scale")
    kind = "gain" if x > 0 else "loss"
    return f'<div class="row {kind}"><span>{label}</span><div class="rail" aria-hidden="true" style="--lo:{50 + lo:.3f}%;--hi:{50 + hi:.3f}%;--x:{50 + x:.3f}%"><i></i><b></b></div><strong>{value(x)}%</strong><small>{value(lo)} to {value(hi)}</small></div>'


def build():
    a = json.loads((HERE / "state.json").read_text())["studies"]
    b = json.loads((HERE / "transfer.json").read_text())["assays"]
    panels = ""
    for task, css in [("tumor", "first"), ("saliva", "second")]:

        def lines(which, task=task):
            out = '<div class="axis"><span>−50%</span><span>0</span><span>+50%</span></div>'
            for key, label in [
                ("length", "Length · 484"),
                ("content", "Content · 485"),
            ]:
                panel = a[task][key + "_linear"]
                metric = panel[which] if which else b[key]["European"][task]
                out += row(label, metric)
            return out

        panels += f"""<div class="view {css}">
<section><h2>Predict the gap between two people</h2>
<p>Use only the published IGHV subtype difference. Compare with guessing equal values. No UK outcomes used for fitting.</p>{lines(None)}</section>
<section><h2>Add subtype to a regression</h2>
<p>Compare with the same refitted regression using sequencing measurements and mutation counts, with subtype hidden.</p>{lines("increment")}</section>
<section><h2>Let the regression learn the difference</h2>
<p>Does the published difference beat one estimated from the other UK patients? Both models know the subtype.</p>{lines("vs_free")}</section></div>"""
    style = (
        (HERE.parent / "tissues/template.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@style@", style)
        .replace("@panels@", panels)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    out = HERE / "demo.html"
    if p.parse_args().check:
        if out.read_text() != build():
            raise SystemExit("Pair demo mismatch")
    else:
        out.write_text(build())
