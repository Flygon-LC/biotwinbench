"""Build the self-contained results explorer from aggregate archives only."""

import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "colon": "Transverse colon",
    "esophagus": "Esophagus lining",
    "junction": "Gastroesophageal junction",
    "kidney": "Kidney cortex",
    "nerve": "Tibial nerve",
    "sigmoid": "Sigmoid colon",
}


def read(name):
    return json.loads((HERE / f"{name}.json").read_text())


def row(label, values, digits=1):
    point, lo, hi = values
    style = f"--lo:{50 + lo:.3f}%;--hi:{50 + hi:.3f}%;--x:{50 + point:.3f}%"
    if not -50 < lo <= point <= hi < 50:
        raise ValueError("change plot limits")
    return f'''<div class="row" style="{style}"><span>{escape(label)}</span><div class="rail" aria-hidden="true"><i></i><b></b></div><strong>{point:+.{digits}f}%</strong><small>{lo:+.{digits}f} to {hi:+.{digits}f}</small></div>'''


def plot(panel, title, lines):
    n = sum(t["n"] for t in panel["targets"].values())
    return f"""<section><h2>{title}</h2><p>{panel["donors"]} donors · {n} masked readings</p><div class="axis"><span>Higher error</span><span>0</span><span>Lower error</span></div>{"".join(row(*line) for line in lines)}</section>"""


def build():
    study = read("transfer")
    first, new, excluded = study["original"], study["additional"], study["disjoint"]
    pair = read("results")["main"]
    panels = [
        (first, "Five internal tissues"),
        (new, "Seven additional tissues"),
        (pair, "Blood and skin as inputs"),
    ]

    def controls(data):
        available = "direct_pair" in data["gain_over"]
        labels = (
            [
                ("nuisance", "Demographics + lab"),
                ("blood", "Blood alone"),
                ("skin", "Skin alone"),
                ("direct_pair", "Two-input ridge"),
            ]
            if available
            else [
                ("nuisance", "Demographics + lab"),
                ("single", "One tissue"),
                ("joint", "Joint ridge"),
                ("nonlinear", "Nonlinear ridge"),
                ("pooled", "Pooled linear fit"),
                ("fixed", "Fixed correlation (0.20)"),
            ]
        )
        return [(label, data["gain_over"][k]) for k, label in labels]

    a = "".join(plot(p, t, controls(p)) for p, t in panels)
    b = "".join(
        plot(
            p,
            t,
            [
                (LABELS.get(k, k.capitalize()), v["gain"])
                for k, v in p["targets"].items()
            ],
        )
        for p, t in panels
    )
    x, l, h = excluded["gain_over"]["nuisance"]
    m = read("moments")["age_adjusted"]
    c = read("colonies")
    return (
        (HERE / "template.html")
        .read_text()
        .replace("@controls@", a)
        .replace("@tissues@", b)
        .replace("@overlap@", str(study["overlap"]))
        .replace(
            "@subset@",
            f"{excluded['donors']} donors. Relative to demographics and lab effects, error fell {x:.1f}% ({l:+.1f} to {h:+.1f}%)",
        )
        .replace(
            "@external@",
            f"{m['frozen']:.3f} for the frozen model and {m['average']:.3f} for a simple average",
        )
        .replace(
            "@colonies@",
            f"{c['samples']:,} blood-cell colonies from {c['donors']} donors",
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if p.parse_args().check:
        if path.read_text() != build():
            raise SystemExit("Stale demo")
    else:
        path.write_text(build())
