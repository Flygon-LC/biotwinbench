"""Render the offline research demo using only archived aggregates."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "reserve"


def render():
    results = json.loads((BASE / "center.json").read_text())
    if results["sign_enumeration"] != {
        "assignments": 64,
        "activity": 2,
        "any_marker": 30,
        "two_or_more_markers": 10,
    }:
        raise ValueError("refresh selection copy")
    layers = []
    names = (("activity", "Telomerase activity"), ("CD73", "CD73"), ("CD105", "CD105"))
    for n, res in results["splits"].items():
        splits = res["activity"]["splits"]
        lines = []
        for k, label in names:
            r = res[k]
            lines.append(
                f"""<div class="row {k}"><b>{label}</b><span class="track"><i style="--w:{r["mae"] * 5:.3f}%"></i></span><strong>{r["mae"]:.2f}</strong><small>{r["correct"]}/{r["calls"]}</small></div>"""
            )
        layers.append(
            f"""<section class="layer" aria-hidden="{"false" if n == "1" else "true"}" aria-label="Hold out {n}"><div class="row header"><span>Predictor</span><span class="hint">Shorter is better</span><span>Error</span><span>Right</span></div>{"".join(lines)}<div class="count">{splits} splits × {n} held out = {splits * int(n)} predictions from the same six donors</div></section>"""
        )
    return (
        (HERE / "template.html")
        .read_text()
        .replace("@@layers@@", "".join(layers))
        .replace("@@grid@@", "<i></i>" * 64)
    )


def check():
    if render() != (HERE / "demo.html").read_text():
        raise ValueError("demo differs from archive")


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
