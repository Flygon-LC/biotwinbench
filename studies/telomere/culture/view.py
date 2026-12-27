"""Embed only published cohort-level results and draw paired intervals offline."""

import json

from .evaluate import HERE


def fmt(v):
    return f"{v:+.1f}%".replace("-", "−")


def pane(items):
    return "".join(
        f'<span data-n="{i}" aria-hidden="{str(i != 0).lower()}">{item}</span>'
        for i, item in enumerate(items)
    )


def coords(row):
    v, lo, hi = row[:3]
    if not -100 < lo < v < hi < 80:
        raise ValueError("Axis range")
    return [(v + 100) / 1.8, (lo + 100) / 1.8, (hi - lo) / 180]


def render():
    g = json.loads((HERE / "gap.json").read_text())
    labels = ["UK", "Spain"]
    modes = ["full_linear", "full_rank", "negative_linear"]
    states = [g[mode][s] for s in ["uk", "spain"] for mode in modes]
    table = [[r[k] for k in ["leukemia", "germany", "lines"]] for r in states]
    plot = [[coords(row) for row in t] for t in table]
    source = pane(
        [
            f"{k} CLL supplies the strength of the link. Each test group sets its own scale."
            for k in labels
            for _ in modes
        ]
    )
    notes = pane(
        [
            "Main test · Predict log telomeric DNA content in tumors and log read span in cell lines. Both models use the same background measurements.",
            "Ranks · Replace each value by its position among local training measurements. This reduces the influence of extreme values.",
            "Control · Switch the target to DNA content in the comparison samples or whole-read length in cell lines. Neither measures the tumor signal.",
        ]
        * 2
    )
    charts = ""
    for j, title in enumerate(
        [
            ["Spain · CLL · 90"] * 3 + ["UK · CLL · 460"] * 3,
            ["German lymphoma · 100"] * 6,
            ["Cultured cells · 116"] * 6,
        ]
    ):
        rows = [r[j] for r in table]
        mid, left, length = plot[0][j]
        numbers = pane(
            [
                f'<span class="{"pos" if v[0] >= 0 else "neg"}">{fmt(v[0])}</span>'
                for v in rows
            ]
        )
        bands = pane([f"95% interval {fmt(v[1])} to {fmt(v[2])}" for v in rows])
        charts += f'<div class="summary"><b class="stack">{pane(title)}</b><div class="stack read">{numbers}</div></div><div class="plot" aria-hidden="true"><i class="track" style="transform:translateX({left}%) scaleX({length})"></i><i class="point" style="transform:translateX({mid}%)"></i></div><div class="stack interval">{bands}</div>'
    return (
        (HERE / "template.html")
        .read_text()
        .replace("%%source%%", source)
        .replace("%%notes%%", notes)
        .replace("%%charts%%", charts)
        .replace("%%plot%%", json.dumps(plot, allow_nan=False))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
