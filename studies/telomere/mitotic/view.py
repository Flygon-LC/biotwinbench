"""Render offline three-study passage demo from aggregate JSON archives only."""

import json

from .evaluate import HERE

AXIS_LO = -160.0
AXIS_HI = 100.0
SPAN = AXIS_HI - AXIS_LO


def fmt(v):
    return f"{v:+.1f}%".replace("-", "−")


def pane(items):
    return "".join(
        f'<span data-n="{i}" aria-hidden="{str(i != 0).lower()}">{item}</span>'
        for i, item in enumerate(items)
    )


def coords(row):
    v, lo, hi = row
    if not AXIS_LO <= lo <= v <= hi <= AXIS_HI:
        raise ValueError("Invalid interval order")
    vc = min(max(v, AXIS_LO + 1.0), AXIS_HI - 1.0)
    loc = min(max(lo, AXIS_LO), AXIS_HI - 1.0)
    hic = min(max(hi, loc + 1.0), AXIS_HI)
    return [
        (vc - AXIS_LO) / (SPAN / 100.0),
        (loc - AXIS_LO) / (SPAN / 100.0),
        (hic - loc) / SPAN,
    ]


def render():
    data = json.loads((HERE / "clocks.json").read_text())
    states = []
    series = [
        ("sturm", "Sturm · fibroblasts"),
        ("lee", "Lee · disc cells"),
        ("oja", "Oja · stromal cells"),
    ]
    titles = [[] for _ in series]
    for mode in ("observed", "saturating"):
        local = data[mode]["local"]
        for k in ("growth", "both"):
            rows = []
            for j, (key, label) in enumerate(series):
                z = local[key]
                titles[j].append(f"{label} · {z['lines']} lines")
                rows.append([z[k]["gain"], *z[k]["interval"]])
            states.append(rows)
    plot = [[coords(r) for r in st] for st in states]
    source = pane(
        [
            "Start at the first reading. Estimate later telomere loss using the measured population growth between visits.",
            "Start at the first reading. Use both measured growth and the number of transfers between visits.",
            "Use two early readings. Predict growth from the initial pace and a slowing curve, then estimate telomere loss.",
            "Use two early readings. Combine predicted growth with the number of transfers to estimate telomere loss.",
        ]
    )
    notes = pane(
        [
            "The simpler transfer count had lower average error in all three studies. Two intervals include a possible gain from population growth.",
            "Adding measured growth raised average squared error in all three studies. Only the Lee interval excludes zero.",
            "Growth helped on the Sturm data, where the curve was developed. The gain disappeared in Lee and reversed in Oja.",
            "The largest gain came from four Oja donors. It failed the donor omission check and the model lost ground in Lee.",
        ]
    )
    charts = ""
    for j in range(3):
        rows = [st[j] for st in states]
        mid, left, length = plot[0][j]
        numbers = pane(
            [
                f'<span class="{"pos" if r[0] >= 0 else "neg"}">{fmt(r[0])}</span>'
                for r in rows
            ]
        )
        bands = pane([f"95% interval {fmt(r[1])} to {fmt(r[2])}" for r in rows])
        charts += (
            f'<div class="summary"><b class="stack">{pane(titles[j])}</b>'
            f'<div class="stack read">{numbers}</div></div>'
            f'<div class="plot" aria-hidden="true">'
            f'<i class="track" style="transform:translateX({left}%) scaleX({length})"></i>'
            f'<i class="point" style="transform:translateX({mid}%)"></i></div>'
            f'<div class="stack interval">{bands}</div>'
        )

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
