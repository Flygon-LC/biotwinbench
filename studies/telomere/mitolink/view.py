"""Render offline three-study transfer demo from aggregate JSON archives only."""

import json

from .evaluate import HERE

AXIS_LO = -80.0
AXIS_HI = 40.0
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
    data = json.loads((HERE / "batch.json").read_text())
    coef = json.loads((HERE / "mixture.json").read_text())["all"]["difference"]

    def gap(t):
        return (coef[0] * t + coef[1]) * t + coef[2]

    pts = [(i * 3, 116 - 6200 * gap(i / 200)) for i in range(201)]
    path = "M" + " L".join(f"{a},{b:.3f}" for a, b in pts)
    source = pane(
        [
            "Fit in another lab. Compare with a model using earlier telomere change and timing alone.",
            "Fit in the same lab, leaving the test donor out. Compare with earlier telomere change and timing alone.",
            "Fit in another lab. Let the comparison model learn curves and interactions from telomere history and timing.",
        ]
    )
    notes = pane(
        [
            "Growth helped on average in both fibroblast studies. It hurt on all four Oja lines, where we averaged the two external forecasts.",
            "All three estimates favor adding growth. Every range includes zero, so these small gains remain uncertain.",
            "Giving the baseline more flexibility shrinks the apparent benefit in both fibroblast studies. Neither gain is clear.",
        ]
    )
    plots = [[], [], []]
    charts = ""
    for lab, src, label in [
        ("sturm", "salpea", "Sturm"),
        ("salpea", "sturm", "Salpea"),
        ("oja", "ensemble", "Oja"),
    ]:
        t = data[lab]
        transfer = t["transfer"][src]["checks"]
        rows = []
        for i, z in enumerate(
            [
                transfer["history"],
                t["local"]["checks"]["history"],
                transfer["history_quad"],
            ]
        ):
            row = [z["gain"], *z["interval"]]
            rows.append(row)
            plots[i].append(coords(row))
        mid, left, length = plots[0][-1]
        numbers = pane(
            [
                f'<span class="{"pos" if r[0] >= 0 else "neg"}">{fmt(r[0])}</span>'
                for r in rows
            ]
        )
        bands = pane([f"95% interval {fmt(r[1])} to {fmt(r[2])}" for r in rows])
        charts += (
            f'<div class="summary"><b>{label} · {t["units"]} donors</b><div class="stack read">{numbers}</div></div>'
            f'<div class="plot" aria-hidden="true"><i class="track" style="transform:translateX({left}%) scaleX({length})"></i>'
            f'<i class="point" style="transform:translateX({mid}%)"></i></div><div class="stack interval">{bands}</div>'
        )
    fifth = json.loads((HERE / "external.json").read_text())
    gap_pct = fifth["result"]["checks"]["history"]["gain"]
    s = (HERE / "template.html").read_text()
    for key, value in {
        "later": f"{-gap_pct:.1f}%",
        "source": source,
        "notes": notes,
        "charts": charts,
        "plot": json.dumps(plots),
        "curve": path,
        "coeff": json.dumps(coef),
        "top": pts[100][1],
        "gap": f"{gap(0.5):.5f}",
    }.items():
        s = s.replace("%%" + key + "%%", str(value))
    return s


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
