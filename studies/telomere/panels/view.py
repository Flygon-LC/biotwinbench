"""Generate a standalone result explorer from aggregate scores."""

import json
from pathlib import Path

ROOT = Path(__file__).parent
NAMES = ["All genes", "Top 20", "Same arm", "Correlations"]
TEXT = [
    "The control can use every shared input. The new model gives extra weight to genes on the same chromosome arm as the hidden one.",
    "The control uses the 20 genes most correlated with each target in training. It selects them again within each training fold.",
    "The control uses only genes on the same arm. The new model can also use the rest of the measured genes.",
    "Both models now give extra weight to genes that track the hidden reading in training. Does adding chromosome location still help?",
]


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def fmt(x):
    return f"{x:+.2f}".replace("-", "−")


def render():
    a = read("arm")
    b = read("sequence")
    rows = [
        ("Lung A", a["lung91"]),
        ("Lung B", a["lung60"]),
        ("Colon", a["colon177"]),
        ("Lung C", b["tumor"]["fpkm"]),
        ("Lung A", a["normal65"]),
        ("Lung B", a["normal60"]),
        ("Lung C", b["adjacent"]["fpkm"]),
    ]

    strong = read("stress")
    comparisons = [strong["array"][k] for k in ["lung91", "lung60", "colon177"]] + [
        strong["tumor"]["fpkm"],
        strong["array"]["normal65"],
        strong["array"]["normal60"],
        strong["adjacent"]["fpkm"],
    ]
    for (_, data), check in zip(rows, comparisons, strict=True):
        data["added"] = check["added"]

    def pane(i, model):
        low, high = -12, 28

        def pos(x):
            return (x - low) / (high - low) * 100

        content = f'<article><p class="desc">{TEXT[i]}</p>'
        for n, (label, data) in enumerate(rows):
            if n in (0, 4):
                caption = "Tumor" if n == 0 else "Adjacent"
                content += f'<div class="head"><strong>{caption}</strong><div class="axis"><span>−12</span><span style="left:30%">0</span><span>+28%</span></div><strong>Gain</strong></div>'
            d = data[model]
            v = d["gain"]
            l, h = d["range"]
            cl = "neg" if v < 0 else "pos"
            content += f'<div class="row {cl}"><span>{label} <small> {data["n"]}</small></span><div class="rail"><i style="left:{max(0, pos(l)):.3f}%;right:{max(0, 100 - pos(h)):.3f}%"></i><b style="left:{pos(v):.3f}%"></b></div><output>{fmt(v)}%<small>{fmt(l)} to {fmt(h)}</small></output></div>'
        return content + "</article>"

    cards = '<div class="cards">'
    scores = read("colon")
    cards_data = [
        ("GSE33113", scores["GSE33113"]),
        ("GSE37892", scores["GSE37892"]),
        ("GSE21510", read("tissue")["microdissected"]),
    ]
    for k, d in cards_data:
        low, high = d["refits"]
        cards += f"""<div><a href="{"tissue" if k == "GSE21510" else "colon"}.json">{k}</a><strong>{d["increment"]["gain"]:.2f}%</strong><small>{d["n"]} samples · 95% range {low:.2f}–{high:.2f}%</small></div>"""
    cards += "</div>"
    panels = "".join(
        pane(i, s) for i, s in enumerate(["all", "sparse", "arm", "added"])
    )
    buttons = "".join(
        f'<button type="button" aria-pressed="{str(i == 0).lower()}">{k}</button>'
        for i, k in enumerate(NAMES)
    )
    return (
        (ROOT / "template.html")
        .read_text()
        .replace("@@PANELS@@", panels)
        .replace("@@BUTTONS@@", buttons)
        .replace("@@CARDS@@", cards)
    )


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
