"""Render a standalone comparison from aggregate reports only."""

import json
import math
from pathlib import Path

from .replay import replay

ROOT = Path(__file__).parent
NAMES = ["Telomere panel", "Other genes", "Full panel", "Original five"]
PANELS = ["telomere", "other", "all", "original"]
TEXT = [
    "The wider panel has 97 to 99 genes annotated for telomere processes. We excluded the nine genes already examined.",
    "Does the signal extend beyond telomeres? These genes lack a telomere label in the same annotation file.",
    "The main test of the shared rule included up to 8,070 genes. It missed the standard in the second outside study.",
    "Our first model fitted each gene separately. It helped in one main study and hurt in the other. Both ranges cross zero.",
]


def fmt(x):
    return f"{x:+.2f}".replace("-", "−")


def render():
    r = json.loads((ROOT / "shared.json").read_text())["reports"]
    a = json.loads((ROOT / "results.json").read_text())["primary"]["reports"]

    def row(k, m):
        return a[k] if m == "original" else r[k]["scores"][m]

    rows = [
        ("GSE153470", "153470"),
        ("Z1031B", "87411"),
        ("Study A", "59515"),
        ("Study B", "20181"),
        ("Study C", "55374"),
        ("Study A", "59515_late"),
        ("Study B", "20181_late"),
        ("Study C", "55374_late"),
        ("Untreated", "untreated"),
    ]

    def pane(i, m):
        extent = math.ceil(
            max(abs(v) for _, k in rows for v in row(k, m)["refit_interval"])
        )

        def pos(v):
            return 50 * (v / extent + 1)

        s = f'<article><p class="desc">{TEXT[i]}</p>'
        for j, (label, k) in enumerate(rows):
            if j in [0, 2, 5, 8]:
                title = {0: "Main", 2: "Two weeks", 5: "Three months", 8: "Control"}[j]
                s += f'<div class="head"><strong>{title}</strong><div class="axis"><span>−{extent}</span><span style="left:50%">0</span><span>+{extent}%</span></div><strong>Gain</strong></div>'
            d = row(k, m)
            v = d["gain"]
            l, h = d["refit_interval"]
            cl = "neg" if v < 0 else "pos"
            s += f'<div class="row {cl}"><span>{label} <small> {r[k]["n"]}</small></span><div class="rail"><i style="left:{pos(l):.3f}%;right:{100 - pos(h):.3f}%"></i><b style="left:{pos(v):.3f}%"></b></div><output>{fmt(v)}%<small>{fmt(l)} to {fmt(h)}</small></output></div>'
        return s + "</article>"

    cards = '<div class="cards">'
    for name, k in rows[:2]:
        d = row(k, "telomere")
        cards += f"<div>{name}<strong>{d['gain']:.2f}%</strong><small>{r[k]['n']} people · {d['p']} genes</small></div>"
    cards += "</div>"
    nulls = [row(k, "telomere")["wrong_as_good"] for _, k in rows[:2]]
    note = f"Of 99 shuffled maps, {nulls[0]} matched or beat the correct map in GSE153470 and {nulls[1]} in Z1031B on the wider telomere panel. We also tried 999 sets of other genes on the same chromosome arms. In GSE153470, 163 did at least as well as the telomere panel. In Z1031B, none did. So the location signal isn’t unique to telomere biology."
    buttons = "".join(f'<button type="button">{v}</button>' for v in NAMES)
    panels = "".join(pane(i, m) for i, m in enumerate(PANELS))
    values = replay()
    ui = '<div class="blend" role="group" aria-label="Map adjustment">'
    for w in values["153470"]:
        checked = " checked" if w == 1 else ""
        ui += f'<label><input type="radio" name="weight" value="{w}"{checked}><span>{w}×</span></label>'
    ui += '</div><div class="results" aria-live="polite">'
    for name, k in rows[:2]:
        ui += f"<div>{name}"
        for w, g in values[k].items():
            cl = "active" if w == 1 else ""
            ui += f'<b data-w="{w}" class="{cl}" aria-hidden="{str(w != 1).lower()}">{fmt(g)}%</b>'
        ui += "</div>"
    ui += "</div>"
    return (
        (ROOT / "template.html")
        .read_text()
        .replace("@@BUTTONS@@", buttons)
        .replace("@@PANELS@@", panels)
        .replace("@@CARDS@@", cards)
        .replace("@@REPLAY@@", ui)
        .replace("@@NULL@@", note)
    )


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
