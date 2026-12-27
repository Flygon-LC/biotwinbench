"""Rebuild the offline research view from aggregate score files."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fmt(value):
    return f"{value:.1f}%".replace("-", "−")


def swap(vals):
    return "".join(
        f'<span class="{"shown" if i == 0 else ""}" aria-hidden="{str(i != 0).lower()}">{v}</span>'
        for i, v in enumerate(vals)
    )


def render():
    a, b, d = [
        json.loads((ROOT / f"{name}.json").read_text())
        for name in ("replication", "holdout", "direction")
    ]
    keys = ("clinical", "ehr")
    moves = []
    panels = []
    table = []
    for j, (label, caption, color) in enumerate(
        [
            ("126 variants", "Initial fit", "mint"),
            ("119 variants", "New locations", "gold"),
        ]
    ):
        vals = []
        widths = []
        row = []
        for k in keys:
            if j == 0:
                v = a[k]["gain"]["lung"]
                lo, hi = a[k]["paired"]["lung"]
            else:
                score = b[k]["comparisons"]["lung"]
                v = score["gain"]
                lo, hi = score["range"]
            if not (-40 < lo <= hi < 60 and -40 < v < 60):
                raise ValueError("Axis")
            vals.append(fmt(v))
            widths.append(f"{fmt(lo)} to {fmt(hi)}")
            row.append(
                [
                    f"translateX({(lo + hi) / 2 - 10:.5f}%) scaleX({(hi - lo) / 100:.7f})",
                    f"translateX({v - 10:.5f}%)",
                ]
            )
        moves.append(row)
        table.append(vals)
        panels.append(
            f'<div class="unit"><div class="pair"><div><b>{label}</b><small>{caption}</small></div><div class="switch score" style="color:var(--{color})">{swap(vals)}</div></div><div class="plot"><div class="axis" aria-hidden="true" style="color:var(--{color})"><i class="line" style="transform:{row[0][0]}"></i><i class="point" style="transform:{row[0][1]}"></i></div></div><div class="switch interval">{swap(widths)}</div></div>'
        )
    rows = "".join(
        f"<tr><td>{name}</td><td>{table[0][i]}</td><td>{table[1][i]}</td></tr>"
        for i, name in enumerate(["Clinical study", "Health records"])
    )
    signs = "".join(
        f"<tr><td>{title}</td><td>{d['clinical']['correct'][k]}</td><td>{d['ehr']['correct'][k]}</td></tr>"
        for k, title in [
            ("blood", "Blood alone"),
            ("source", "Other lung study"),
            ("joint", "Both together"),
        ]
    )
    return (
        (ROOT / "layout.html")
        .read_text()
        .replace("%%panels%%", "".join(panels))
        .replace("%%table%%", rows)
        .replace("%%signs%%", signs)
        .replace("%%n%%", str(d["clinical"]["n"]))
        .replace("%%data%%", json.dumps(moves))
        .replace(
            "%%verdict%%",
            "Blood alone predicted 53% of the clinical directions correctly. That fell short of the 60% threshold. For both studies, predicting zero at every site gave a smaller average squared error than the combined model on this set.",
        )
    )


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
