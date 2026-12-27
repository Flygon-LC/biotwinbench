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
    metrics, check, change = [
        json.loads((ROOT / (key + ".json")).read_text())
        for key in ("results", "checks", "comet")
    ]
    modes = ["add", "immune", "demo"]
    names = ["27957", "93606"]
    moves = []
    panels = []
    for key, label, caption, color in [
        ("27957", "Death or transplant", "45 people · 15 events", "mint"),
        ("93606", "Death or lung decline", "57 people · 34 events", "gold"),
    ]:
        row = []
        vals = []
        for mode in modes:
            val = metrics[key]["gain"][mode]
            if abs(val) > 14.5:
                raise ValueError("Axis")
            vals.append(fmt(val))
            row.append(
                [
                    f"translateX({50 * val / 30:.5f}%) scaleX({abs(val) / 30:.6f})",
                    f"translateX({100 * val / 30:.5f}%)",
                ]
            )
        moves.append(row)
        panels.append(
            f'<div class="unit"><div class="pair"><div><b>{label}</b><small>{caption}</small></div><div class="switch score" style="color:var(--{color})">{swap(vals)}</div></div><div class="plot"><div class="axis" aria-hidden="true" style="color:var(--{color})"><i class="line" style="transform:{row[0][0]}"></i><i class="point" style="transform:{row[0][1]}"></i></div></div></div>'
        )

    def line(caption, nums):
        return (
            f"<tr><td>{caption}</td>"
            + "".join(f"<td>{fmt(v)}</td>" for v in nums)
            + "</tr>"
        )

    def limits(name):
        return " to ".join(fmt(v) for v in metrics[name]["refit_range"])

    table = "".join(
        line(caption, [metrics[n]["gain"][mode] for n in names])
        for caption, mode in zip(
            ["Separate terms", "Immune + cycling", "Age + sex"], modes, strict=True
        )
    )
    lung = json.loads((ROOT / "lung.json").read_text())
    cities = ["siena", "leuven"]
    summary = (
        line(
            "Blood weights",
            [lung[k]["comparisons"]["clinical"]["gain"] for k in cities],
        )
        + line(
            "Lung weights",
            [check["lung"]["tests"][k]["gains"]["immune_vs_clinical"] for k in cities],
        )
        + line(
            "Six lung markers",
            [check["lung"]["tests"][k]["gains"]["six_vs_clinical"] for k in cities],
        )
    )
    values = {
        "panels": "".join(panels),
        "table": table,
        "data": json.dumps(moves),
        "first": limits(names[0]),
        "second": limits(names[1]),
        "lung": summary,
    }
    for key in ("FVC", "DLCO"):
        values[key.lower()] = fmt(
            change["early_change"][key]["scores"]["link"]["c"] * 100
        )
    layout = (ROOT / "layout.html").read_text()
    for k, v in values.items():
        layout = layout.replace("%%" + k + "%%", v)
    if "%%" in layout:
        raise ValueError("Missing content")
    return layout


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(render())
