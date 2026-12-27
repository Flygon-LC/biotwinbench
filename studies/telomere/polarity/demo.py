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


def render(results, external):
    keys = ("combined", "joint_zero")
    names = ("initial", "fresh", "screen")
    limit = 10
    for name in names:
        for target in keys:
            score = results[name]["adeno"][target]
            while max(abs(x) for x in [score["gain"], *score["range"]]) > limit * 0.96:
                limit += 10
    moves = []
    panels = []
    rows = []
    for name, caption, color in zip(
        names,
        ("First set", "New locations", "Weaker signals"),
        ("mint", "gold", "gold"),
        strict=True,
    ):
        result = results[name]
        label = f"{result['n']} variants"
        vals = []
        widths = []
        row = []
        for k in keys:
            score = result["adeno"][k]
            v = score["gain"]
            lo, hi = score["range"]
            vals.append(fmt(v))
            widths.append(f"{fmt(lo)} to {fmt(hi)}")
            row.append(
                [
                    f"translateX({25 * (lo + hi) / limit:.5f}%) scaleX({(hi - lo) / (2 * limit):.7f})",
                    f"translateX({50 * v / limit:.5f}%)",
                ]
            )
        moves.append(row)
        rows.append(
            f"<tr><td>{result['n']}</td><td>{vals[0]}</td><td>{fmt(result['squamous']['combined']['gain'])}</td><td>{fmt(result['fibrosis']['combined']['gain'])}</td></tr>"
        )
        panels.append(
            f'<div class="unit"><div class="pair"><div><b>{label}</b><small>{caption}</small></div><div class="switch score" style="color:var(--{color})">{swap(vals)}</div></div><div class="plot"><div class="axis" aria-hidden="true" style="color:var(--{color})"><i class="line" style="transform:{row[0][0]}"></i><i class="point" style="transform:{row[0][1]}"></i></div></div><div class="switch interval">{swap(widths)}</div></div>'
        )
    values = {
        "panels": "".join(panels),
        "table": "".join(rows),
        "data": json.dumps(moves),
        "limit": str(limit),
        "half": str(limit // 2),
        "result": "On both new sets, the combined forecast beat the lung-only model. Predicting zero was more accurate than either. The results did not meet the study criteria.",
        "external": "".join(
            f"<tr><td>{r['n']}</td><td>{fmt(r['lung']['gain'])}</td><td>{fmt(r['copy']['gain'])}</td><td>{fmt(r['zero']['gain'])}</td></tr>"
            for r in (external[name] for name in names)
        ),
    }
    layout = (ROOT / "layout.html").read_text()
    for key, v in values.items():
        layout = layout.replace("%%" + key + "%%", v)
    return layout


if __name__ == "__main__":
    (ROOT / "demo.html").write_text(
        render(
            json.loads((ROOT / "results.json").read_text()),
            json.loads((ROOT / "external.json").read_text()),
        )
    )
