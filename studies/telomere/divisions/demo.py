"""Offline, aggregate-only event ordering comparison."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def pct(v, n=3):
    return f"{v:+.{n}f}%".replace("-", "−")


def render():
    s = json.loads((HERE / "shift.json").read_text())
    r = json.loads((HERE / "results.json").read_text())
    cards = []
    rows = []
    for k in ("ffs", "os"):
        for i, name in [(1, "GCLLSG"), (0, "DFCI")]:
            size = r[k]["studies"][name]
            label = f"{name} · {k.upper()}"
            data = s[k]
            pairs = [
                ("original", "Full product"),
                ("linear_only", "Group shifts only"),
                ("within", "Personal term only"),
            ]
            limit = max(abs(data[t][j][0]) for t, _ in pairs for j in range(2)) * 1.1
            card = f'<section class="card"><div class="label">{label} / {size["people"]} people · {size["events"]} events</div>'
            for t, title in pairs:
                v = data[t][i][0]
                sign = "pos" if v >= 0 else "neg"
                width = abs(v) / limit * 50
                left = 50 if v >= 0 else 50 - width
                card += f'<div class="row">{title}<b class="{sign}">{pct(v)}</b></div><div class="track"><div class="bar {sign}" style="left:{left:.4f}%;width:{width:.4f}%"></div></div>'
            v, l, h = data["full_vs_linear"][i]
            card += f'<div class="legend"><span>← More error</span><span>Less error →</span></div><small class="note">Adding the personal interaction back changed performance by {pct(v)} relative to group shifts alone. The 95% interval runs from {pct(l, 2)} to {pct(h, 2)}.</small></section>'
            cards.append(card)
            v, l, h = r[k]["changes"]["link vs add"][i]
            rows.append(
                f"<tr><td>{label}</td><td>{pct(v)}</td><td>{pct(l, 2)} to {pct(h, 2)}</td></tr>"
            )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@@CARDS@@", "".join(cards))
        .replace("@@ROWS@@", "".join(rows))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
