"""Render an offline aggregate demo with a readable no-script default."""

import json

from .evaluate import HERE


def state(i, content):
    return f'<div data-state="{i}" aria-hidden="{str(i != 0).lower()}">{content}</div>'


def render():
    pool = json.loads((HERE / "pool.json").read_text())
    cross = json.loads((HERE / "cross.json").read_text())["identity"]
    single = json.loads((HERE / "repeat.json").read_text())["seeds"][0]
    full, drop = (
        [pool[site][k]["identity"] for site in ["us", "italy"]]
        for k in ["gain", "reduced"]
    )
    vals = []
    for u, v in [(full, drop), (single["original"], single["dropped"])]:
        vals.extend([u, [v[0], u[1]], v])
    if any(not -10 < x < 30 for r in vals for x in r):
        raise ValueError("Change the plot scale")
    notes = [
        "All 55 US and 189 Italian participants contribute. Each person is tested in one direction and used for training in the other.",
        "Remove one person from US scoring. The Italian score stays the same because that person still helps train the model.",
        "Also remove that person from US training. Refit the model and check the new Italian score.",
    ]
    text = "".join(state(i, notes[i % 3]) for i in range(6))
    charts = ""
    for j, title in enumerate(["Italy → US test", "US → Italy test"]):
        nums = ""
        for i, v in enumerate(vals):
            sign = "plus" if v[j] >= 0 else "minus"
            fmt = f"{v[j]:+.1f}%".replace("-", "−")
            nums += state(i, f'<strong class="{sign}">{fmt}</strong>')
        charts += f'<div class="chart"><div class="row"><b>{title}</b><div class="numbers">{nums}</div></div><div class="track" aria-hidden="true"><i style="transform:scaleX({full[j] / 30})"></i><i style="transform:scaleX(0)"></i></div></div>'
    return (
        (HERE / "template.html")
        .read_text()
        .replace("%%pairs%%", f"{cross['pair_both']['count']:,}")
        .replace("%%fixed%%", str(cross["pair_test"]["negative"]))
        .replace("%%refit%%", str(cross["pair_both"]["negative"]))
        .replace("%%notes%%", text)
        .replace("%%charts%%", charts)
        .replace("%%values%%", json.dumps(vals, allow_nan=False))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
