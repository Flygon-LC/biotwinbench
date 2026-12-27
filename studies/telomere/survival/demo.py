"""Build an offline comparison from aggregate forecasts."""

import argparse
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
ROWS = [
    ("blood_flex", "Blood counts"),
    ("chemistry_flex", "Chemistry"),
    ("flex", "Both panels"),
    ("interaction", "Both + interactions"),
]


def panel(rows):
    def score(key):
        return mean(mean(d["models"][key]["brier"]) for d in rows)

    base = score("background")
    html = []
    for k, title in ROWS:
        value = score(k)
        change = 100 * (1 - value / base)
        if not 0 < change < 12:
            raise ValueError("Check display bounds")
        html.append(
            f'<div class="row {k}"><b>{title}</b><strong>{change:.2f}%</strong><div class="track"><i style="width:{change / 12 * 100:.3f}%"></i></div><span>{value:.5f}</span></div>'
        )
    total = sum(x["n"] for x in rows)
    actual = mean(x["observed"][1] for x in rows)
    predicted = mean(x["models"]["flex"]["predicted"][1] for x in rows)
    return f"""<section class="view"><div class="top">{total:,} people · Background error {base:.5f}</div>
    {"".join(html)}
    <div class="axis"><span>0%</span><span>6%</span><span>12%</span></div>
    <div class="warning"><b>Ten-year mortality</b><span>Both panels predicted <strong>{predicted:.1%}</strong>. The observed rate was <strong>{actual:.1%}</strong>.</span></div></section>"""


def render():
    early = json.loads((HERE / "results.json").read_text())
    later = json.loads((HERE / "later.json").read_text())
    cycles = later["cycles"]
    pages = [panel(cycles), *[panel([d]) for d in cycles]]
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@PAGES@", "".join(pages))
        .replace("@ROUTINE@", f"{early['forward']['flex']['average']:.5f}")
        .replace("@LINKED@", f"{early['forward']['linked']['average']:.5f}")
        .replace("@WORSE@", str(early["shuffles"]["telomere"]["worse"]))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    output = HERE / "demo.html"
    if p.parse_args().check:
        if render() != output.read_text():
            raise SystemExit("Rebuild survival explorer")
        print("Survival explorer matched.")
    else:
        output.write_text(render())
