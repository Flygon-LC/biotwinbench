"""Build an offline comparison of baseline-only forecasts in the two model families."""

import argparse
import json
from pathlib import Path

from studies.telomere.tissues.demo import row

HERE = Path(__file__).resolve().parent


def rows(data):
    return "".join(row(name, (v["gain"], *v["ci"]), digits=2) for name, v in data)


def section(title, detail, scores):
    return f"""<section><h2>{title}</h2><p>{detail}</p><div class="axis"><span>Higher error</span><span>0</span><span>Lower error</span></div>{rows(scores)}</section>"""


def build():
    w = json.loads((HERE / "results.json").read_text())
    r = json.loads((HERE / "adults.json").read_text())

    def chart(family):
        a = section(
            "Bangladesh",
            f"{w['people']} children · {w['blocks']} held-out blocks across five folds",
            [
                (name, w["tests"][k][family])
                for name, k in [
                    ("Growth → telomere", "growth_to_telo"),
                    ("Telomere → growth", "telo_to_growth"),
                    ("Growth → other growth", "between_growth"),
                ]
            ],
        )
        for key, region in (
            ("development", "Costa Rica outside Nicoya"),
            ("nicoya", "Nicoya"),
        ):
            a += section(
                region,
                f"{r[key]} older adults · "
                + (
                    "five held-out groups"
                    if key == "development"
                    else "regional transfer"
                ),
                [
                    (label, r[family][k][key])
                    for label, k in [
                        ("Body + labs → telomere", "body_to_ts"),
                        ("Telomere → function", "ts_to_function"),
                        ("Blood tests → function", "blood"),
                        ("Grip → function", "grip"),
                        ("Body → function", "function"),
                    ]
                ],
            )
        return a

    style = (
        (HERE.parent / "tissues/template.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@style@", style)
        .replace("@linear@", chart("linear"))
        .replace("@quadratic@", chart("quadratic"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if p.parse_args().check:
        if path.read_text() != build():
            raise SystemExit("Stale forecast demo")
    else:
        path.write_text(build())
