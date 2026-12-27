"""Two-study comparison using aggregate measurements."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def lines(rows):
    out = []
    for title, value, kind in rows:
        if not 0 < value < 1:
            raise ValueError("Revise scale")
        sign = "≥ " if kind == "bound" else ""
        out.append(
            f'<div class="line {kind}"><span>{title}</span><b>{sign}{value:.3f}</b><i style="--n:{value * 100:.3f}%" aria-hidden="true"></i></div>'
        )
    return "".join(out)


def build():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    a, b, c, d = map(read, ["early", "results", "ages", "bounds"])
    post = read("contraction")
    sb = a["SB"]
    # Truncate lower bounds toward zero.
    floor = lambda x: int(1000 * x) / 1000
    onset = lines(
        [
            ("Donor regression", sb["fits"]["donor"]["rmse"], ""),
            ("Fixed subtraction", sb["rmse"], "link"),
            (
                "Nonincreasing donor age curve",
                floor(d["donor"]["tolerance_px"]["12"]["rmse_floor"]),
                "bound",
            ),
            ("Both ages, linear", floor(c["SB"]["rmse_floor"]), "bound"),
            ("Donor age, linear", sb["fits"]["donor_age"]["rmse"], ""),
            ("Copy donor reading", sb["same"], ""),
        ]
    )
    late = lines(
        [
            (
                name,
                b["full"]["lymphocytes"]["rmse"][key],
                "link" if key == "displacement" else "",
            )
            for name, key in [
                ("All donor readings", "all"),
                ("Donor regression", "regression"),
                ("Age controls, linear", "age"),
                ("Fixed subtraction", "displacement"),
                ("Copy donor reading", "same"),
                ("Similar-aged donor", "neighbor"),
            ]
        ]
    )
    extra = lines(
        [
            ("Line fitted to 370 pairs", post["expanded"]["best_line"], ""),
            ("Adjustment from 75 pairs", post["expanded"]["adjusted"], "link"),
            ("Best constant correction", post["expanded"]["best_constant"], ""),
            ("Fixed subtraction", a["expanded"]["rmse"], ""),
        ]
    )
    values = {
        "adj_late": post["late"]["rmse"]["adjusted"],
        "tesla": a["TeSLA"]["rmse"],
        "te_age": a["TeSLA"]["fits"]["donor_age"]["rmse"],
        "larger": a["expanded"]["rmse"],
        "carry": a["expanded"]["same"],
        "gap": b["mean_gap"][0],
    }
    style = (
        (HERE.parent / "tissues/template.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    html = (
        (HERE / "layout.html")
        .read_text()
        .replace("@style@", style)
        .replace("@early@", onset)
        .replace("@adjusted@", extra)
        .replace("@late@", late)
    )
    for name, value in values.items():
        html = html.replace("@" + name + "@", f"{value:.3f}")
    return html


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    out = HERE / "demo.html"
    if p.parse_args().check:
        if out.read_text() != build():
            raise SystemExit("Donor demo mismatch")
    else:
        out.write_text(build())
