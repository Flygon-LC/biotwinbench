"""Build the self-contained, unranked donor comparison from aggregate results."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def metric(title, record):
    low, high = record["interval"]
    gain = record["gain"]
    if not -60 < low < gain < high < 80:
        raise ValueError("Revise plot range")
    text = f"{gain:+.1f}% [{low:.1f}, {high:.1f}]".replace("-", "−")
    return f"""<div class="metric"><div>{title}<strong>{text}</strong></div><div class="track {"good" if low > 0 else "open"}" aria-hidden="true"><i style="--x:{(low + 60) / 1.4:.3f}%;width:{(high - low) / 1.4:.3f}%"></i><b style="--x:{(gain + 60) / 1.4:.3f}%"></b></div></div>"""


def ledger(rows):
    return (
        '<div class="ledger">'
        + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in rows)
        + "</div>"
    )


def build():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    axis = '<div class="axis"><span>−60%</span><span>0</span><span>+80%</span></div>'
    a = read("overhang")
    r = read("results")
    c = read("calibration")
    s = read("stability")
    assay = axis + "".join(
        metric(t.title() + " · " + f, a[t][f]["person"]["tests"]["fixed"])
        for t in ["blood", "liver"]
        for f in ["linear", "quadratic"]
    )
    recovery = axis + "".join(
        metric(f.title(), r["primary"][f]["tests"]["liver_addition"])
        for f in ["linear", "quadratic"]
    )
    blood = s["blood"]["person"]["rmse"]
    errors = ledger(
        [
            (label, f"{blood[k]:.3f}")
            for k, label in [
                ("age_total", "Regression"),
                ("linear_old", "Fixed link"),
                ("linear", "No link"),
            ]
        ]
    )
    sites = ledger(
        [("Donor fit", f"{100 * c['rules']['common'][0]:.1f}%")]
        + [
            (f"{k} · {v['n']}", f"{100 * v['fraction']:.1f}%")
            for k, v in c["sites"].items()
        ]
    )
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
        .replace("@assay@", assay)
        .replace("@recovery@", recovery)
        .replace("@sites@", sites)
        .replace("@errors@", errors)
        .replace("@floor@", f"{c['bias_floor_cc']:.1f}")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if parser.parse_args().check:
        if path.read_text() != build():
            raise SystemExit("Demo mismatch")
    else:
        path.write_text(build())
