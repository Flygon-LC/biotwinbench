"""Render the family comparisons offline, with no participant-level output."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def metric(title, record):
    low, high = record["range"]
    gain = record["gain"]
    if not -40 < low < gain < high < 40:
        raise ValueError("Revise plot bounds")
    text = f"{gain:+.1f}% [{low:.1f}, {high:.1f}]".replace("-", "−")
    return f"""<div class="metric"><div>{title}<strong>{text}</strong></div><div class="track {"good" if low > 0 else "open"}" aria-hidden="true"><i style="--x:{50 + low * 1.25:.3f}%;width:{(high - low) * 1.25:.3f}%"></i><b style="--x:{50 + gain * 1.25:.3f}%"></b></div></div>"""


def chart(record, traced):
    title = "Mother to daughter" if traced else "Both parents to daughter"
    desc = (
        "Study authors traced which copy the daughter inherited."
        if traced
        else "The study reports arm labels. We average parental measurements across copies."
    )
    verdict = (
        "The matched input passed the signal checks here. The fitted model did not show a clear edge over regressions given the same input."
        if traced
        else "The linear range includes zero. Adding read depth to the quadratic control reversed its result. This family missed the full evidence threshold."
    )
    inputs = record["contrast"]
    numbers = "".join(
        f"<div><span>{label}</span><b>{inputs['rmse'][key]:,.0f}</b></div>"
        for label, key in [
            ("Matched", "linked"),
            ("No link", "absent"),
            ("Swapped", "swapped"),
        ]
    )
    metrics = "".join(
        metric(label, record["tests"][key])
        for label, key in [
            ("Arm + offset", "linked_vs_arm"),
            ("Linear refit", "linear_linked_vs_linear_base"),
            ("Quadratic refit", "quadratic_linked_vs_quadratic_base"),
        ]
    )
    return f"""<section><h2>{title}</h2><p>{record["ends"]} chromosome ends · {record["chromosomes"]} chromosomes · One family</p><p>{desc}</p></section>
<section><h2>What if we swap the two ends?</h2>
<p>Root mean squared error in base pairs for the difference between ends on {inputs["pairs"]} complete chromosomes. Smaller is better.</p>
<div class="ledger">{numbers}</div></section>
<section><h2>Does the link improve predictions?</h2>
<p>Reduction in squared error after adding the matched measurement. We hold out one whole chromosome at a time. Positive favors the link. Bars show 95% resampling ranges across chromosomes within this family.</p>
<div class="axis"><span>−40%</span><span>0</span><span>+40%</span></div>{metrics}
<p>{verdict}</p></section>"""


def build():
    def read(name):
        return json.loads((HERE / name).read_text())

    a = read("results.json")["daughter"]
    b = read("transfer.json")["family"]
    gain = read("specificity.json")["main"]["centered"]["tests"]["linked_vs_zero"][
        "gain"
    ]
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
        .replace("@traced@", chart(a, True))
        .replace("@family@", chart(b, False))
        .replace("@contrast@", f"{gain:.1f}")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if parser.parse_args().check:
        if build() != path.read_text():
            raise SystemExit("Family demo mismatch")
    else:
        path.write_text(build())
