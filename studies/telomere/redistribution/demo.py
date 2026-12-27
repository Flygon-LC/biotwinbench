"""Self-contained interactive summary, including the unfavorable comparisons."""

import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).parent


def render():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    cert = read("certificate")
    raw = read("calibration")["raw"]["to_blot"]
    trade = read("tradeoff")
    tests = read("results")
    n = raw["opposite"]
    signals = "".join("<i></i>" for _ in range(20 - n)) + "".join(
        '<i class="flip"></i>' for _ in range(n)
    )
    buttons = []
    cases = []
    for i, (button, k, lbl, note) in enumerate(
        [
            (
                "One curve",
                "to_blot",
                "qPCR to Southern blot",
                "Convert every qPCR reading with the same curve at both visits. No curve that preserves order can do better on these recorded values.",
            ),
            (
                "Add offset",
                "to_blot",
                "Allow a shared change",
                "Add one number to everyone’s predicted change. This lets the model adjust for a systematic difference between visits, even if both qPCR readings are identical.",
            ),
            (
                "Reverse",
                "to_qpcr",
                "Southern blot to qPCR",
                "Reverse the task and use one fixed curve again. The target and its variability change too. This does not tell us which assay is right.",
            ),
        ]
    ):
        ratio = Fraction(
            cert[k]["offset"]["ratio"] if i == 1 else trade[k]["exact_bound"]
        )
        pct = 100 * (1 - float(ratio))
        buttons.append(
            f'<button type="button" aria-controls="case{i}">{button}</button>'
        )
        cases.append(f"""<article class="case" id="case{i}">
<div class="figrow"><h3>{lbl}</h3><b>{pct:.2f}%</b></div>
<div class="bar" aria-hidden="true"><span style="width:{pct}%"></span></div>
<div class="scale"><span>Reduction in error</span><span>{100 - pct:.2f}% remains</span></div>
<p>{note}</p></article>""")
    ann = tests["annual"]
    tail = tests["45"]["results"]
    bars = []
    for title, val in [
        ("Age model", tail["60"]["transport"]["below_3"]),
        ("Given average loss", tail["given"]["transport"]["below_3"]),
        ("Observed", ann["observed_3"]),
    ]:
        bars.append(
            f'<div class="sample"><span>{title}</span><div class="bar"><span style="width:{val * 25}%"></span></div><strong>+{val:.2f}</strong></div>'
        )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@@COUNT@@", str(n))
        .replace("@@SIGNS@@", signals)
        .replace("@@BUTTONS@@", "".join(buttons))
        .replace("@@CASES@@", "".join(cases))
        .replace("@@CHANGE@@", "".join(bars))
        .replace("@@R@@", " and ".join(f"{x:.2f}" for x in raw["level_r"]))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
