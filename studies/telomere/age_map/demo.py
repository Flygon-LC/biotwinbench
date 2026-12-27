"""Render the local, script-free telomere age comparison."""

import argparse
import json
from pathlib import Path

from studies.telomere.endmap.demo import tabs

HERE = Path(__file__).parent


def read(key):
    return json.loads((HERE / (key + ".json")).read_text())


def scatter(data, col):
    shapes = ""
    for v in (5, 10, 15, 20, 25, 30):
        x, y = 37 + 9 * v, 300 - 9 * v
        shapes += f'<path d="M37 {y}H325M{x} 12V300"/><text x="28" y="{y + 4}" text-anchor="end">{v}</text><text x="{x}" y="317" text-anchor="middle">{v}</text>'
    shapes += '<path class="zero" d="M37 300L325 12"/><text x="181" y="341" text-anchor="middle">Predicted · bp per year</text><text transform="translate(10 156) rotate(-90)" text-anchor="middle">Observed · bp per year</text>'
    for arm, row in data.items():
        a, b = row[0], row[col]
        x, y = 37 + 9 * b, 300 - 9 * a
        mark = "mark" if arm == "3q" else ""
        shapes += f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.9" class="{mark}"><title>{arm} · predicted {b:.1f}, observed {a:.1f}</title></circle>'
        if mark:
            shapes += f'<text class="label" x="{x + 10:.2f}" y="{y + 5:.2f}">3q</text>'
    return f'<svg viewBox="0 0 337 352" role="img" aria-label="39 predicted and observed age slopes. At 3q the prediction is {data["3q"][col]:.1f} versus {data["3q"][0]:.1f} observed.">{shapes}</svg>'


def signed(v):
    return f"{v:+.1f}%".replace("-", "−")


def render():
    a = read("results")["primary"]
    p = read("pairs")["plot"]
    f = read("stress")
    inputs, labels, css = tabs(
        "predictor",
        {
            "raw": "Child lengths",
            "scaled": "Anatomy",
            "refit": "Free regression",
            "cap": "Average",
        },
        ".pages",
    )
    ii, ll, cc = tabs(
        "test", {"repeat": "Adult slopes", "regression": "Family gap"}, ".bars"
    )
    pages = ""
    for j, (key, name, label, msg) in enumerate(
        [
            (
                "raw",
                "fractional",
                "Child lengths × one scale",
                "One scale learned from the other chromosomes cuts squared error by 33.7% versus anatomy. At 3q it predicts 19.0, over three times the measured 6.0.",
            ),
            (
                "scaled",
                "anatomy2",
                "Chromosome anatomy",
                "A quadratic fit uses chromosome size, arm size and which end we’re looking at. It barely beats the average.",
            ),
            (
                "refit",
                "line",
                "Child lengths × free slope + offset",
                "The same telomere measurements go into a straight line with two fitted parameters. Its error nearly matches the one-scale model.",
            ),
            (
                "cap",
                "mean",
                "All other chromosomes",
                "Predict the average of the remaining ends every time. The small horizontal spread reflects which chromosome we left out.",
            ),
        ],
        1,
    ):
        pages += f'<div class="view {key}">{scatter(p, j)}<aside><small>{label}</small><div class="number">{a["rmse"][name]:.2f}</div><p>Root mean squared error<br>Base pairs per year · lower is better</p><p class="note">{msg}</p></aside></div>'
    bars = ""
    for key, v, body in [
        (
            "repeat",
            f["other_targets"]["age"],
            "Use lengths in children to estimate how much shorter each end is per year of age in a separate adult sample.",
        ),
        (
            "regression",
            f["reverse"]["difference"]["aou"],
            "Use adult age slopes to estimate the gap between children and parents. The rule loses to the average. Generations differ in more than age.",
        ),
    ]:
        lo, hi = v["range"]
        bars += f'<div class="barpage {key}"><small>Squared error saved vs average</small><strong>{signed(v["gain"])}</strong><small>95% range {signed(lo)} to {signed(hi)}</small><p>{body}</p></div>'
    start = (
        (HERE.parent / "endmap/layout.html")
        .read_text()
        .split("<main>")[0]
        .replace("Where the telomere map breaks", "Telomeres across ages")
    )
    extra = """.later{margin:26px 0;padding-bottom:10px;border-bottom:1px solid #aab8b0}.barpage strong{font:46px Georgia,serif;letter-spacing:-.04em;color:#166350}.regression strong{color:#984326}text{font-size:13px}.view svg{max-width:360px}.barpage{align-content:start}"""
    return (
        start.replace("%%css%%", css + cc + extra)
        + f"""<main>
<h1>Which ends vary most with age?</h1>
<p class="intro">We used telomere lengths in children to predict how strongly the same chromosome ends vary with age in a separate study of adults. Try four predictions for the same 39 ends.</p>
<section aria-label="Choose a prediction">{inputs}<div class="tabs">{labels}</div><div class="pages">{pages}</div></section>
<p class="read">Each dot represents one chromosome end. The diagonal marks a perfect prediction. Higher values mean shorter telomeres at older ages. Both ends of each test chromosome stay out of the fit.</p>
<section class="detail" aria-label="Change direction"><div><h2>Does it work in reverse?</h2><p>The second study compares children with their parents. This is a different test. Both comparisons use age differences between people.</p></div><div>{ii}<div class="tabs">{ll}</div><div class="bars">{bars}</div></div></section>
<section class="later"><h2>What about real time?</h2>
<p>In a separate human cell study, the first four measurements had to predict the last two. A uniform decline gave a root mean squared error of 744.3 base pairs. Scaling by child lengths gave 743.5 and scaling by adult age slopes gave 744.0. Neither clearly helped.</p>
<p>These were cultured cells. We still need repeated measurements from adults.</p></section>
<footer><p><b>How much does the rule add?</b> It saved 1.1% in squared error versus a free regression on the same lengths. The 95% range runs from a 17.7% loss to a 20.0% gain. The measurements helped more clearly than the choice of equation.</p>
<p>Ranges resample chromosomes with predictions fixed. They omit uncertainty across people. We excluded repeated unadjusted values from the public workbook and used its adjusted age estimates.</p>
<a href="README.md">Methods and limits</a> · <a href="audit.json">Workbook audit</a> · <a href="pairs.json">Plot data</a> · <a href="https://doi.org/10.1038/s41467-026-71172-x">Adult study</a> · <a href="https://doi.org/10.1038/s41467-026-78944-5">Family study</a></footer>
</main></body></html>
"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "demo.html"
    if parser.parse_args().check:
        if path.read_text() != render():
            raise SystemExit("Age demo changed")
        print("Age demo matches.")
    else:
        path.write_text(render())
