"""Generate a small offline experiment with no sample rows."""

import json

from .sources import HERE

ROUTES = [
    ("spain_uk", "Spain", "UK"),
    ("uk_spain", "UK", "Spain"),
    ("spain_germany", "Spain", "Germany"),
    ("uk_germany", "UK", "Germany"),
]


def percent(x):
    return f"{x:+.1f}".replace("-", "−") + "%"


def card(t, v, o, source, destination):
    effect, lo, hi = v["gain"]["raw"]
    x = v["curve"]

    def line(label, num, color=""):
        return f'<div><div class="metric"><span>{label}</span><b>{num:.3f}</b></div><div class="rail" aria-hidden="true"><i style="width:{num * 100:.3f}%" class="{color}"></i></div></div>'

    chart = (
        line("Shared measurements", x["raw"][10], "neutral")
        + line("Add SBS9", x["rawSignal"][10])
        + line("Hindsight fit without SBS9", o["fits"]["quadratic"]["mse"], "oracle")
    )
    disease = "lymphoma" if destination == "Germany" else "leukemia"
    return f"""<article><div class="score"><strong>{effect:.1f}%</strong><p>less squared error with SBS9 after calibration. Training used {t["train"]} samples from {"the UK" if source == "UK" else source}. Each split tested {t["n"] - 10} {disease} samples from {"the UK" if destination == "UK" else destination}.</p></div>
    <div class="plot">{chart}</div><p class="output">95% resampling range for the reduction <b>{percent(lo)} to {percent(hi)}</b>. The hindsight model saw every answer and could fit curves and interactions.</p></article>"""


def render():
    def data(k):
        return json.loads((HERE / (k + ".json")).read_text())["tests"]

    main, extra, best = map(data, ["results", "offset", "ceiling"])
    items = []
    curves = []
    for k, a, b in ROUTES:
        items.append(card(main[k], extra[k], best[k], a, b))
        curves.append(extra[k]["curve"]["rawSignal"])
    return (
        (HERE / "template.html")
        .read_text()
        .replace("@panels@", "".join(items))
        .replace("@curve@", json.dumps(curves))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
