"""Build an offline result card with four interchangeable predictors."""

import json
import sys

import numpy as np

from .robust import diff
from .sources import HERE


def section(arms, direction, score, desc):
    cells = []
    for arm, sign, credit in zip(arms, direction, score, strict=True):
        pred = "p" if sign > 0 else "q" if sign < 0 else "–"
        tag, label, icon = {
            1.0: ("", "right", "✓"),
            0.5: ("draw", "tied", "–"),
            0.0: ("miss", "wrong", "×"),
        }[credit]
        cells.append(
            f'<span class="tile {tag}" role="img" aria-label="Chromosome {arm}, {pred}, {label}">{arm}<b>{pred}</b><i>{icon}</i></span>'
        )
    return f'<article><div class="score"><strong>{sum(score):g}<small> / 17</small></strong><p>{desc}</p></div><div class="matrix">{"".join(cells)}</div></article>'


def render():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    d = read("profiles")
    r = read("results")["primary"]
    votes = read("robust")["order"]["Zou"]["votes"]
    arms = [a[:-1] for a in d["arms"][::2]]
    x, l, s, y = [np.asarray(d[k]) for k in ("controls", "length", "signal", "zou")]
    from biotwinbench.simulators.telomere_damage import fit

    panels = [
        (
            "shorter",
            -l[0],
            "Choose the shorter BJ telomere. The two studies measured the same cell strain in different laboratories.",
        ),
        (
            "other",
            -l[1],
            "Keep the BJ outcome and choose the shorter telomere from MRC5 cells. Two pairs have equal plotted heights.",
        ),
        (
            "control",
            fit(x, np.log1p(y[0]), x)[0],
            "Fit a regression on the other 16 chromosomes using arm side, size, pooled telomere length and copying time.",
        ),
        (
            "later",
            x[:, 4],
            "Choose the end that tends to copy later, using two published timing maps. Timing says little about copying errors.",
        ),
    ]
    rows = []
    for i, name in enumerate(arms):

        def pair(v, i=i):
            return " / ".join(f"{q:.1f}" for q in v[i * 2 : i * 2 + 2])

        rows.append(
            f'<tr><th scope="row">{name}</th><td>{pair(l[0] / 14.1)}</td><td>{pair(y[0])}</td><td>{pair(s[0] / 12.8)}</td></tr>'
        )
    html = (HERE / "template.html").read_text()
    html = html.replace(
        "@panels@",
        "".join(section(arms, diff(v), votes[k], desc) for k, v, desc in panels),
    ).replace("@table@", "".join(rows))
    for k, n in [("bj", "BJ"), ("mrc", "MRC5")]:
        info = r[n]["comparisons"]["linked"]
        html = html.replace("@" + k + "@", f"{abs(info['gain']):.1f}")
        html = html.replace(
            "@" + k + "range@",
            " to ".join(f"{q:+.1f}%".replace("-", "−") for q in info["paired"]),
        )
    return html


if __name__ == "__main__":
    path = HERE / "demo.html"
    if sys.argv[1:] == ["--write"]:
        path.write_text(render())
    if path.read_text() != render():
        raise ValueError("demo changed")
    print("Demo verified")
