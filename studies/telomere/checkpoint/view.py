"""Generate the self-contained view of the aggregate comparisons."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def panel(desc, extent, rows, foot):
    def pos(x):
        if not -extent <= x <= extent:
            raise ValueError("chart extent")
        return 50 * (1 + x / extent)

    out = [
        f'<article><p class="desc">{desc}</p><div class="head"><strong>Test</strong><div class="axis"><span>−{extent}</span><span style="left:50%">0</span><span>+{extent}</span></div><strong>Gain (%)</strong></div>'
    ]
    for label, n, values in rows:
        g, a, b = values
        kind = " neg" if g < 0 else ""
        out.append(
            f'<div class="row{kind}"><span>{label}<small>{n}</small></span><div class="rail" aria-hidden="true"><i style="left:{pos(a):.4f}%;width:{pos(b) - pos(a):.4f}%"></i><b style="left:{pos(g):.4f}%"></b></div><output>{signed(g)}%<small>{signed(a)} to {signed(b)}</small></output></div>'
        )
    return "".join(out) + f'<p class="note">{foot}</p></article>'


def render():
    r = json.loads((ROOT / "results.json").read_text())
    audit = json.loads((ROOT / "audit.json").read_text())

    def read(name, model="rna"):
        t = r[name]["tests"][model]
        return [t["gain"], *t["interval"]]

    trans = r["transfer"]
    charts = [
        panel(
            "Add hTERT RNA to starting length and five other readings. Nine pairs have ambiguous timing. Removing them changes the direction of the result.",
            45,
            [
                ("Full group", "24 people", read("primary")),
                ("Clear order", "15 people", read("increasing")),
            ],
            f"Paired 95% ranges with predictions fixed. {r['primary']['as_good']} of 199 shuffles did at least as well in the full group.",
        ),
        panel(
            "Does the combination of hTERT RNA and lymphocyte doubling time help beyond their separate contributions? The second comparison lets each signal follow a curve.",
            15,
            [
                ("Linear fit", "19 people", read("growth", "link")),
                ("Curved fit", "19 people", read("growth", "both")),
            ],
            "Paired 95% ranges with predictions fixed. Both linked models lost to a fit using only starting length.",
        ),
        panel(
            "Train on leukemia, then substitute the order of enzyme activity for RNA in lymphoma. The two activity measures put people in the same order.",
            8,
            [
                (label, "6 people", [trans[k]["gain"], *trans[k]["delete"]])
                for label, k in [("Adjusted", "adjusted"), ("Raw", "raw")]
            ],
            "Range after dropping each test person from scoring. The same fitted rule and starting scales are used throughout.",
        ),
        panel(
            "Add a whole RNA profile to the starting Ki-67 stain. This is a separate, locally calibrated test. A second fit lets the starting value follow a curve.",
            20,
            [
                (name, "84 people", audit["stain"]["gain"][k])
                for name, k in [("Linear fit", "linear"), ("Curved fit", "quadratic")]
            ],
            "Paired 95% ranges after resampling both studies and refitting. The RNA score uses 10,572 genes. A gain here would not isolate telomere biology.",
        ),
    ]
    html = (ROOT / "template.html").read_text()
    for k, v in {
        "loss": f"{-read('primary')[0]:.1f}",
        "panels": "".join(charts),
        "shuffle": str(trans["adjusted"]["as_good"]),
        "stain": signed(
            -100
            * (
                audit["stain"]["rank_loss"]["forced"]
                / audit["stain"]["rank_loss"]["all"]
                - 1
            )
        ),
        "rna": signed(-100 * (audit["rna"]["forced"] / audit["rna"]["all"] - 1)),
    }.items():
        html = html.replace("@" + k + "@", v)
    return html


if __name__ == "__main__":
    dest = ROOT / "demo.html"
    if sys.argv[1:] == ["--write"]:
        dest.write_text(render())
    elif dest.read_text() != render():
        raise ValueError("demo changed")
    print("Demo checked")
