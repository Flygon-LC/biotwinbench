"""Render the self-contained copy and depth comparison."""

import json
import sys

from .evaluate import HERE


def panel(big, info, items, footer, chance=True):
    limit = 100 if chance else 25
    bars = ""
    for label, v in items:
        value = f"{v:.1f}%" if chance else f"{v:.2f}"
        bars += f'<div class="row"><div class="metric"><span>{label}</span><b>{value}</b></div><div class="rail"><i style="width:{100 * v / limit:.3f}%"></i></div></div>'
    return f'<article><div class="score"><strong>{big}</strong><p>{info}</p></div><div class="plot {"chance" if chance else ""}">{bars}</div><p class="output">{footer}</p></article>'


def render():
    s = (HERE / "template.html").read_text()
    a = json.loads((HERE / "audit.json").read_text())
    main = json.loads((HERE / "results.json").read_text())["copies"]["main"]
    pages = []
    for name in ("test", "reference"):
        data = a["directions"][name]["split"]["all"]
        d = data["directions"]
        items = [
            (title, d[k][0])
            for title, k in [
                ("Simulated direction", "upper"),
                ("Observed short fraction", "empirical"),
                ("Mean span", "mean"),
            ]
        ]
        if name == "test":
            v, lo, hi = d["upper"]
            pages.append(
                panel(
                    f"{v:.1f}%",
                    f"Agreement on which copy had more short readings. We compared {data['pairs']} ends across {data['samples']} test samples. The 95% range was {lo:.1f}–{hi:.1f}%.",
                    items,
                    "The mark shows chance at 50%. Counting short readings directly worked about as well as simulating them.",
                )
            )
        else:
            total = data["pairs"]
            pages.append(
                panel(
                    f"{round(total * d['upper'][0] / 100)} / {total}",
                    "The same rule nearly always picked the right copy when we compared two publications on HG002, a single reference genome.",
                    items,
                    "Every comparison here comes from one genome. The mark shows chance at 50%. Try equal depth to see how much read counts matter.",
                )
            )
    d = a["depth"]
    pages.append(
        panel(
            "5 reads",
            "We limited each copy on each instrument to five readings and repeated the draw 1,000 times. These bars show average agreement.",
            [
                ("One reference genome", d["reference"][0]),
                ("21 test samples", d["test"][0]),
            ],
            "Both scores fell. The remaining gap could reflect the assays or the samples. The mark shows chance at 50%.",
        )
    )
    scores = main["scores"]
    pages.append(
        panel(
            f"{scores['linked']['rmse_pp']:.2f}",
            "Error in the predicted gap between copies, in percentage points. Smaller values are better. This test scores the size of the gap as well as its direction.",
            [
                (title, scores[k]["rmse_pp"])
                for title, k in [
                    ("Assembly and read statistics", "assembly"),
                    ("Add measured distribution", "pooled"),
                    ("Also add simulation", "linked"),
                ]
            ],
            "Root mean squared error on a 0 to 25 point scale. The fits chose different penalties on the development samples.",
            False,
        )
    )
    s = s.replace("@panels@", "".join(pages))
    for k in ("assembly", "pooled"):
        v, lo, hi = a["refits"]["paired"][k]
        s = s.replace(f"@{k}@", f"{abs(v):.1f}%").replace(
            f"@{k}_range@", f"{lo:+.1f}% to {hi:+.1f}%".replace("-", "−")
        )
    return s


if __name__ == "__main__":
    path = HERE / "demo.html"
    html = render()
    if "--write" in sys.argv:
        path.write_text(html)
    if path.read_text() != html:
        raise ValueError("Render mismatch")
