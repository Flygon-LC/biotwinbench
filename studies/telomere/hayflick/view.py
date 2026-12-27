"""Render offline three-country Hayflick demo from aggregate JSON archives only."""

import json

from .evaluate import HERE

AXIS_LO = -160.0
AXIS_HI = 100.0
SPAN = AXIS_HI - AXIS_LO


def fmt(v):
    return f"{v:+.1f}%".replace("-", "−")


def pane(items):
    return "".join(
        f'<span data-n="{i}" aria-hidden="{str(i != 0).lower()}">{item}</span>'
        for i, item in enumerate(items)
    )


def coords(row):
    v, lo, hi = row
    if not (lo <= v <= hi) or not (-1000.0 < v < 100.0):
        raise ValueError("Invalid interval order")
    vc = min(max(v, AXIS_LO + 1.0), AXIS_HI - 1.0)
    loc = min(max(lo, AXIS_LO), AXIS_HI - 1.0)
    hic = min(max(hi, loc + 1.0), AXIS_HI)
    return [
        (vc - AXIS_LO) / (SPAN / 100.0),
        (loc - AXIS_LO) / (SPAN / 100.0),
        (hic - loc) / SPAN,
    ]


def render():
    res = json.loads((HERE / "results.json").read_text())
    can = json.loads((HERE / "cancellation.json").read_text())

    usa = res["usa_sturm"]
    kor = res["korea_prospective"]
    two = res["two_country_known_divisions"]
    k_kin = can["korea_audit"]["division_kinematics"]

    states = [
        # 0: Zero-shot Korea · Locked primary (log TL)
        [
            [
                kor["gains"]["repeat_average"],
                *kor["bootstrap"]["intervals"]["repeat_average"],
            ],
            [
                kor["gains"]["sturm_calendar_drift"],
                *kor["bootstrap"]["intervals"]["sturm_calendar_drift"],
            ],
            [
                kor["gains"]["sturm_linear_division"],
                *kor["bootstrap"]["intervals"]["sturm_linear_division"],
            ],
        ],
        # 1: Zero-shot Korea · Kinematics & division law
        [
            [
                k_kin["hayflick_reduction_vs_linear_pct"],
                *k_kin["bootstrap"]["hayflick_vs_linear_interval"],
            ],
            [
                k_kin["age_hayflick_reduction_vs_linear_pct"],
                *k_kin["bootstrap"]["age_hayflick_vs_linear_interval"],
            ],
            [
                two["korea"]["gains"]["repeat_last"],
                *two["korea"]["bootstrap_vs_repeat_last"],
            ],
        ],
        # 2: USA & Czech transfer · Locked primary (log TL)
        [
            [
                usa["gains"]["repeat_average"],
                *usa["bootstrap"]["intervals"]["repeat_average"],
            ],
            [
                usa["gains"]["calendar_drift"],
                *usa["bootstrap"]["intervals"]["calendar_drift"],
            ],
            [
                usa["gains"]["prospective_ridge"],
                *usa["bootstrap"]["intervals"]["prospective_ridge"],
            ],
        ],
        # 3: USA & Czech transfer · Kinematics & division law
        [
            [
                usa["gains"]["linear_gated"],
                *usa["bootstrap"]["intervals"]["linear_gated"],
            ],
            [
                two["korea"]["gains"]["repeat_last"],
                *two["korea"]["bootstrap_vs_repeat_last"],
            ],
            [
                two["czech"]["gains"]["repeat_p2"],
                *two["czech"]["bootstrap_vs_repeat_p2"],
            ],
        ],
    ]

    plot = [[coords(r) for r in st] for st in states]
    source = pane(
        [
            "Korea forecast (failed) · Zero-shot forecast of 32 future Southern-blot kilobase readings across 14 adult Korean chondrocyte donors (PMC4669191).",
            "Post-scoring audit + Gate 3 · Prospective cell-division accuracy (14/14 donors won) and known-division transfer in PMC4669191.",
            "US forecast failed the strict check. Omitting the only telomerase-positive line made the two versions tie.",
            "US forecast and two estimates given later divisions. Only the latter met the criteria. Both external ranges include losses.",
        ]
    )
    notes = pane(
        [
            "The model lost to straight-line growth. It beat the calendar trend in 8 of 14 donors. The rule required 10.",
            "A second ceiling of 45.7 doublings improved division estimates. Its fitted age slope was zero. A slower straight line performed better still.",
            "The US model lowered average error against seven comparisons. The interval against regression includes zero.",
            "Sturm's frozen dimensionless rate (−1.48% / division) cut known-division MSE by 33.7% in Korean chondrocytes (kb) and 31.2% in Czech dental-pulp stem cells (qPCR T/S).",
        ]
    )
    titles = [
        [
            "Korea zero-shot · vs prefix mean (13/14)",
            "Korea future cPDL · Hayflick vs linear (14/14)",
            "USA Sturm holdout · vs prefix mean",
            "USA Sturm holdout · Hayflick ceiling vs linear",
        ],
        [
            "Korea zero-shot · vs Sturm calendar drift",
            "Korea future cPDL · 45.7 ceiling vs linear (14/14)",
            "USA Sturm holdout · vs calendar-day drift",
            "Korea given divisions · vs repeat P3",
        ],
        [
            "Korea zero-shot · vs undecelerated linear",
            "Korea known divisions · frozen rate vs repeat P3",
            "USA Sturm holdout · vs 7-feature ridge",
            "Czech MSC zero-shot · frozen rate vs repeat p2",
        ],
    ]

    charts = ""
    for j in range(3):
        rows = [st[j] for st in states]
        mid, left, length = plot[0][j]
        numbers = pane(
            [
                f'<span class="{"pos" if r[0] >= 0 else "neg"}">{fmt(r[0])}</span>'
                for r in rows
            ]
        )
        bands = pane([f"95% donor bootstrap {fmt(r[1])} to {fmt(r[2])}" for r in rows])
        charts += (
            f'<div class="summary"><b class="stack">{pane(titles[j])}</b>'
            f'<div class="stack read">{numbers}</div></div>'
            f'<div class="plot" aria-hidden="true">'
            f'<i class="track" style="transform:translateX({left}%) scaleX({length})"></i>'
            f'<i class="point" style="transform:translateX({mid}%)"></i></div>'
            f'<div class="stack interval">{bands}</div>'
        )

    return (
        (HERE / "template.html")
        .read_text()
        .replace("%%source%%", source)
        .replace("%%notes%%", notes)
        .replace("%%charts%%", charts)
        .replace("%%plot%%", json.dumps(plot, allow_nan=False))
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
