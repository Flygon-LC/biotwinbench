"""Render offline three-lab gate demo from aggregate JSON archives only."""

import json

from .evaluate import HERE

AXIS_LO = -210.0
AXIS_HI = 90.0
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
    dec = json.loads((HERE / "deceleration.json").read_text())

    # 6 states: 3 readouts (DNAmTL primary, log_ts, pcdnamtl) x 2 modes (Prospective, Known divisions)
    s_dna = res["sturm"]["dnamtl"]
    g268 = res["gse268145"]
    g227 = res["gse227160"]
    d_dna = dec["assays"]["dnamtl"]
    d_ts = dec["assays"]["log_ts"]
    d_pc = dec["assays"]["pcdnamtl"]

    states = [
        # 0: 140-CpG DNAmTL · Locked primary across 3 labs
        [
            [
                s_dna["gains"]["repeat_average"],
                *s_dna["bootstrap"]["intervals"]["repeat_average"],
            ],
            [
                g268["gains"]["repeat_average"],
                *g268["bootstrap_intervals"]["repeat_average"],
            ],
            [
                g227["gains"]["generic_senescence"],
                *g227["bootstrap_intervals"]["generic_senescence"],
            ],
        ],
        # 1: 140-CpG DNAmTL · Known divisions in Sturm
        [
            [
                d_dna["step_traj_gains"]["repeat_average"],
                *d_dna["step_bootstrap"]["traj_intervals"]["repeat_average"],
            ],
            [
                d_dna["step_traj_gains"]["passage_drift"],
                *d_dna["step_bootstrap"]["traj_intervals"]["passage_drift"],
            ],
            [
                d_dna["step_traj_gains"]["statistical_ridge"],
                *d_dna["step_bootstrap"]["traj_intervals"]["statistical_ridge"],
            ],
        ],
        # 2: Physical T/S · Prospective Hayflick (no future passages)
        [
            [
                d_ts["prospective_traj_gains"]["repeat_average"],
                *d_ts["prospective_bootstrap"]["traj_intervals"]["repeat_average"],
            ],
            [
                d_ts["prospective_traj_gains"]["calendar_drift"],
                *d_ts["prospective_bootstrap"]["traj_intervals"]["calendar_drift"],
            ],
            [
                d_ts["prospective_traj_gains"]["prospective_ridge"],
                *d_ts["prospective_bootstrap"]["traj_intervals"]["prospective_ridge"],
            ],
        ],
        # 3: Physical T/S · Known divisions vs step-informed controls
        [
            [
                d_ts["step_traj_gains"]["repeat_average"],
                *d_ts["step_bootstrap"]["traj_intervals"]["repeat_average"],
            ],
            [
                d_ts["step_traj_gains"]["passage_drift"],
                *d_ts["step_bootstrap"]["traj_intervals"]["passage_drift"],
            ],
            [
                d_ts["step_traj_gains"]["statistical_ridge"],
                *d_ts["step_bootstrap"]["traj_intervals"]["statistical_ridge"],
            ],
        ],
        # 4: PCDNAmTL · Prospective Hayflick (no future passages)
        [
            [
                d_pc["prospective_traj_gains"]["repeat_average"],
                *d_pc["prospective_bootstrap"]["traj_intervals"]["repeat_average"],
            ],
            [
                d_pc["prospective_traj_gains"]["calendar_drift"],
                *d_pc["prospective_bootstrap"]["traj_intervals"]["calendar_drift"],
            ],
            [
                d_pc["prospective_traj_gains"]["prospective_ridge"],
                *d_pc["prospective_bootstrap"]["traj_intervals"]["prospective_ridge"],
            ],
        ],
        # 5: PCDNAmTL · Known divisions vs step-informed controls
        [
            [
                d_pc["step_traj_gains"]["repeat_average"],
                *d_pc["step_bootstrap"]["traj_intervals"]["repeat_average"],
            ],
            [
                d_pc["step_traj_gains"]["passage_drift"],
                *d_pc["step_bootstrap"]["traj_intervals"]["passage_drift"],
            ],
            [
                d_pc["step_traj_gains"]["statistical_ridge"],
                *d_pc["step_bootstrap"]["traj_intervals"]["statistical_ridge"],
            ],
        ],
    ]

    plot = [[coords(r) for r in st] for st in states]
    source = pane(
        [
            "Locked primary test · 140-CpG DNAmTL across Sturm donor holdouts and zero-shot EPIC transfers to GSE268145 and GSE227160.",
            "Post-scoring check · 140-CpG DNAmTL in Sturm even when true elapsed divisions D_k − D_2 are supplied.",
            "Post-scoring check · Physical qPCR log(T/S) forecast from visit-2 prefix and target day only, with Hayflick division deceleration.",
            "Post-scoring check · Physical qPCR log(T/S) 1-parameter gated division law when actual elapsed divisions D_k − D_2 are observed.",
            "Post-scoring check · Principal-component PCDNAmTL forecast from visit-2 prefix and target day only, with Hayflick deceleration.",
            "Post-scoring check · Principal-component PCDNAmTL 1-parameter gated division law when actual elapsed divisions D_k − D_2 are observed.",
        ]
    )
    notes = pane(
        [
            "Primary failure · 140-CpG DNAmTL failed in all three cohorts. In GSE268145 it rose +0.015 kb/doubling in primary cells (true hTERT gate ranked 6th of 6).",
            "Even knowing exact cell divisions, 140-CpG DNAmTL lost to repeating the prefix average and to 6-feature ridge in Sturm because 34 of 57 dividing trajectories barely declined or rose.",
            "Calendar-prospective physical T/S · Hayflick saturation prevents over-projecting young division rates across long horizons without reading future Passage_k.",
            "Known-division physical T/S · Knowing elapsed divisions + TERT gate cut trajectory MSE to 0.0631, beating passage drift (0.0912) and 6-feature ridge (0.0988).",
            "Calendar-prospective PCDNAmTL · Denoised Principal-Component DNAmTL declined in 56 of 57 dividing primary trajectories while sparing contact-inhibited cultures.",
            "Known-division PCDNAmTL · The 1-parameter gated division counter reached trajectory MSE 0.00433, beating passage drift (0.00934) and 6-feature ridge (0.00662).",
        ]
    )
    titles = [
        [
            "Sturm donor holdout · vs prefix mean",
            "Sturm DNAmTL · vs prefix mean",
            "Physical T/S · vs prefix mean",
            "Physical T/S · vs prefix mean",
            "PCDNAmTL · vs prefix mean",
            "PCDNAmTL · vs prefix mean",
        ],
        [
            "GSE268145 zero-shot · vs prefix mean",
            "Sturm DNAmTL · vs passage drift",
            "Physical T/S · vs calendar drift",
            "Physical T/S · vs passage drift",
            "PCDNAmTL · vs calendar drift",
            "PCDNAmTL · vs passage drift",
        ],
        [
            "GSE227160 zero-shot · vs generic senescence",
            "Sturm DNAmTL · vs 6-feature ridge",
            "Physical T/S · vs 7-feature prospective ridge",
            "Physical T/S · vs 6-feature step ridge",
            "PCDNAmTL · vs 7-feature prospective ridge",
            "PCDNAmTL · vs 6-feature step ridge",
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
