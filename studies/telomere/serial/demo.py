"""Build the offline three-table laboratory."""

import argparse
import json

from .sources import HERE

LABELS = [
    "Telomere T/S",
    "CRP",
    "HbA1c",
    "Creatinine",
    "BMI",
    "Grip",
    "Systolic",
    "Diastolic",
]
MODES = ["No links", "Pressure", "Organ", "With T/S", "All pairs"]


def render():
    data = json.loads((HERE / "tables.json").read_text())
    controls = []
    for mode, label in zip(data["presets"], MODES, strict=True):
        controls.append(
            f'<button data-mode="{mode}" aria-pressed="{str(mode == "linked").lower()}">{label}</button>'
        )
    cells = ["<span></span>"] + [f"<b>{i + 1}</b>" for i in range(7)]
    for i, label in enumerate(LABELS):
        cells.append(
            f'<span class="name" style="grid-row:{i + 2}"><b>{i + 1}</b>{label}</span>'
        )
        for j in range(i):
            active = str([j, i] in data["presets"]["linked"]).lower()
            name = f"{LABELS[j]} and {label}"
            cells.append(
                f'<button style="grid-row:{i + 2};grid-column:{j + 2}" data-pair="{j}{i}" aria-pressed="{active}" title="{name}" aria-label="{name}"></button>'
            )
    return (
        (HERE / "layout.html")
        .read_text()
        .replace("@BUTTONS@", "".join(controls))
        .replace("@GRID@", "".join(cells))
        .replace("@TABLES@", json.dumps(data, allow_nan=False, separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    dest = HERE / "demo.html"
    if args.check:
        if render() != dest.read_text():
            raise SystemExit("Stale demo")
        print("Offline demo matches.")
    else:
        dest.write_text(render())
