"""The results and switching control are self-contained and aggregate only."""

import json

from .sources import HERE


def panel(metric, description, rows, footer):
    items = ""
    for label, n in rows:
        if not 0 <= n <= 64:
            raise ValueError("Wrong number of cases")
        items += (
            f'<div><div class="metric"><span>{label}</span><b>{n} / 64</b></div><div class="grid" aria-hidden="true">'
            + "<i></i>" * n
            + '<i class="pale"></i>' * (64 - n)
            + "</div></div>"
        )
    return f'<article><div class="score"><strong>{metric}</strong><p>{description}</p></div><div class="plot">{items}</div><p class="output">{footer}</p></article>'


def render():
    def read(name):
        return json.loads((HERE / (name + ".json")).read_text())

    l = read("limit")
    d = read("results")
    t = read("transition")
    a = read("audit")
    v = l["second"]
    b = a["bounds"]
    rev = d["second"]["gains"]["base"]
    panels = [
        panel(
            str(v["wrong"]) + " misses",
            "Even after seeing every later result, a rule using only the two tissue markers and tumor type must miss at least 31 cases.",
            [
                ("Best marker and type lookup", v["wrong"]),
                ("Repeat first test pair", v["mistakes"]),
                ("Best lookup with all inputs", b["all"]["mistakes"]),
            ],
            "Each dark square is one incorrect classification. Rows show totals. Both lookups get the answers in advance. Repeating the first tests needs no training.",
        ),
        panel(
            str(64 - v["mistakes"]) + " stayed",
            "At the next surgery, both tests kept their initial classifications in 38 cases. The other 26 changed on at least one test.",
            [
                ("Same at second surgery", 64 - v["mistakes"]),
                ("Same at final surgery", 64 - l["last"]["mistakes"]),
                ("Had a third surgery", 5),
            ],
            "Each dark square is one matching case. The five people with three observations each count once per comparison.",
        ),
        panel(
            str(b["all"]["mistakes"]) + " misses",
            "Even knowing the starting test pair, the two markers and tumor type leaves identical starting profiles with different outcomes.",
            [
                ("Best lookup with all inputs", b["all"]["mistakes"]),
                ("Best lookup with tests alone", b["state"]["mistakes"]),
                ("Best marker and type lookup", v["wrong"]),
            ],
            "These are minimum mistakes in this sample. A rule must give the same answer to identical inputs. Other measurements or visit timing might distinguish them.",
        ),
        panel(
            f"{-rev[0]:.1f}% worse",
            "Adding the markers to a fitted forecast based on the tests and tumor type increased probability error. We held out each person in turn.",
            [
                ("Omissions with higher error", 64 if d["omit"]["base"][1] < 0 else 0),
                ("Cases eligible for shuffling", d["shuffle"]["movable"]),
            ],
            f"Removing any one person and refitting left that conclusion intact. Shuffled markers did as well or better in {d['shuffle']['as_good']} of 999 trials. This metric scores probabilities, unlike the mistake counts.",
        ),
    ]
    return (
        (HERE / "template.html")
        .read_text()
        .replace("@panels@", "".join(panels))
        .replace("@curve@", json.dumps(v["curve"]))
        .replace("@floor@", str(v["floor"]))
        .replace("@effect@", f"{t['resampled']['common'][0]:.2f}%")
    )


if __name__ == "__main__":
    (HERE / "demo.html").write_text(render())
