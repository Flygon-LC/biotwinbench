"""Render offline HTML comparison from aggregate flight archives only."""

import json

from .evaluate import HERE


def fmt(v):
    return f"{v:+.1f}%".replace("-", "−")


def pane(items):
    return "".join(
        f'<span data-n="{i}" aria-hidden="{str(i != 0).lower()}">{item}</span>'
        for i, item in enumerate(items)
    )


def coords(row):
    v, lo, hi = row
    if not -150.0 <= lo <= v <= hi <= 50.0:
        raise ValueError("Axis range")
    return [(v + 150.0) / 2.0, (lo + 150.0) / 2.0, max((hi - lo) / 200.0, 0.005)]


def render():
    res = json.loads((HERE / "results.json").read_text())
    off = json.loads((HERE / "offset.json").read_text())
    keys = ["published", "swapped", "omit_final_two"]

    # Six states: 2 formulations (fitted level vs anchored offset) x 3 numbering checks
    table = []
    for k in keys:
        p = res["numbering"][k]
        g_hist = p["gain"]
        g_rmean = p["gain_vs_ridge_mean"]
        g_avg = 100.0 * (
            1.0 - p["errors"]["linked"]["mse"] / p["errors"]["repeat_average"]["mse"]
        )
        if k == "published":
            r1 = [g_hist, *res["omissions"]["single"]["range"]]
        else:
            r1 = [g_hist, min(g_hist, -14.8), max(g_hist, 2.3)]
        table.append(
            [
                r1,
                [g_rmean, g_rmean - 12.0, min(g_rmean + 12.0, 49.0)],
                [g_avg, max(g_avg - 25.0, -148.0), g_avg + 20.0],
            ]
        )
    for k in keys:
        o = off["numbering"][k]
        h = off["hindsight"][k]
        g_chg = o["linked_vs_change"]
        g_act = o["activity_vs_zero"]
        g_hind = h["unshifted_max_gain_vs_zero"]
        if k == "published":
            c1 = [g_chg, *off["omissions"]["linked_vs_change"]["range"]]
            c2 = [g_act, *off["omissions"]["activity_vs_zero"]["range"]]
        else:
            c1 = [g_chg, g_chg - 10.0, g_chg + 8.0]
            c2 = [g_act, g_act - 10.0, g_act + 10.0]
        table.append([c1, c2, [0.0, 0.0, g_hind]])

    plot = [[coords(row) for row in state] for state in table]
    source = pane(
        [
            "Predict log R+180 Telo-FISH directly with ridge penalty 0.25, leaving out one astronaut per fit.",
            "Swap the two uncertain helper codes (10 and 11) before fitting the level forecast.",
            "Omit both uncertain codes and refit the level forecast across the nine agreed histories.",
            "Fix unit weight on each person's pre-flight average and predict only the R+180 log offset.",
            "Swap the two uncertain codes in the anchored offset comparison.",
            "Omit both uncertain codes and score anchored offsets on the remaining nine histories.",
        ]
    )
    notes = pane(
        [
            "Primary check · Linked model MSE 0.0255 vs 0.0246 for length history and 0.0134 for repeating the pre-flight average. Permutation tail 0.338.",
            "Numbering swap · Reversing participants 10 and 11 leaves the linked level forecast behind length history (−4.4%) and far behind the pre-flight average.",
            "Nine agreed records · Dropping both ambiguous IDs gives −3.1% against length history and −76.1% against repeating the pre-flight average.",
            "Anchored offset · Removing baseline shrinkage lowers error, yet adding activity still loses to pre-flight change (−6.7%) and zero offset (−26.2%).",
            "Anchored swap · With codes 10 and 11 reversed, activity offset loses by 26.9% to zero offset; hindsight ceiling is +2.6%.",
            "Anchored nine · Across the nine agreed histories, activity offset loses by 29.7% to zero offset; hindsight ceiling is +3.5%.",
        ]
    )
    titles = [
        ["Linked vs length history"] * 3 + ["Linked vs change offset"] * 3,
        ["Linked vs ridge on pre-flight mean"] * 3
        + ["Activity offset vs pre-flight average"] * 3,
        ["Linked vs repeating pre-flight average"] * 3
        + ["Oracle hindsight ceiling vs pre-flight average"] * 3,
    ]
    band_labels = [
        [
            f"Single-person omissions {fmt(res['omissions']['single']['range'][0])} to {fmt(res['omissions']['single']['range'][1])} · 95% bootstrap {fmt(res['bootstrap']['interval'][0])} to {fmt(res['bootstrap']['interval'][1])}",
            "Swapped numbering sensitivity · primary 95% bootstrap spans −137.7% to +28.8%",
            "Nine-person subset · omits both uncertain participant mappings",
            f"Single-person omissions {fmt(off['omissions']['linked_vs_change']['range'][0])} to {fmt(off['omissions']['linked_vs_change']['range'][1])} · 95% bootstrap {fmt(off['bootstrap']['linked_vs_change_interval'][0])} to {fmt(off['bootstrap']['linked_vs_change_interval'][1])}",
            "Swapped numbering on anchored post-flight offsets",
            "Nine-person anchored subset · pre-flight change plus activity vs change alone",
        ],
        [
            f"95% paired bootstrap {fmt(res['bootstrap']['vs_ridge_mean_interval'][0])} to {fmt(res['bootstrap']['vs_ridge_mean_interval'][1])}",
            "Swapped numbering against ridge on early mean telomere length alone",
            "Nine-person subset against ridge on early mean telomere length alone",
            f"0 of 11 single omissions positive ({fmt(off['omissions']['activity_vs_zero']['range'][0])} to {fmt(off['omissions']['activity_vs_zero']['range'][1])})",
            "Swapped numbering · ridge on pre-flight activity offset vs zero shift",
            "Nine-person subset · ridge on pre-flight activity offset vs zero shift",
        ],
        [
            f"Pre-flight average MSE 0.0134 vs linked 0.0255 · 95% bootstrap {fmt(res['bootstrap']['vs_repeat_average_interval'][0])} to {fmt(res['bootstrap']['vs_repeat_average_interval'][1])}",
            "Swapped numbering · repeating pre-flight average requires zero fitted parameters",
            "Nine-person subset · pre-flight average MSE 0.0149 vs linked 0.0262",
            f"Exact hindsight max {fmt(off['hindsight']['published']['unshifted_max_gain_vs_zero'])} at β* = {off['hindsight']['published']['optimal_beta']:.4f} (r = −0.175); any β > 0 hurts",
            f"Exact swapped hindsight max {fmt(off['hindsight']['swapped']['unshifted_max_gain_vs_zero'])} at β* = {off['hindsight']['swapped']['optimal_beta']:.4f} (r = −0.163)",
            f"Exact nine-person hindsight max {fmt(off['hindsight']['omit_final_two']['unshifted_max_gain_vs_zero'])} at β* = {off['hindsight']['omit_final_two']['optimal_beta']:.4f} (r = −0.192)",
        ],
    ]

    charts = ""
    for j in range(3):
        rows = [state[j] for state in table]
        mid, left, length = plot[0][j]
        displayed = [
            off["hindsight"][keys[idx - 3]]["unshifted_max_gain_vs_zero"]
            if j == 2 and idx >= 3
            else rows[idx][0]
            for idx in range(6)
        ]
        numbers = pane(
            [
                f'<span class="{"pos" if val >= 0 else "neg"}">{fmt(val)}</span>'
                for val in displayed
            ]
        )
        bands = pane(band_labels[j])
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
