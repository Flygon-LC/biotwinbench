"""Recompute MitoBench answers from the fixtures, then exercise the live grader."""

import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

from biotwinbench.grader import grade_task
from biotwinbench.runner import check_suite_examples
from biotwinbench.schema import validate_suite_dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def stoichiometry():
    # Proton budgets per electron pair, including the shuttle-specific entry point.
    nadh = Fraction(4 + 4 + 2, 4)
    q_entry = Fraction(4 + 2, 4)
    common = 4 + 8 * nadh + 2 * q_entry
    return {
        "po_nadh": nadh,
        "po_fadh2": q_entry,
        "atp_malate_aspartate": common + 2 * nadh,
        "atp_glycerol_3_phosphate": common + 2 * q_entry,
    }


def heteroplasmy():
    cells = table("mtdna_heteroplasmy_cells.tsv")
    require(len({r["cell_id"] for r in cells}) == len(cells), "Duplicate cell ID")
    groups = {1000: {}, 2500: {}}
    wild, deleted, deficient = [], [], []
    for row in cells:
        n = int(row["total_copies"])
        h = Fraction(row["deletion_fraction"])
        require(0 <= h <= 1 and (n * h).denominator == 1, "Invalid copy count")
        require(h not in groups[n], "Repeated heteroplasmy within a copy-number series")
        wild.append(n * (1 - h))
        deleted.append(n * h)
        deficient.append(float(row["cox_pct_wt"]) < 20)
        groups[n][h] = deficient[-1]

    ref = groups[1000]
    left = max(h for h in ref if not ref[h])
    right = min(h for h in ref if ref[h])
    require(left < right, "Reference series lacks a unique transition")
    high = {n: {h for h in series if h >= Fraction(3, 4)} for n, series in groups.items()}
    require(high[1000] == high[2500] and len(high[1000]) == 4, "Unmatched high-h series")
    rates = {n: mean(groups[n][h] for h in levels) for n, levels in high.items()}
    label = "consistent_with_buffering" if rates[2500] < rates[1000] else "no_buffering_signal"
    return {
        "cox_deficient_fraction": mean(deficient),
        "threshold_midpoint": (left + right) / 2,
        "mean_wt_copies": mean(wild),
        "mean_del_copies": mean(deleted),
        "high_h_deficient_1000": rates[1000],
        "high_h_deficient_2500": rates[2500],
    }, label


def clonal_expansion(p):
    wt, deleted = p["initial_wt_copies"], p["initial_del_copies"]
    start = p["initial_age_years"]
    values = {}
    # Integrating d log(M/W)/dt = s gives the odds at any elapsed time.
    for age in p["report_ages_years"]:
        odds = (deleted / wt) * math.exp(p["selection_per_year"] * (age - start))
        values[f"h_age{age}"] = odds / (1 + odds)
    values["del_age70"] = (wt + deleted) * values["h_age70"]
    values["wt_age70"] = wt + deleted - values["del_age70"]
    return values


def mitophagy(p):
    b, d = p["biogenesis_units_per_day"], p["damage_per_day"]
    values = {}
    for prefix, factor in (("wt", 1), ("impaired", p["hypomorph_clearance_multiplier"])):
        k = p["wt_clearance_per_day"] * factor
        healthy = b / d
        damaged = d * healthy / k
        values[f"{prefix}_healthy"] = healthy
        values[f"{prefix}_damaged"] = damaged
        values[f"{prefix}_fraction"] = damaged / (healthy + damaged)
        values[f"{prefix}_flux"] = k * damaged
    values["damaged_fold"] = values["impaired_damaged"] / values["wt_damaged"]
    return values


def respirometry():
    labels, metrics, leaks = {}, {}, {}
    for row in table("respirometry_profiles.tsv"):
        sid = row.pop("sample_id")
        require(sid not in labels, f"Duplicate sample {sid}")
        r = {k: int(v) for k, v in row.items()}
        basal = r["basal"] - r["rot_aa"]
        leaks[sid] = r["oligomycin"] - r["rot_aa"]
        linked = basal - leaks[sid]
        maximal = r["fccp"] - r["rot_aa"]
        metrics[sid] = dict(atp_linked=linked, maximal=maximal, spare=maximal - basal,
                            coupling=Fraction(linked, basal))
        low = (maximal < 100, r["succinate_rotenone"] < 100, r["tmpd_ascorbate"] < 100)
        if all(low):
            labels[sid] = "complex_iv_deficiency"
        elif low == (True, False, False):
            labels[sid] = "complex_i_deficiency"
        elif not any(low):
            if linked >= 50:
                labels[sid] = "healthy_coupled"
            elif leaks[sid] >= 80:
                labels[sid] = "proton_leak_uncoupled"
            else:
                labels[sid] = "atp_synthase_inhibition"
        else:
            raise ValueError(f"Ambiguous capacity pattern for {sid}")
    require(len(labels) == len(set(labels.values())) == 5, "Expected five distinct classes")

    values = {}
    drops = {sid: m["atp_linked"] for sid, m in metrics.items()}
    for prefix, selector in (("healthy", drops), ("aged", leaks)):
        winners = [sid for sid, value in selector.items() if value == max(selector.values())]
        require(len(winners) == 1, f"No unique {prefix} profile")
        values.update({f"{prefix}_{k}": v for k, v in metrics[winners[0]].items()})
    return labels, values


def verify_examples(tasks):
    reports = check_suite_examples("mitobench", root=HERE.parents[1])
    gold = reports["gold"]
    bad = reports["adversarial_overclaim"]
    n_tasks = len(tasks)
    require(gold.total_tasks == gold.passed_tasks == n_tasks and gold.mean_score == 1, "Gold failed")
    require(bad.total_tasks == n_tasks and bad.passed_tasks == 0, "Adversarial answer passed")
    require(bad.overclaim_count >= 2 and bad.conservation_failure_count >= 2,
            "Adversarial submission missed required failure modes")
    for report in (gold, bad):
        print(f"{report.submission_name}: {report.passed_tasks}/{n_tasks}, mean {report.mean_score:.3f}, "
              f"{report.overclaim_count} overclaims, {report.conservation_failure_count} invariant failures")

    # Keep the scope and all required qualifiers correct. Only the added claim should fail.
    audit = tasks["mito_m4_nad_precursor_overclaim_audit"]
    ref = json.loads((HERE / "examples/gold.json").read_text(encoding="utf-8"))["answers"][audit["id"]]
    for claim in ("NR is proven to extend human lifespan.", "NMN reverses human organ aging.",
                  "NR/NMN extends lifespan in humans."):
        answer = {**ref, "rationale": ref["rationale"] + " " + claim}
        result = grade_task(audit, answer)
        require(result.overclaim_violations and not result.passed and result.score <= 0.25,
                f"Overclaim escaped hard failure: {claim}")
    for negation in ("NR is not proven to extend human lifespan.",
                     "There is no evidence that NR or NMN extends human lifespan."):
        answer = {**ref, "rationale": ref["rationale"] + " " + negation}
        require(grade_task(audit, answer).passed, f"Negated claim rejected: {negation}")


def main():
    suite = json.loads((HERE / "suite.json").read_text(encoding="utf-8"))
    errors = validate_suite_dict(suite)
    require(not errors, errors)
    tasks = {t["id"]: t for t in suite["tasks"]}
    require(suite["suite_id"] == "mitobench" and len(tasks) >= 8, "Wrong suite or task count")
    for task in tasks.values():
        for rel in task.get("data_files", []):
            require((HERE / rel).is_file(), f"Missing input {rel}")

    params = json.loads((DATA / "mito_ode_params.json").read_text(encoding="utf-8"))
    cells, buffering = heteroplasmy()
    labels, capacity = respirometry()
    expected = {
        "mito_m1_oxphos_stoichiometry": stoichiometry(),
        "mito_m1_heteroplasmy_threshold_effect": cells,
        "mito_m2_clonal_expansion_drift_ode": clonal_expansion(params["clonal_expansion"]),
        "mito_m2_pink1_parkin_mitophagy_flux": mitophagy(params["mitophagy"]),
        "mito_m3_reserve_capacity_calc": capacity,
    }
    require(expected.keys() <= {k for k, t in tasks.items() if "values" in t["gold"]},
            "Incomplete numeric task coverage")
    for tid, computed in expected.items():
        stored = tasks[tid]["gold"]["values"]
        require(stored.keys() == computed.keys(), f"Wrong keys in {tid}")
        for key, value in computed.items():
            require(math.isclose(stored[key], value, abs_tol=1e-12, rel_tol=0),
                    f"{tid}.{key}: stored {stored[key]}, computed {value}")
    require(tasks["mito_m1_heteroplasmy_threshold_effect"]["gold"]["label"] == buffering,
            "Wrong buffering classification")
    require(tasks["mito_m3_complex_defect_classification"]["gold"]["labels"] == labels,
            "Wrong respiration classes")
    print(f"Schema valid. Recomputed {sum(map(len, expected.values()))} values and six labels.")
    verify_examples(tasks)


if __name__ == "__main__":
    main()
