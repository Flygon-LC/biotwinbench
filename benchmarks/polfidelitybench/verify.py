"""Recompute the quantitative answer key offline with Python 3.11+."""
import csv
import json
from collections import Counter
from fractions import Fraction as Q
from math import isclose, log, log10, sqrt
from pathlib import Path
from statistics import linear_regression, mean

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def rows(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def reporters():
    rates = {r["human_POLE"]: (Q(r["CanR_per_1e8"]), Q(r["His_plus_per_1e8"]))
             for r in rows("yeast_reporters.tsv")}
    c0, h0 = rates.pop("WT")
    scores = {k: sqrt(c * h / (c0 * h0)) for k, (c, h) in rates.items()}
    return {"scores": scores, "binary_labels": {k: int(s >= 5) for k, s in scores.items()}}


def kinetics(opportunities):
    correct, incorrect, insertion, total, speed = {}, {}, {}, {}, {}
    for r in rows("polymerase_kinetics_table.tsv"):
        k = r["scenario"]
        assert r["provenance"] == "synthetic" and k not in total
        speed[k] = Q(r["kcat_correct_s_inv"])
        correct[k] = speed[k] / Q(r["Km_correct_uM"])
        incorrect[k] = Q(r["kcat_incorrect_s_inv"]) / Q(r["Km_incorrect_uM"])
        insertion[k] = correct[k] / incorrect[k]
        total[k] = insertion[k] * Q(r["E_exo"])

    rep, exo = "replicative", "replicative_exo_minus"
    efficiencies = {f"{k}_{quantity}": col[k] for k in (rep, "POLG", "POLH", "POLK")
                    for quantity, col in (("correct", correct), ("incorrect", incorrect),
                                          ("Fins", insertion))}
    proofreading = {f"{k}_{quantity}": val for k in (rep, exo, "POLG")
                    for quantity, val in (("Ftot", total[k]), ("error", 1 / total[k]))}
    proofreading["error_fold"] = total[rep] / total[exo]
    burdens = {f"{k}_burden": opportunities / total[k] for k in (rep, exo)}
    burdens["excess"] = burdens[exo + "_burden"] - burdens[rep + "_burden"]
    out = {"B2_efficiency": efficiencies, "B2_proofreading": proofreading, "B2_division": burdens}
    for prefix in ("Phi29", "T7_RNAP"):
        results = {}
        for name, col in (("speed", speed), ("fidelity", total)):
            wt, a, b, ab = (col[f"{prefix}_{s}"] for s in ("WT", "A", "B", "AB"))
            results[name + "_fold"] = ab / wt
            results[name + "_epistasis"] = log10(ab * wt / (a * b))
        if prefix == "Phi29":
            results["AB_Fins"] = insertion["Phi29_AB"]
            results["AB_Ftot"] = total["Phi29_AB"]
        else:
            results["AB_efficiency"] = correct["T7_RNAP_AB"]
            results["AB_error"] = 1 / total["T7_RNAP_AB"]
        out["B2_" + prefix] = results
    return out


def mixture(refs, sample):
    """Solve an exact overdetermined linear system and check all 12 channels."""
    matrix = [list(row) for row in zip(*refs, sample, strict=True)]
    for j in range(len(refs)):
        pivot = next(i for i in range(j, len(matrix)) if matrix[i][j])
        matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
        matrix[j] = [x / matrix[j][j] for x in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j:
                matrix[i] = [x - row[j] * y for x, y in zip(row, matrix[j])]
    weights = [row[-1] for row in matrix[:len(refs)]]
    assert all(not any(row) for row in matrix[len(refs):])
    assert min(weights) >= 0 and sum(weights) == 1
    return weights


def spectra():
    data = rows("sbs_signature_spectra.tsv")
    assert len(set(r["channel"] for r in data)) == len(data) == 12

    def profile(key):
        counts = [int(r[key]) for r in data]
        assert min(counts) >= 0
        return [Q(x, sum(counts)) for x in counts]

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y, strict=True))

    names = ["SBS1", "SBS5", "SBS10a", "SBS18"]
    refs = [profile(key) for key in ("SBS1_clock", "SBS5_clock", "SBS10a_POLE_exo", "SBS18_ROS")]
    values, labels = {}, []
    for key in ("S1", "S2", "S3", "S4"):
        sample = profile(key)
        weights = mixture(refs, sample)
        for name, ref, w in zip(names, refs, weights, strict=True):
            values[f"{key}_cos_{name}"] = dot(ref, sample) / sqrt(dot(ref, ref) * dot(sample, sample))
            values[f"{key}_w_{name}"] = w
        labels.append(names[weights.index(max(weights))])
    return {"values": values, "label": ",".join(labels)}


def mammalian():
    data = rows("mammalian_somatic_rates.tsv")
    assert len(set(r["species"] for r in data)) == len(data) == 15
    y = [log(float(r["sbs_per_genome_year"])) for r in data]

    def slope(column):
        return linear_regression([log(float(r[column])) for r in data], y).slope

    elb = {r["species"]: Q(r["sbs_per_genome_year"]) * Q(r["lifespan80_years"]) for r in data}
    return {"beta80": slope("lifespan80_years"), "beta_max": slope("anage_max_years"),
            "mouse_ELB": elb["Mouse"], "human_ELB": elb["Human"], "nmr_ELB": elb["Naked mole-rat"],
            "mean_ELB": mean(elb.values()), "ELB_span": max(elb.values()) / min(elb.values())}


def sequencing(model):
    n, p = model["callable_bases"], model["somatic_fraction"]
    v = {"true_events": n * p}
    for method in ("standard", "duplex"):
        e = model[method + "_error"]
        v[method + "_artifacts"] = n * (1 - p) * e
        v[method + "_true_fraction"] = p / (p + (1 - p) * e)
    v["floor_ratio"] = model["standard_error"] / p
    return v


def recompute():
    model = json.loads((DATA / "model_inputs.json").read_text(), parse_float=Q)
    tables = kinetics(model["diploid_opportunities"])
    tables["B3_lifespan"] = mammalian()
    tables["B3_sequencing"] = sequencing(model["sequencing"])
    out = {tid: {"values": v} for tid, v in tables.items()}
    out["B3_signatures"] = spectra()
    out["B1_reporters"] = reporters()
    for item in out.values():
        if "values" in item:
            item["values"] = {k: float(x) for k, x in item["values"].items()}
    return out


def verify():
    suite = json.loads((HERE / "suite.json").read_text())
    answers = json.loads((HERE / "examples/gold.json").read_text())["answers"]
    tasks = {t["id"]: t for t in suite["tasks"]}
    assert len(tasks) == len(suite["tasks"]) == 14 and tasks.keys() == answers.keys()
    assert Counter(t["family"] for t in tasks.values()) == {
        "human_polymerase_mutator_variants": 5, "kinetics_fidelity_epistasis": 5,
        "somatic_mutagenesis_aging": 4}
    computed = recompute()
    assert computed.keys() == {k for k, t in tasks.items() if "values" in t["gold"] or "scores" in t["gold"]}
    count = 0
    for tid, fields in computed.items():
        task = tasks[tid]
        assert all((HERE / rel).is_file() for rel in task["data_files"])
        for field, expected in fields.items():
            actual = task["gold"][field]
            if field != "binary_labels":
                assert answers[tid][field] == actual, (tid, field)
            if not isinstance(expected, dict):
                assert actual == expected
                continue
            assert actual.keys() == expected.keys()
            for k, value in expected.items():
                assert isclose(value, actual[k], rel_tol=1e-14, abs_tol=0), (tid, k, value, actual[k])
                if field == "values" and value:
                    assert abs(value) > task["gold"]["default_abs_tol"]
                count += 1
    print(f"Verified {count} numeric targets (including ranking and binary labels) in {len(computed)} tasks.")


if __name__ == "__main__":
    verify()
