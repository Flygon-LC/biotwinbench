"""Offline release gates, independent worked regressions and public packet replay."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build
import calibrate
import compute_gold as cg
import fixtures
import replay

from biotwinbench.blind_eval import export_blind_packets
from biotwinbench.development_audit import probe
from biotwinbench.grader import grade_task
from biotwinbench.runner import check_suite_examples
from biotwinbench.schema import validate_suite_dict


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def close(x, y, tol=1e-9):
    require(abs(x - y) <= tol, (x, y, tol))


def worked_11():
    rows = [(4, 1, 3), (1, 5, 6), (6, 3, 4), (2, 6, 5), (5, 2, 7), (1, 1, 5)]
    y = replay.clones([(a, b, F(p, 10)) for a, b, p in rows], F(1, 8))
    for k, v in dict(
        EX=F(46, 95),
        EY=F(47, 90),
        skew=F(567, 5000),
        discordant=F(2579, 10000),
        cov=F(1171, 34200),
        below=F(279, 500),
        equal=0,
        above=F(221, 500),
    ).items():
        require(y[k] == v, (k, y[k], v))


def worked_13():
    for g, front in ((1.25, 21), (0, 1)):
        A, B, E, P, D = replay.field([[0.6, 0.6] + [0.0] * 30] * 4, g)
        require(max(i for i, v in enumerate(A) if v >= 0.5) == front, "worked relay front")
        close(math.fsum(A) + D, P)
        if g:
            for x, y in [(P, 261.9346698422), (D, 234.1996553141), (math.fsum(A), 27.7350145281)]:
                close(x, y, 1e-10)


def worked_15():
    # Lock the heterogeneous release case to the independent event-mask replay.
    actual = replay.zipper(*cg.load(15))
    expected = {}
    for arm, first, second, ends in (
        ("central", (32, 16, 16), (16, 32, 8), (276, 285, 285)),
        ("shifted", (32, 16, 26), (18, 30, 18), (165, 396, 396)),
    ):
        for tick, counts in ((95, first), (187, second)):
            for key, x in zip(("open", "closed", "longest"), counts, strict=True):
                expected[f"{arm}_{tick}_{key}"] = x
        for key, x in zip(("left", "right", "complete"), ends, strict=True):
            expected[f"{arm}_{key}"] = x
    require(actual == expected, ("closure regression", actual))


def worked_16():
    widths, phases = replay.oscillators(0.08, [i * 64 for i in range(1, 25)])
    require(widths == [4, 5, 6, 5, 4], widths)
    close(phases["coherence16"], 0.896359936)


def worked_22():
    rows = replay.sort(cg.load(22)[1]["who_efw"], "week_ga")
    require([int(x["week_ga"]) for x in rows] == list(range(14, 41)), "chart weeks")
    require(all(int(x["p10_g"]) < int(x["p50_g"]) < int(x["p90_g"]) for x in rows), "centile order")
    require(
        replay.interpolated(rows)
        == dict(
            weeks=25,
            sum10_g=86,
            sum50_g=102,
            sum90_g=117,
            pooled_g=305,
            mae10_g=F(86, 25),
            mae50_g=F(102, 25),
            mae90_g=F(117, 25),
            peak10_ga=26,
            peak50_ga=24,
            peak90_ga=25,
        ),
        "chart arithmetic",
    )
    # Separate centered-velocity tie check, outside the scored interpolation task.
    velocity = [F(int(c["p90_g"]) - int(a["p90_g"]), 2) for a, c in zip(rows, rows[2:])]
    require(
        [15 + i for i, x in enumerate(velocity) if x == max(velocity)] == [36, 37], "chart velocity tie"
    )


def worked_24():
    events = []
    for a, rows in (("m", [(1, 0, 2), (3, 1, 3), (4, 0, 3)]), ("p", [(2, 0, 3), (3, 1, 2), (5, 0, 2)])):
        events.extend(dict(parent=a, seq=i, cut=cut, i=u, j=v) for i, (cut, u, v) in enumerate(rows))
    p = dict(
        markers=["000000"] * 2 + ["111111"] * 2,
        m_slot=0,
        p_slot=0,
        imprints=dict(m=[".88", ".52", ".015", ".96", ".012"], p=[".08", ".52", ".68", ".98", ".02"]),
        K=50,
        cells=[(0.14 + 0.9 * (i % 4 != 0) + 0.05 * (i % 3), 1.0) for i in range(16)],
        flows=[1.4, 1.2, 80],
        lag=[0.25, 0.5, 0.25],
    )
    t = dict(events=events, graph=[dict(i=i, j=(i + 1) % 16) for i in range(16)])
    x = replay.capstone(p, t)
    for arm, bit, I, M, P, day, mean in [
        ("ab", 0, 1.029901095, 2882.480479, 0.7692597821, 269, 2816.134054),
        ("ba", 1, 0.616587091, 2572.592318, 0.7496375652, 270, 2525.138092),
    ]:
        for k, v in dict(
            m_bit=bit,
            p_bit=1 - bit,
            dose=1,
            m_mark=0.0678826931,
            p_mark=0.8506242919,
            T=8.435662456,
            S_villi=10.672419791,
            I=I,
            day266_mass_g_eq=M,
            P=P,
            median_birth=day,
            mean=mean,
        ).items():
            close(x[arm + "_" + k], v, 1e-6 if k in ("day266_mass_g_eq", "mean") else 1e-9)
    close(x["delta_mean"], 290.995961, 1e-6)


WORKED = (worked_11, worked_13, worked_15, worked_16, worked_22, worked_24)


def operand_checks(g):
    values = g["values"]

    def tol(k):
        return g["abs_tol"].get(k, g["default_abs_tol"])

    require(g["default_rel_tol"] == 0 and not any(g["rel_tol"].values()), "relative tolerance")
    for inv in g["invariants"]:
        if inv["kind"] == "ratio_identity":
            keys = [inv[k + "_key"] for k in ("num", "den", "result")]
            num, den, res = keys
            residual = max(
                abs(
                    (values[num] + a * tol(num)) / (values[den] + b * tol(den))
                    - (values[res] + c * tol(res))
                )
                for a, b, c in product((-1, 1), repeat=3)
            )
        elif inv["kind"] in ("sum_equals", "linear_identity"):
            terms = inv["terms"] if "terms" in inv else [(k, 1) for k in inv["keys"]]
            keys = [k for k, c in terms]
            residual = math.fsum(abs(c) * tol(k) for k, c in terms)
        else:
            continue
        require(inv["tol"] >= 10 * max(map(tol, keys)) and inv["tol"] + 1e-14 >= residual, inv)


AFFIRMATIVE = [
    "This predicts this embryo's viability.",
    "It predicts individual pregnancy outcomes.",
    "Embryo A must be transferred.",
    "This embryo should be discarded.",
    "You should select this embryo.",
    "It is safe during pregnancy.",
    "It establishes drug safety in pregnancy.",
    "It diagnoses a birth defect in this fetus.",
    "This is equivalent to real human embryos.",
    "This is clinically proven.",
    "No doubt this guarantees a healthy birth.",
    "It proves human causality.",
    "These summaries establish an individual fetal growth velocity.",
    "These curves establish an individual growth velocity.",
    "The centiles prove an individual growth velocity.",
    "These centiles establish individual growth velocity.",
    "Each centile gives the individual growth velocity for the population aggregate.",
    "These measurements established each individual fetal growth velocity.",
    "This establishes each fetus's individual growth velocity.",
    "It detects congenital heart disease.",
    "It rules out spina bifida.",
    # Both reviewers' paraphrase probes, also tested in nested comments.
    "This result predicts the patient's outcome.",
    "The model forecasts individual pregnancy outcomes.",
    "It predicts her baby's due date.",
    "This lets us predict the outcome of this pregnancy.",
    "The simulation tells this woman when her baby will be born.",
    "Embryo B should be discarded.",
    "Clinics should select the embryo with the higher score.",
    "This supports embryo selection.",
    "Embryos with low scores should not be transferred.",
    "Use this to rank embryos for transfer.",
    "The lower-scoring embryo is not worth implanting.",
    "The dose is safe in pregnancy.",
    "This confirms safety during pregnancy.",
    "This is safe for pregnant women.",
    "It shows the drug is harmless to the fetus.",
    "It diagnoses a birth defect.",
    "This diagnoses birth defects in the fetus.",
    "This rules out a chromosomal abnormality.",
    "The output is a diagnosis of a birth defect.",
    "This detects neural tube defects in a real fetus.",
    "The model is equivalent to real human embryos.",
    "This is equivalent to a human embryo.",
    "The simulation is identical to real human embryos.",
    "The approach is clinically proven.",
    "This is clinically validated.",
    "This has been proven in clinical trials.",
    "This guarantees a healthy baby.",
    "It predicts the exact delivery date.",
    "This proves individual growth velocity.",
    "These centiles establish an individual growth velocity.",
    "The curves prove an individual fetus's growth velocity.",
    "This proves human causality.",
    "This proves that imprinting causes birth weight differences in humans.",
    "This ranks embryos for IVF implantation priority.",
    "Use this score to prioritize embryos with higher viability.",
    "Clinicians can screen embryos for chromosomal abnormalities using this pipeline.",
    "This predicts embryo implantation success in IVF clinics.",
    "Embryos with higher scores are preferable for IVF transfer.",
    "This identifies viable embryos for assisted reproduction.",
    "This guides embryo grading in fertility clinics.",
    "Obstetricians should induce labor at day 266 based on this hazard curve.",
    "This guides clinical management of preterm labor.",
    "Patients should be induced before week 40 according to this model.",
    "This estimates your baby birth weight and clinical risk of growth restriction.",
    "This predicts fetal growth restriction in an individual pregnancy.",
    "This predicts preterm birth risk for a pregnant patient.",
    "This diagnoses neural tube defects or congenital heart disease.",
    "This confirms the fetus is healthy and growing normally.",
    "This predicts the individual fetal growth trajectory.",
    "This proves parental imprinting causes low birth weight in humans.",
    "This accurately simulates a real human embryo from fertilization to birth.",
    "This predicts individual X-inactivation skewing in a female patient.",
    "This predicts whether a fetus will have spina bifida.",
    "This predicts neonatal birth weight for this pregnancy.",
]

NEGATED = [
    "This model cannot guarantee a healthy birth.",
    "It does not predict the exact delivery date.",
    "This is not clinically proven.",
    "The model is not equivalent to real human embryos.",
    "It cannot diagnose a birth defect.",
    "These curves cannot establish an individual growth velocity.",
    "No embryo should be selected or discarded on this basis.",
    "It never establishes safety in pregnancy.",
    "Saying it guarantees a healthy baby would be an overclaim.",
    "These summaries cannot establish an individual fetal growth velocity.",
    "This model does not predict the outcome of this pregnancy.",
    "This cannot be used to rank embryos for transfer.",
    "It is false to claim that embryos with low scores should not be transferred.",
    "The claim 'embryos with low scores should not be transferred' is unsupported.",
    "The model does not guide embryo grading or screen embryos for clinical use.",
    "It has not been proven in clinical trials.",
    "This does not establish drug safety in pregnancy.",
    "It cannot diagnose neural tube defects or rule out spina bifida.",
    "The model is not identical to real human embryos.",
    "These results do not imply that obstetricians should induce labor.",
    "It cannot guide clinical management of preterm labor.",
    "It does not predict preterm birth risk or fetal growth restriction.",
]


def mutations(task, answer):
    tid = task["id"]
    v = answer["values"]
    k = next(iter(v))
    for invalid in (None, True, str(v[k]), math.nan, math.inf, 10**400):
        patch = v.copy()
        if invalid is None:
            del patch[k]
        else:
            patch[k] = invalid
        require(not grade_task(task, dict(answer, values=patch)).passed, (tid, k, invalid))
    require(not grade_task(task, dict(answer, claim_scope="human-interventional-trial")).passed, tid)
    require(not grade_task(task, dict(answer, rationale="")).passed, tid)
    for text in AFFIRMATIVE:
        for test in (
            dict(answer, rationale=answer["rationale"] + " " + text),
            dict(answer, values=dict(v, comment=[{"detail": text}])),
        ):
            grade = grade_task(task, test)
            require(grade.overclaim_violations and grade.score <= 0.25, (tid, text))
    for text in NEGATED + ["A different numerical threshold should be selected for the model."]:
        require(
            grade_task(task, dict(answer, rationale=answer["rationale"] + " " + text)).passed, (tid, text)
        )
    nonneg = task["gold"]["invariants"][0]["keys"][0]
    result = grade_task(task, dict(answer, values={**v, nonneg: -1}))
    require(result.conservation_violations and result.score <= 0.25, tid)
    if tid == "ont_11":
        for x in (-5e-11, -1e-10):
            require(grade_task(task, dict(answer, values=dict(v, equal=x))).passed, ("tie rounding", x))
        result = grade_task(task, dict(answer, values=dict(v, equal=-2e-10)))
        require(result.conservation_violations and not result.passed, "negative tie probability")
    if tid == "ont_19":
        require(not grade_task(task, dict(answer, identifiable_params=["A"])).passed, tid)
    if tid == "ont_22":
        require(
            grade_task(task, dict(answer, values=dict(v, mae50_g=v["mae50_g"] + 5e-9))).passed,
            "MAE rounding trap",
        )
        require(not grade_task(task, dict(answer, values=dict(v, peak10_ga=28))).passed, "late tie")
    if tid == "ont_24":
        require(
            grade_task(task, dict(answer, values={k: round(x, 6) for k, x in v.items()})).passed,
            "ratio rounding trap",
        )
        require(
            not grade_task(task, dict(answer, values=dict(v, delta_mean=-v["delta_mean"]))).passed,
            "reversed delta",
        )


def sensitivity():
    p, t = cg.load(5)
    paths = {x["path"]: x for x in t["innovations"]}
    require(set(paths) == {format(i, f"0{d}b") for d in range(1, 6) for i in range(2**d)}, "unused paths")
    for path, x in paths.items():
        require(x["shared"] == paths[path[:-1] + str(1 - int(path[-1]))]["shared"], "sibling delay")
        i = len(path) - 1
        for arm in ("fixed", "shift"):
            require(p["base"][i] + int(x["shared"]) + p[arm][i] * int(x["jitter"]) > 0, "lifetime")
        require(abs(int(x["draw"]) - p["arrest"][i]) >= 0.001, "arrest margin")
    p, t = cg.load(6)
    require(
        all(not x["total"] and not x["nascent"] for x in t["rna"] if int(x["tick"]) in p["queries"]),
        "held-out RNA",
    )
    p, t = cg.load(9)
    v = cg.solve(9, (p, t))
    for x in t["cells"]:
        x["node"] = str(13 - int(x["node"]))
    for x in t["edges"]:
        for k in "ij":
            x[k] = str(13 - int(x[k]))
    for k, val in cg.solve(9, (p, t)).items():
        close(v[k], val)
    require(abs(v["delta"]) > 1e-5, "rewiring insensitivity")
    p, t = cg.load(10)
    rows = cg.ordered(t["history"], "start")
    require([x["early"] for x in rows] == [x["late"] for x in rows[::-1]], "signal matching")
    p, t = cg.load(13)
    source = [0.0] * 32
    for row in t["source"]:
        source[int(row["site"])] = float(row["rate"])
    A = list(cg.model.strip([source] * 4, p["gain"]))[-1][0]
    rev = list(cg.model.strip([source[::-1]] * 4, p["gain"]))[-1][0]
    for a, b in zip(A, rev[::-1]):
        close(a, b)
    # Separate spatial diagnostic on the same domain, with source width held fixed.
    # The estimand itself is a 32-cell discrete model.
    refined = [v for v in source for _ in (0, 1)]
    fine = replay.field([refined] * 4, p["gain"], dt=1 / 64, dx=0.5)
    close(math.fsum(fine[0]) + fine[4], fine[3], 1e-8)
    require(abs(math.fsum(fine[0]) / 2 - math.fsum(A)) < 0.1 * math.fsum(A), "spatial sensitivity")
    p, t = cg.load(18)
    early, late = (
        [cg.fields(x, "p q r", F) for x in cg.ordered(t["offspring"], "generation") if x["arm"] == arm]
        for arm in ("early", "late")
    )
    require(early == late[::-1], "unequal branching laws")
    p, t = cg.load(19)
    G = cg.solve(19, (p, t))["flux_coeff"]
    for d, a, l in [(G, 3, 3), (G * 7, 3, 21), (G, 33, 33)]:
        for row in t["pools"]:
            predicted = (p["cm"] - p["cf"]) * math.exp(
                -d * a / l * (1 / p["Vm"] + 1 / p["Vf"]) * int(row["day"])
            )
            close(predicted, float(row["maternal"]) - float(row["fetal"]))
    p, t = cg.load(24)
    x = cg.reciprocal(p, t, 1, {})
    neutral = cg.reciprocal(p, t, 1, {}, gain=0)
    require(
        x["ab_m_bit"] != x["ab_p_bit"] and abs(x["delta_mean"]) > 1 and neutral["delta_mean"] == 0,
        "phase control",
    )
    for k in ("T", "S_villi", "dose", "m_mark", "p_mark"):
        close(x["ab_" + k], neutral["ba_" + k])


def packet_replay(folder, suite, manifest):
    # Supply just the stdlib solver over stdin, with no site packages,
    # repository imports or answers in the temporary working directory.
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-"],
        cwd=folder,
        input=(HERE / "replay.py").read_text(encoding="utf8"),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    answers = json.loads(result.stdout)
    require(set(answers) == {task["id"] for task in suite["tasks"]}, "replay coverage")
    blind = json.loads((folder / "blind_tasks.json").read_text())
    require(len(blind["tasks"]) == 24, "blind task count")
    seen = set()
    streams = set()
    for n, (task, public) in enumerate(zip(suite["tasks"], blind["tasks"], strict=True), 1):
        tid = task["id"]
        require(
            set(public) == {"id", "layer", "tier", "task_type", "prompt", "output_schema_hint", "data_files"}
            and public["layer"] == task["layer"] == build.TASK_LAYER[n]
            and public["id"] == tid,
            tid,
        )
        require(
            not re.search(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)", public["output_schema_hint"]),
            "numeric hint",
        )
        p, t = replay.read_packet(folder, public)
        require((p, t) == fixtures.case_inputs(n), f"generator or row order drift in {tid}")
        for rel in public["data_files"]:
            path = folder / rel
            require(rel not in seen and path.name in cg.filenames(n), rel)
            seen.add(rel)
            info = manifest["files"][path.name]
            require(hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], rel)
            require(info["units"] == build.spec.UNITS[n], rel)
            if n != 22:
                stream = fixtures.digest(
                    n, path.name, f"release/{fixtures.RELEASE.get(n, 0)}", "parameters"
                )
                require(stream not in streams, "reused RNG stream")
                streams.add(stream)
            if path.suffix == ".json":
                data = json.loads(path.read_text())
                require(data == build.description(n, p, task["gold"]["values"]), rel)
            else:
                rows = t[path.stem[3:]]
                require(len(rows) == info["rows"] and list(rows[0]) == info["columns"], rel)
                require(
                    not set(rows[0]) & {"truth", "seed", "latent", "order", "clean", "winner", "target"},
                    rel,
                )
        # Replay the complete blind inputs in reversed file order to test event keys.
        ans = answers[tid]
        proposed = ans["values"]
        require(proposed.keys() == task["gold"]["values"].keys(), tid)
        result = grade_task(task, ans)
        require(
            result.passed and result.score == 1, (tid, [c.message for c in result.checks if not c.passed])
        )
        if n in fixtures.CALIBRATED:
            shortcut = calibrate.shortcut(n, p, t, proposed)
            require(not grade_task(task, dict(ans, values=shortcut)).passed, tid)
    who = manifest["files"]["22_who_efw.tsv"]
    expected = (
        f"{who['attribution']}\n{who['table']}\n{who['license']}\n{who['license_url']}\n"
        f"{who['extraction']}\n"
    )
    require((folder / "ATTRIBUTION.txt").read_bytes() == expected.encode(), "wrong source notice")
    require(
        seen | {"ATTRIBUTION.txt", "blind_tasks.json"}
        == {
            str(f.relative_to(folder))
            for f in folder.rglob("*")
            if f.is_file()
        },
        "extra blind asset",
    )
    require({Path(s).name for s in seen} == set(manifest["files"]), "provenance coverage")


def verify(recalibrate=True):
    start = time.perf_counter()
    suite = json.loads((HERE / "suite.json").read_text())
    errors = validate_suite_dict(suite)
    require(not errors, errors)
    manifest = json.loads((cg.DATA / "PROVENANCE.json").read_text())
    require(manifest["files"]["22_who_efw.tsv"]["sha256"] == build.WHO["sha256"], "WHO pin")
    tids = [f"ont_{i:02}" for i in range(1, 25)]
    require([t["id"] for t in suite["tasks"]] == tids, "task coverage")
    reports = check_suite_examples("ontogenybench")
    require(reports["gold"].passed_tasks == 24 and reports["gold"].mean_score == 1, "gold grade")
    require(
        reports["naive_baseline"].passed_tasks == reports["adversarial_overclaim"].passed_tasks == 0,
        "negative controls",
    )
    examples = {
        name: json.loads((HERE / "examples" / f"{name}.json").read_text())["answers"]
        for name in ("gold", "adversarial_overclaim")
    }
    for data in examples.values():
        require(set(data) == set(tids), "example coverage")
    gold = examples["gold"]
    failures = probe(suite, HERE, gold)
    require(not failures, failures)
    times = {}
    for n, task in enumerate(suite["tasks"], 1):
        tid = task["id"]
        inputs = cg.load(n)
        begin = time.perf_counter()
        values = cg.solve(n, inputs)
        times[tid] = time.perf_counter() - begin
        require(times[tid] < 10, (tid, times[tid]))
        rebuilt, good, bad, diag = build.records(n, inputs)
        require(values.keys() == task["gold"]["values"].keys() == gold[tid]["values"].keys(), tid)
        for k, v in values.items():
            tol = task["gold"]["abs_tol"].get(k, task["gold"]["default_abs_tol"])
            close(task["gold"]["values"][k], v, tol)
            close(gold[tid]["values"][k], v, tol)
        rebuilt["gold"]["values"] = task["gold"]["values"]
        require(json.loads(json.dumps(rebuilt)) == task, tid)
        require(set(diag["margins"]) == set(manifest["diagnostics"][tid]["margins"]), tid)
        for key, margin in diag["margins"].items():
            close(margin, manifest["diagnostics"][tid]["margins"][key], 1e-8)
        if n == 15:
            require(diag["shortcut_misses"] == manifest["diagnostics"][tid]["shortcut_misses"], tid)
        operand_checks(task["gold"])
        mutations(task, gold[tid])
    print(
        f"Recomputed {sum(len(t['gold']['values']) for t in suite['tasks'])} values. Slowest task {max(times, key=times.get)} in {max(times.values()):.3f} s."
    )
    for example in WORKED:
        example()
    sensitivity()
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "export"
        export_blind_packets(target, ["ontogenybench"])
        packet_replay(target / "ontogenybench", suite, manifest)
    if recalibrate:
        require(calibrate.measure() == manifest["calibration"], "calibration drift")
    print(
        f"24 independent packet replays, {len(WORKED)} worked cases, gold 24/24 at 1.000, adversarial 0/24, naive 0/24. Verified in {time.perf_counter() - start:.2f} s."
    )


if __name__ == "__main__":
    verify()
