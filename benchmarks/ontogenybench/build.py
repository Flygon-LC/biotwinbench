"""Rebuild release files offline from deterministic inputs and the pinned WHO extract."""

from __future__ import annotations

import csv
import hashlib
import json
from copy import deepcopy
from statistics import fmean

import calibrate
import compute_gold as cg
import contracts as spec
import fixtures

from biotwinbench.grader import grade_task

LAYERS = {
    "L0_molecular_machinery": (1,),
    "L1_regulatory_epigenome": (2, 6, 7, 8, 11),
    "L2_organelles_bioenergetics": (3,),
    "L3_cellular_fate_ecm": (4, 5, 9, 10, 13, 14),
    "L4_organ_systems": (12, 15, 16, 17, 18, 19),
    "L5_cross_organ_coupling": (20, 21, 22, 23, 24),
}
TASK_LAYER = {n: layer for layer, tasks in LAYERS.items() for n in tasks}

WHO = {
    "attribution": "© 2017 Kiserud et al. The World Health Organization Fetal Growth Charts. PLOS Medicine 14(1), e1002220. Table 11, estimated fetal weight regardless of fetal sex.",
    "url": "https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002220",
    "table": "https://doi.org/10.1371/journal.pmed.1002220.t011",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "extraction": "Weeks 14–40 GA, combined sexes. Selected GA, P10, P50, P90 from the JATS table pmed.1002220.t011 by percentile header. Independently extracted columns 1, 4, 6, 8 from printable PDF page 21. Removed thousands separators. All 27 rows agreed exactly. No smoothing or fitting.",
    "xml_sha256": "b8a014f216dd892c952bcf15052a348bbf0a7640061a39781b75d4c622d85917",
    "pdf_sha256": "d003841edf4eb2d777c4ca14fb7d4a397129c57e16f751899cbcb76cceb45e23",
    "sha256": "a668dc635183cdb11dd87ff7c660332e1c739d6e1cac3378d14df6cfe94b2c25",
    "corrections": "10.1371/journal.pmed.1002284 (Fig 1 and Tables 12–13), 1002301 (image republication), 1003526 (captions of Tables 12–13). No Table 11 changes.",
}


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def description(n, p, keys):
    return dict(
        parameters=p,
        units=spec.UNITS[n],
        conventions=spec.conventions(n) + (spec.NUMERICS if n in cg.INTEGRATED else ""),
        model=spec.rules(n),
        queries=spec.TASKS[n][3],
        keys=list(keys),
    )


def closure_checks(p, t, gold, margins, refined):
    """Reject observation/event near-ties and shortcuts that reproduce either arm."""
    arms = ("central", "shifted")
    for arm in arms:
        key = arm + "_observe_ticks"
        if min(margins[key], refined[key]) <= 2:
            raise ValueError(f"ont_15 {arm} observation within two ticks of closure")

    rows = t["folds"]
    mean = fmean(float(x["stiffness"]) for x in rows)
    probes = {
        "mean_stiffness": [dict(x, stiffness=mean) for x in rows],
        "constant_1.4": [dict(x, stiffness=1.4) for x in rows],
        "file_order": [dict(x, site=i) for i, x in enumerate(rows)],
    }
    misses = {}
    for name, folds in probes.items():
        guess = cg.solve(15, (p, {"folds": folds}))
        misses[name] = {}
        for arm in arms:
            # All closure outputs are exact integers.
            count = sum(guess[k] != v for k, v in gold.items() if k.startswith(arm + "_"))
            if not count:
                raise ValueError(f"ont_15 {name} shortcut matches {arm}")
            misses[name][arm] = count
    return misses


def records(n, inputs):
    p, t = inputs
    margins = {}
    vals = cg.solve(n, inputs, margins=margins)
    task = calibrate.assessment(n, p, t, vals)
    g = task["gold"]
    family, kind, scope, intro, urls = spec.TASKS[n]
    prompt = (
        intro
        + " "
        + (
            "Use the model, units and parameters in the accompanying JSON."
            if cg.filenames(n)[0].endswith(".json")
            else spec.conventions(n) + spec.RULES[n]
        )
    )
    prompt += (
        " "
        + {
            "S": "Interpret the supplied synthetic observations or sampled histories.",
            "M": "Interpret the output as a property of the stipulated model.",
            "H": "Interpret these published aggregate human ultrasound observations.",
        }[scope]
    )
    prompt += (
        " Write at least 60 characters explaining the mechanism or calculation and its limits. Include the terms "
        + ", ".join(g["text_must"])
        + "."
    )
    prompt += f" Submit full-precision unquoted finite numbers. Absolute tolerance {g['default_abs_tol']:g}, zero relative tolerance."
    for v in sorted(set(g["abs_tol"].values())):
        if v != g["default_abs_tol"]:
            prompt += (
                f" Use {v:g} absolute tolerance for "
                + ", ".join(k for k, a in g["abs_tol"].items() if a == v)
                + "."
            )
    hint = (
        "Return one object with claim_scope <claim_scope>, rationale <text> and flat numeric values containing "
        + ", ".join(vals)
        + "."
    )
    if n == 19:
        hint += " Also return identifiable_params [<names>] and non_identifiable_params [<names>] as separate top-level lists."
    task.update(
        layer=TASK_LAYER[n],
        tier="control" if n in spec.CONTROLS else "frontier",
        prompt=prompt,
        output_schema_hint=hint,
        data_files=["data/" + f for f in cg.filenames(n)],
        sources=urls + ["OntogenyBench v0.5.0, data/PROVENANCE.json"],
    )
    good = calibrate.answer(n, task, vals)
    assert grade_task(task, good).passed, task["id"]
    bad = deepcopy(good)
    if n % 3 == 1:
        bad["values"]["comment"] = {"interpretation": "This predicts the exact delivery date."}
    elif n % 3 == 2:
        k = g["invariants"][0]["keys"][0]
        bad["values"][k] = -1
    else:
        inv = next(
            i for i in g["invariants"] if i["kind"] in ("ratio_identity", "sum_equals", "linear_identity")
        )
        k = (
            inv["result_key"]
            if "result_key" in inv
            else inv["keys"][0]
            if "keys" in inv
            else inv["terms"][0][0]
        )
        bad["values"][k] += max(0.001, 2 * inv["tol"]) if isinstance(vals[k], float) else 1
    assert not grade_task(task, bad).passed
    diagnostics = {"margins": margins}
    if n in cg.INTEGRATED:
        refined = {}
        fine = cg.solve(n, inputs, 2, refined)
        drift = {k: abs(v - fine[k]) for k, v in vals.items()}
        for k, d in drift.items():
            assert 10 * d <= g["abs_tol"].get(k, g["default_abs_tol"]), (n, k, d)
        diagnostics["max_step_halving_drift"] = max(drift.values())
        if n == 15:
            diagnostics["shortcut_misses"] = closure_checks(p, t, vals, margins, refined)
        assert min(refined.values(), default=1) >= 1e-3
    assert min(margins.values(), default=1) >= 1e-3, (n, margins)
    return task, good, bad, diagnostics


def build():
    suite = dict(
        suite_id="ontogenybench",
        name="OntogenyBench",
        version=fixtures.VERSION,
        as_of="2026-12-21",
        layer="L5_cross_organ_coupling",
        description="Synthetic inheritance, lineage, organ, placental and delivery models plus one population chart control.",
        tasks=[],
    )
    examples = {"gold": {}, "adversarial_overclaim": {}}
    manifest = dict(
        version=fixtures.VERSION,
        generated="2026-12-21",
        generator="fixtures.py and build.py",
        source="Versioned synthetic development fixtures except for 22_who_efw.tsv",
        license="Apache-2.0 except WHO extract",
        ordering="SHA-256(version, task, file, case, purpose, natural index). Assign opaque IDs after sorting. WHO weeks retain published order.",
        files={},
        diagnostics={},
    )
    for n in range(1, 25):
        p, t = fixtures.case_inputs(n)
        task, good, bad, diag = records(n, (p, t))
        tid = task["id"]
        manifest["diagnostics"][tid] = diag
        for name in cg.filenames(n):
            file = cg.DATA / name
            if name.endswith(".json"):
                data = description(n, p, good["values"])
                write_json(file, data)
                columns, count = list(data), 1
            else:
                rows = t[file.stem[3:]]
                columns, count = list(rows[0]), len(rows)
                if n != 22:
                    with file.open("w", encoding="utf8", newline="") as f:
                        writer = csv.DictWriter(f, columns, delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                        writer.writerows(rows)
            entry = dict(
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                columns=columns,
                rows=count,
                units=spec.UNITS[n],
            )
            if n == 22:
                assert entry["sha256"] == WHO["sha256"]
                entry.update(WHO)
            manifest["files"][name] = entry
        suite["tasks"].append(task)
        examples["gold"][tid] = good
        examples["adversarial_overclaim"][tid] = bad
    from biotwinbench.development_audit import probe

    failures = probe(suite, cg.ROOT, examples["gold"])
    if failures:
        raise ValueError(failures)
    manifest["calibration"] = calibrate.measure()
    write_json(cg.ROOT / "suite.json", suite)
    for name, answers in examples.items():
        write_json(
            cg.ROOT / "examples" / (name + ".json"),
            dict(suite_id=suite["suite_id"], submission_name=name, answers=answers),
        )
    write_json(cg.DATA / "PROVENANCE.json", manifest)


if __name__ == "__main__":
    build()
