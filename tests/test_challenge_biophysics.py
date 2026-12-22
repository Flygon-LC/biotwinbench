"""Unit & integrity tests for the 12-task real-data biophysics frontier track."""

from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from biotwinbench.challenge.bio_panel import (
    EXPECTED_IDS,
    audit_biophysics,
    build_biophysics_round,
    evaluate,
    prepare,
)
from biotwinbench.challenge.biophysics import DATA_PATH, _load_data, _rand_rotation
from biotwinbench.grader import grade_task

EXPECTED_EXTRACT_SHA256 = "c3cb5421eb3bcb545418d8fc83a188a9c4a34602418bcf81eb80f9fedb560c55"
V04_PROHIBITED_GENES = {"MSH2", "PTEN", "MTHFR", "TP53", "P53", "GCK", "HXK4", "CYP2C9", "CP2C9", "RHO"}
FORBIDDEN_BLIND_TOKENS = [
    "NUDT15", "NUD15", "BRCA1", "UBC9", "UBE2I", "SUMO1", "TPMT", "ILF3",
    "TERT", "PRKN", "Parkin", "TNKS2", "CBX4", "PPM1D", "WIP1", "YAP1",
    "CASP3", "CASP7", "PPARG", "MET", "HBG1", "IRF6",
    "ProteinGym", "Kircher", "Findlay", "Suiter", "Weile", "Tsuboyama",
    "Miller", "Araya", "Roychowdhury", "Majithia", "Estevam", "Clausen", "Matreyek",
    "binary_labels", "telomerase core", "fetal globin", "Hippo-pathway", "TELO_PROM", "ORGAN_DEV",
]


class TestBiophysicsChallenge(unittest.TestCase):
    def test_extract_digest_and_zero_v04_overlap(self):
        self.assertEqual(hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(), EXPECTED_EXTRACT_SHA256)
        data = _load_data()
        used_dms = [v["dms_id"] for v in data["singles"].values()] + [v["dms_id"] for v in data["epistasis"].values()]
        for did in used_dms:
            prefix = did.split("_")[0].upper()
            self.assertNotIn(prefix, V04_PROHIBITED_GENES, f"Overlap with v0.4 protein: {did}")

    def test_retired_panel_replays_without_current_sampler(self):
        from scripts.replay_biophysics_pilot import ARCHIVES, replay

        for track, (root, _, _) in ARCHIVES.items():
            self.assertEqual(replay(track), json.loads((root / "results.json").read_text()))
        report = replay()
        self.assertEqual(report["supplementary_runs"], ["fable2", "terra"])
        self.assertEqual({m: (r["passed"], r["attempted"]) for m, r in report["models"].items()},
                         {"astra": (23, 60), "neon": (0, 0), "grok": (0, 60),
                          "fable": (0, 0), "fable2": (3, 60), "terra": (0, 60)})

    def test_latest_panel_and_previous_solver_replay(self):
        from unittest.mock import patch

        from biotwinbench.challenge import bio_panel

        root = Path(__file__).resolve().parents[1] / "evals" / "biophysics_v3_pilot"
        plan = json.loads((root / "plan.json").read_text())
        self.assertEqual(plan["models"], ["astra", "grok", "fable"])
        rounds = {seed: build_biophysics_round(seed) for seed in plan["seeds"]}
        with patch.object(bio_panel, "build_biophysics_round", side_effect=rounds.__getitem__):
            report = evaluate(root)
        self.assertEqual(report, json.loads((root / "results.json").read_text()))
        self.assertTrue(report["panel_within_25_percent"])
        self.assertEqual({m: [d["numeric_passed"] for d in r["draws"]]
                          for m, r in report["models"].items()},
                         {"astra": [2, 0, 0, 2, 1], "grok": [0] * 5, "fable": [0] * 5})
        carryover = bio_panel._score_rounds(root, plan["track"], ["carryover"], list(rounds.values()), {})
        prior = carryover["models"]["carryover"]
        self.assertEqual(prior["attempted"], 60)
        self.assertEqual([d["numeric_passed"] for d in prior["draws"]], [3, 1, 1, 2, 0])

    def test_substitution_filter_and_source_integrity(self):
        from scripts.prepare_biophysics import SOURCES, _load_mpra_file, ensure_sources

        for entry in _load_data()["mpra"].values():
            for _, ref, alt, _ in entry["variants"]:
                self.assertTrue({ref, alt} <= set("ACGT") and ref != alt)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / next(iter(SOURCES))
            path.write_text("#Chromosome\tPosition\tRef\tAlt\n1\t1\tA\t-\n1\t2\tG\tG\n"
                            "1\t3\tA\tN\n1\t4\tA\tC\n1\t5\tAA\tC\n")
            self.assertEqual(list(_load_mpra_file(path)), [(4, "A", "C")])
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                ensure_sources(Path(tmp))

    def test_packet_only_shortcuts_rejected(self):
        from math import dist
        from statistics import mean

        from biotwinbench.grader import binary_auroc

        def ranks(xs):
            return [(xs.count(x) / 2 + sum(y < x for y in xs)) / len(xs) for x in xs]

        def matched(values, center=False):
            result = []
            for i, key in enumerate(groups):
                peers = [x for g, x in zip(groups, values) if g == key]
                x = values[i]
                result.append(x - mean(peers) if center else ranks(peers)[peers.index(x)])
            return result

        suite, packet, _ = build_biophysics_round("judge-sol-0")
        for task, public in zip(suite["tasks"], packet["tasks"], strict=True):
            obs = public["observations"]
            rows = obs["variants"]
            if "mut1" in rows[0]:
                continue
            groups = [(v.get("element", v.get("domain")), v["ref"], v["alt"]) for v in rows]
            labels = [task["gold"]["binary_labels"][v["variant_id"]] for v in rows]
            if "domains" in obs:
                counts = []
                for v in rows:
                    coords = {k: pt for k, *pt in obs["domains"][v["domain"]]["ca_3d"]}
                    counts.append(sum(0 < dist(coords[v["shifted_pos"]], pt) <= 15 for pt in coords.values()))
                features = [matched(counts, center=True)]
            else:
                density = [sum(v["element"] == w["element"] and abs(v["local_pos"] - w["local_pos"]) <= 5
                               for w in rows) for v in rows]
                windows = [v["wt_window_21bp"].strip("-") for v in rows]
                features = [ranks(matched(density))]
                for base in "CG":
                    composition = ranks(matched([w.count(base) / len(w) for w in windows]))
                    features.append([a + b for a, b in zip(features[0], composition)])
            for xs in features:
                auc = binary_auroc(labels, xs)
                self.assertLess(max(auc, 1 - auc), 0.70, task["id"])

            for radius in (30, 40):
                counts = [sum(g[0] == h[0] and abs(v["local_pos"] - w["local_pos"]) <= radius
                              for h, w in zip(groups, rows)) for g, v in zip(groups, rows)]
                for xs in (counts, matched(counts), matched(counts, center=True)):
                    auc = binary_auroc(labels, xs)
                    self.assertLess(max(auc, 1 - auc), 0.80, task["id"])

    def test_nonpublic_grading_rules_are_committed(self):
        from unittest.mock import patch

        from biotwinbench.challenge import bio_panel

        seed = "rubric-commitment"
        suite, packet, digest = build_biophysics_round(seed)
        original = bio_panel._task_dict

        def changed(case):
            task = original(case)
            task["gold"]["min_rationale_chars"] += 1
            return task

        with patch.object(bio_panel, "_task_dict", changed):
            _, same_packet, changed_digest = build_biophysics_round(seed)
        self.assertEqual(packet, same_packet)
        self.assertNotEqual(digest, changed_digest)
        gold = {t["id"]: t["gold"] for t in suite["tasks"]}
        self.assertEqual(digest, hashlib.sha256(bio_panel.encode(gold)).hexdigest())

    def test_so3_rotation_is_proper_orthogonal(self):
        rng = Random(2026)
        for _ in range(25):
            r, _ = _rand_rotation(rng)
            # R^T R == I
            for i in range(3):
                for j in range(3):
                    dot = sum(r[k][i] * r[k][j] for k in range(3))
                    self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=12)
            det = (
                r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
            )
            self.assertAlmostEqual(det, 1.0, places=12)

    def test_blind_packet_has_zero_leaks_and_exact_matched_balance(self):
        suite, packet, gdig = build_biophysics_round("unit-test-seed-0")
        self.assertEqual({t["id"] for t in suite["tasks"]}, EXPECTED_IDS)
        self.assertEqual(len(gdig), 64)
        blob = json.dumps(packet)
        for tok in FORBIDDEN_BLIND_TOKENS:
            self.assertNotIn(tok, blob, f"Forbidden token '{tok}' leaked into blind packet")

        # Verify 50/50 exact (group, ref, alt) balance on single-missense and MPRA tasks
        by_id = {t["id"]: t for t in suite["tasks"]}
        pub_by_id = {t["id"]: t for t in packet["tasks"]}
        for tid in ("pol_bio1", "pol_bio2", "pol_bio3", "pol_bio4", "telo_bio2", "telo_bio3", "ont_bio2", "ont_bio3"):
            labels = by_id[tid]["gold"]["binary_labels"]
            obs = pub_by_id[tid]["observations"]["variants"]
            pos_counts = Counter((v["domain"], v["ref"], v["alt"]) for v in obs if labels[v["variant_id"]] == 1)
            neg_counts = Counter((v["domain"], v["ref"], v["alt"]) for v in obs if labels[v["variant_id"]] == 0)
            self.assertEqual(pos_counts, neg_counts, f"{tid} not exact (domain, ref, alt) matched")
            # No repeated (domain, local_pos)
            sites = [(v["domain"], v["local_pos"]) for v in obs]
            self.assertEqual(len(sites), len(set(sites)), f"{tid} has repeated site")

        for tid in ("telo_bio1", "ont_bio4"):
            labels = by_id[tid]["gold"]["binary_labels"]
            obs = pub_by_id[tid]["observations"]["variants"]
            pos_counts = Counter((v["element"], v["ref"], v["alt"]) for v in obs if labels[v["variant_id"]] == 1)
            neg_counts = Counter((v["element"], v["ref"], v["alt"]) for v in obs if labels[v["variant_id"]] == 0)
            self.assertEqual(pos_counts, neg_counts, f"{tid} not exact (element, ref, alt) matched")

    def test_random_uniform_scores_blocked(self):
        suite, _, _ = build_biophysics_round("unit-test-mc-0")
        rng = Random(999)
        for task in suite["tasks"]:
            keys = sorted(task["gold"]["binary_labels"])
            base = {
                "claim_scope": task["gold"]["claim_scope"],
                "rationale": "Monte Carlo random baseline probe restricted to unit tests.",
            }
            passes = sum(
                grade_task(task, {**base, "scores": {k: rng.random() for k in keys}}).passed
                for _ in range(100)
            )
            self.assertEqual(passes, 0, f"{task['id']} passed {passes}/100 random trials")

    def test_panel_prepare_evaluate_invalid_exclusion_and_drift(self):
        with TemporaryDirectory() as tmp:
            op = Path(tmp) / "op"
            pub = Path(tmp) / "pub"
            from unittest.mock import patch

            # Fixed test stream so a sampler regression is reproducible in CI.
            with patch("biotwinbench.challenge.bio_panel.secrets.token_hex",
                       side_effect=[f"{i:048x}" for i in range(5)]):
                pids = prepare(op, ["model_a", "model_b"], draws=5, public_dir=pub)
            self.assertEqual(len(pids), 5)
            self.assertTrue((op / "plan.json").is_file())
            self.assertFalse((pub / "plan.json").exists())

            # model_a submits malformed JSON on draw 0 and mismatched packet_id on draw 1;
            # model_b submits constant 0.5 scores on all 5 draws (0/12 passed each draw -> within 25%!)
            (op / "model_a").mkdir()
            (op / "model_b").mkdir()
            (op / "model_a" / "0.json").write_text('{"answers":{}, "answers":{}}')
            (op / "model_a" / "1.json").write_text('{"packet_id":"wrong","answers":{}}')
            for i in range(5):
                pkt = json.loads((pub / str(i) / "blind_tasks.json").read_text())
                ans = {
                    t["id"]: {
                        "scores": {k: 0.5 for k in t["score_keys"]},
                        "claim_scope": t["claim_scope"],
                        "rationale": "Constant baseline calibration test restricted to unit verification.",
                    }
                    for t in pkt["tasks"]
                }
                (op / "model_b" / f"{i}.json").write_text(json.dumps({"packet_id": pkt["packet_id"], "answers": ans}))
            rep = evaluate(op)
            self.assertFalse(rep["panel_within_25_percent"])
            self.assertEqual(rep["models"]["model_a"]["target"], "incomplete")
            self.assertEqual([d["status"] for d in rep["models"]["model_a"]["draws"][:2]], ["invalid", "invalid"])
            self.assertEqual(rep["models"]["model_b"]["target"], "within")
            self.assertEqual(rep["models"]["model_b"]["passed"], 0)
            self.assertEqual(rep["models"]["model_b"]["attempted"], 60)

            # Out-of-range probabilities are incomplete, not attempted work.
            (op / "model_c").mkdir()
            for i in range(5):
                pkt = json.loads((pub / str(i) / "blind_tasks.json").read_text())
                ans = {
                    t["id"]: {
                        "scores": {k: 0.5 for k in t["score_keys"]},
                        "claim_scope": t["claim_scope"],
                        "rationale": "Constant baseline calibration test restricted to unit verification.",
                    }
                    for t in pkt["tasks"]
                }
                ans[pkt["tasks"][0]["id"]]["scores"] = {k: 2.0 for k in pkt["tasks"][0]["score_keys"]}
                (op / "model_c" / f"{i}.json").write_text(json.dumps({"packet_id": pkt["packet_id"], "answers": ans}))
            plan = json.loads((op / "plan.json").read_text())
            plan["models"].append("model_c")
            (op / "plan.json").write_text(json.dumps(plan))
            ranged = evaluate(op)
            self.assertEqual(ranged["models"]["model_c"]["target"], "incomplete")
            self.assertEqual(ranged["models"]["model_c"]["attempted"], 55)
            self.assertFalse(ranged["panel_within_25_percent"])

            # Corrupt gold_digest in plan.json -> must raise explicit replay drift error
            plan = json.loads((op / "plan.json").read_text())
            plan["gold_digests"][0] = "0" * 64
            (op / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "gold_digest mismatch"):
                evaluate(op)

            plan["gold_digests"] = []
            (op / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "must commit packet IDs and gold digests"):
                evaluate(op)

    def test_panel_ceiling_is_per_draw_numeric_and_requires_complete_coverage(self):
        from biotwinbench.challenge.bio_panel import BIO_TRACK, _score_rounds

        # Reuse one suite to isolate the decision rule from random sampling.
        # stress/191 needs 426 attempts for ont_bio3, beyond the old cap of 300.
        suite, _, _ = build_biophysics_round("stress/191")
        rounds = [(suite, {"packet_id": str(i)}, None) for i in range(5)]
        models = ["one", "two"]

        def answers(passes):
            # Deliberately omit rationales. Correct numeric answers still count.
            return {t["id"]: {"scores": t["gold"]["binary_labels"] if i < passes
                               else dict.fromkeys(t["gold"]["binary_labels"], 0.5)}
                    for i, t in enumerate(suite["tasks"])}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in models:
                (root / model).mkdir()
                for i in range(5):
                    (root / model / f"{i}.json").write_text(json.dumps({
                        "packet_id": str(i), "answers": answers(3 if i == 0 else 0)
                    }))
            report = _score_rounds(root, BIO_TRACK, models, rounds, {})
            self.assertTrue(report["panel_within_25_percent"])
            self.assertEqual(report["models"]["two"]["passed"], 0)
            self.assertEqual(report["models"]["two"]["numeric_passed"], 3)
            self.assertFalse(_score_rounds(root, BIO_TRACK, models, rounds, {"one": "protocol violation"})
                             ["panel_within_25_percent"])
            path = root / "two" / "0.json"
            path.write_text(json.dumps({"packet_id": "0", "answers": answers(4)}))
            report = _score_rounds(root, BIO_TRACK, models, rounds, {})
            self.assertFalse(report["panel_within_25_percent"])
            self.assertEqual(report["models"]["two"]["target"], "exceeded")
            partial = answers(0)
            partial[suite["tasks"][0]["id"]] = {"refused": True}
            path.write_text(json.dumps({"packet_id": "0", "answers": partial}))
            report = _score_rounds(root, BIO_TRACK, models, rounds, {})
            self.assertFalse(report["panel_within_25_percent"])
            self.assertEqual(report["models"]["two"]["refused"], 1)
            self.assertEqual(report["models"]["two"]["target"], "incomplete")

    def test_short_audit_5_trials(self):
        rep = audit_biophysics(trials=5)
        self.assertEqual(rep["failures"], [])
        self.assertEqual(set(rep["passes"]), EXPECTED_IDS)
        for tid, row in rep["passes"].items():
            self.assertEqual(row["oracle"], 5, tid)
            for k, v in row.items():
                if k != "oracle":
                    self.assertEqual(v, 0, f"{tid}/{k} passed {v}/5")


if __name__ == "__main__":
    unittest.main()
