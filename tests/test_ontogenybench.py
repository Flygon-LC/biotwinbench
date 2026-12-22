"""OntogenyBench release contracts. Statistical replay runs separately in verify.py."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from biotwinbench import development_audit, discover_suites, load_registry, load_suite
from biotwinbench.blind_eval import aggregate_leaderboard, export_blind_packets
from biotwinbench.cli import main
from biotwinbench.simulators import development_engine as engine

SUITE, HERE = load_suite("ontogenybench")
sys.path.insert(0, str(HERE))
import verify

GOLD = json.loads((HERE / "examples/gold.json").read_text())["answers"]
PROVENANCE = json.loads((HERE / "data/PROVENANCE.json").read_text())


class TestDevelopment(unittest.TestCase):
    def test_protocols_and_ledgers(self):
        names = engine.list_builtin_protocols()
        self.assertEqual(
            set(names),
            {
                "meiotic_inheritance",
                "zygote_to_morula",
                "blastocyst_to_villi",
                "axis_to_organs",
                "fetoplacental_balance",
                "inheritance_to_birth",
            },
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["simulate", "--engine", "development", "--list-protocols"]), 0)
        self.assertEqual(json.loads(output.getvalue())["protocols"], names)
        for name in names:
            with self.subTest(name=name):
                protocol = engine.get_builtin_protocol(name)
                self.assertIsNot(protocol.params, engine.get_builtin_protocol(name).params)
                out = engine.run_development_experiment(protocol, seed=41)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(
                        main(["simulate", "--engine", "development", "--protocol", name, "--seed", "41"]),
                        0,
                    )
                self.assertEqual(out, json.loads(output.getvalue()))
                self.assertEqual(set(out), {"protocol", "module", "seed", "result"})
                result = out["result"]
                other = engine.run_development_experiment(protocol, seed=42)["result"]
                if name in {"zygote_to_morula", "axis_to_organs", "fetoplacental_balance"}:
                    self.assertIn("independent of the seed", protocol.notes)
                    self.assertEqual(result, other)
                else:
                    self.assertNotEqual(result, other)
                for ledger in result.values() if name == "inheritance_to_birth" else [result]:
                    left = math.fsum(ledger["inputs"].values())
                    right = math.fsum(ledger["outputs"].values())
                    self.assertGreater(left, 0)
                    self.assertTrue(math.isclose(left, right, rel_tol=1e-8))
                    if "onset_free" in ledger:
                        self.assertAlmostEqual(ledger["onset_free"] + right, 1)
                if name == "inheritance_to_birth":
                    self.assertNotEqual(
                        result["original"]["mean_mass"], result["reciprocal"]["mean_mass"]
                    )

    def test_invalid_state(self):
        with self.assertRaises(KeyError):
            engine.get_builtin_protocol("missing")
        with self.assertRaises(KeyError):
            engine.run_development_experiment("missing")
        with self.assertRaises(ValueError):
            engine.run_development_experiment(engine.DevelopmentProtocol("custom", "bad_module"))
        for name in engine.list_builtin_protocols():
            protocol = engine.get_builtin_protocol(name)
            protocol.params[next(iter(protocol.params))] = -1
            with self.assertRaises(ValueError):
                engine.run_development_experiment(protocol)
        with self.assertRaises(ValueError):
            engine.route([[0] * 6] * 4, [(1, 0, 1)])
        with self.assertRaises(ValueError):
            engine.polarity([(1, 1), (1, 1)], [(0, 1), (1, 0)])
        with self.assertRaises(ValueError):
            engine.villi(2, 1)
        with self.assertRaises(ValueError):
            engine.delivery({}, [0.1, 0.1, 0.1])

    def test_default_replay_detects_single_leak(self):
        task = deepcopy(SUITE["tasks"][2])
        task["gold"]["values"]["C"] = engine.run_development_experiment("zygote_to_morula")["result"][
            "outputs"
        ]["atp"]
        self.assertTrue(any("matches C" in msg for tid, msg in development_audit.replay_matches([task])))
        self.assertTrue(list(development_audit.literal_matches(task, [task["gold"]["values"]["C"]])))


class TestOntogenyBench(unittest.TestCase):
    def test_inventory(self):
        registry = load_registry()["sub_benchmarks"]
        self.assertEqual(len(registry), 38)
        self.assertEqual(len(discover_suites()), 19)
        self.assertEqual(sum(len(load_suite(s)[0]["tasks"]) for s in discover_suites()), 224)
        self.assertEqual(
            [s["status"] for s in registry if s["id"] == "ontogenybench"], ["implemented_v0.5"]
        )
        self.assertEqual(SUITE["layer"], "L5_cross_organ_coupling")
        self.assertEqual([task["id"] for task in SUITE["tasks"]], [f"ont_{i:02}" for i in range(1, 25)])
        self.assertEqual(
            [task["id"] for task in SUITE["tasks"] if task["tier"] == "control"],
            [f"ont_{i:02}" for i in (1, 2, 4, 7, 8, 20, 22)],
        )
        self.assertEqual(set(PROVENANCE["calibration"]), {f"ont_{i:02}" for i in (5, 6, 11, 18, 23, 24)})
        for x in PROVENANCE["calibration"].values():
            self.assertGreaterEqual(x["trials"], 50)
            self.assertGreaterEqual(x["oracle_rate"], 0.95)
            self.assertLessEqual(x["shortcut_rate"], 0.02)

    def test_independent_worked_regressions(self):
        for example in verify.WORKED:
            with self.subTest(example=example.__name__):
                example()

    def test_closure_build_gates(self):
        p, t = verify.cg.load(15)
        task, _, _, diagnostics = verify.build.records(15, (p, t))
        self.assertEqual(task["gold"]["values"], GOLD["ont_15"]["values"])
        self.assertEqual(diagnostics, PROVENANCE["diagnostics"]["ont_15"])
        self.assertEqual(diagnostics["margins"]["central_observe_ticks"], 4)
        self.assertEqual(diagnostics["margins"]["shifted_observe_ticks"], 3)
        for counts in diagnostics["shortcut_misses"].values():
            self.assertGreater(min(counts.values()), 0)

        # Keep observations away from the 12-tick wave to isolate the first gate.
        uniform = [dict(row, stiffness=2.75) for row in t["folds"]]
        with self.assertRaisesRegex(ValueError, "mean_stiffness"):
            verify.build.records(15, (dict(p, observe=[90, 186]), {"folds": uniform}))
        with self.assertRaisesRegex(ValueError, "file_order"):
            verify.build.records(15, (p, {"folds": verify.cg.ordered(t["folds"], "site")}))
        for tick in (97, 99, 101):
            with self.subTest(tick=tick), self.assertRaisesRegex(ValueError, "within two ticks"):
                verify.build.records(15, (dict(p, observe=[tick, 187]), t))

    def test_historical_leaderboard(self):
        folder = HERE.parents[1] / "evals"
        historical = json.loads((folder / "leaderboard.json").read_text())
        regenerated = aggregate_leaderboard(folder / "runs")
        self.assertEqual(regenerated["version"], "0.12.2")
        self.assertEqual(regenerated["total_tasks"], 200)
        self.assertNotIn("ontogenybench", regenerated["suites"])
        self.assertEqual(regenerated, historical)

    def test_blind_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "packet"
            export_blind_packets(root, ["ontogenybench"])
            verify.packet_replay(root / "ontogenybench", SUITE, PROVENANCE)

    def test_grading_and_scope(self):
        for task in SUITE["tasks"]:
            with self.subTest(task=task["id"]):
                verify.operand_checks(task["gold"])
                verify.mutations(task, GOLD[task["id"]])

    def test_refinement_and_margins(self):
        for n in sorted(verify.cg.INTEGRATED | {4, 5, 11}):
            with self.subTest(n=n):
                p, t = verify.cg.load(n)
                task = SUITE["tasks"][n - 1]
                g = task["gold"]
                for refinement in (1, 2):
                    margins = {}
                    values = verify.cg.solve(n, (p, t), refinement, margins)
                    self.assertGreaterEqual(min(margins.values(), default=1), 0.001)
                    self.assertEqual(values.keys(), g["values"].keys())
                    for k, x in values.items():
                        self.assertLessEqual(
                            10 * abs(x - g["values"][k]), g["abs_tol"].get(k, g["default_abs_tol"]), k
                        )

    def test_negative_control_and_symmetry(self):
        verify.sensitivity()
