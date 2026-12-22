"""Conservation identities, paired experiments, CLI and archive reproducibility."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from biotwinbench import cli
from biotwinbench.simulators import aging, tissue_aging


class ExchangeTests(unittest.TestCase):
    def test_ledger_explains_every_pool(self):
        env = tissue_aging.Environment(*([0.5] * 8))
        for profile in tissue_aging.PROFILES.values():
            tissue = tissue_aging.injure(tissue_aging.initial(profile, 0.1, 0.04), 0.5)
            for parameter in (0, 1, 2):
                m = aging.Mechanisms(*([parameter] * 8))
                d, f = tissue_aging.rates(tissue, profile, env, 0.1, m)
                self.assertTrue(all(x >= 0 for x in f.values()))
                self.assertAlmostEqual(sum(d[:5]), 0)
                arrivals = f["stress"] + f["bystander"]
                self.assertAlmostEqual(
                    d.functional, f["replacement"] + f["repair"] - arrivals
                )
                self.assertAlmostEqual(
                    d.stressed, arrivals - f["repair"] - f["arrest"] - f["death"]
                )
                self.assertAlmostEqual(
                    d.transient, f["arrest"] - f["clear_transient"] - f["persistence"]
                )
                self.assertAlmostEqual(
                    d.persistent, f["persistence"] - f["clear_persistent"]
                )
                self.assertAlmostEqual(
                    d.vacant,
                    f["clear_persistent"]
                    + f["clear_transient"]
                    + f["death"]
                    - f["replacement"],
                )

    def test_activation_and_controls(self):
        original = aging.simulate(end_age=21)
        for options in (
            {"injury_organ": "renal", "injury_age": 20, "injury_fraction": 0},
            {"mechanisms": aging.Mechanisms(), "change_age": 20},
        ):
            self.assertEqual(
                original["trajectory"],
                aging.simulate(end_age=21, **options)["trajectory"],
            )
        with self.assertRaisesRegex(ValueError, "change at age 50"):
            aging.simulate("faster_clearance", end_age=49)
        for value in (False, float("nan"), float("inf"), -1, 2.01):
            with self.assertRaises(ValueError):
                aging.Mechanisms(repair=value)
        _, state = aging._start(42, "original")
        state[1] = float("nan")
        with self.assertRaises(ArithmeticError):
            aging._check(state)

    def test_synthetic_steady_start(self):
        _, state = aging._start(42, "original")
        d = aging._stage(20, state, aging.Mechanisms())
        for i in aging._OFFSETS.values():
            self.assertLess(max(abs(v) for v in d[i : i + 5]), 1e-10)
            self.assertGreater(d[i + 5], 0)  # Slow damage still evolves.


class AgingCommands(unittest.TestCase):
    def command(self, *argv):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(cli.main(list(argv)), 0)
        return json.loads(stdout.getvalue())

    def test_aging_engine(self):
        options = self.command("simulate", "--engine", "aging", "--list-protocols")
        self.assertEqual(options["protocols"], list(aging.SCENARIOS))
        compact = self.command(
            "aging", "--end-age", "20", "--injury-organ", "renal", "--injury-age", "20"
        )
        self.assertEqual(compact["scenario"], "local_injury")
        self.assertEqual(compact["age"], 20)
        self.assertNotIn("trajectory", compact)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            cli.main(["aging", "--injury-age", "23"])
        self.assertEqual(error.exception.code, 2)

    def test_requested_combination_opens_with_matching_data(self):
        opts = [
            "aging",
            "--scenario",
            "impaired_repair",
            "--end-age",
            "22",
            "--change-age",
            "20",
            "--injury-organ",
            "renal",
            "--injury-age",
            "21",
        ]
        full = self.command(*opts, "--full")
        with TemporaryDirectory() as tmp:
            page = Path(tmp) / "output" / "demo.html"
            self.command(*opts, "--html", str(page))
            data = json.loads(
                page.read_text(encoding="utf-8")
                .split('id="data">')[1]
                .split("</script>")[0]
            )
        self.assertEqual(data["selected"], "impaired_repair")
        self.assertEqual(data["initialReference"], "local_injury")
        self.assertIsNone(data["runs"]["baseline"]["injury"])
        self.assertEqual(data["runs"]["local_injury"]["injury"], full["injury"])
        active = data["runs"][data["selected"]]
        self.assertEqual(
            active["tissues"]["renal"]["functional"],
            [
                round(row["tissues"]["renal"]["functional"], 8)
                for row in full["trajectory"]
            ],
        )

    def test_reproduce_audit(self):
        report = self.command("audit", "--aging")
        self.assertFalse(report["failures"])
        self.assertTrue(all(report["checks"].values()))
        archive = Path(__file__).resolve().parents[1] / "evals" / "aging.json"
        saved = json.loads(archive.read_text(encoding="utf-8"))
        self.assertEqual(report["markers"], saved["markers"])
        self.assertEqual(
            report["markers"]["status_counts"],
            report["markers"]["age_only_control"]["status_counts"],
        )

        def compare(actual, expected):
            if isinstance(expected, dict):
                self.assertEqual(actual.keys(), expected.keys())
                for k, v in expected.items():
                    compare(actual[k], v)
            elif isinstance(expected, list):
                for x, y in zip(actual, expected, strict=True):
                    compare(x, y)
            elif isinstance(expected, float):
                self.assertAlmostEqual(actual, expected, places=9)
            else:
                self.assertEqual(actual, expected)

        compare(report, saved)
        profiles = report["organ_profiles"]
        self.assertEqual(profiles["ages"][1], 30)
        for key in ("grip", "filtration"):
            self.assertEqual(profiles[key]["model"][1], 100)
            self.assertEqual(profiles[key]["female"]["reference"][1], 100)
            self.assertGreater(profiles[key]["model"][0], 100)
