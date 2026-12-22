"""Offline report contract on a small, deterministic simulator fixture."""

import json
import unittest

from biotwinbench.simulators.aging_view import render


def fixture():
    def run(scale):
        rows = []
        for age in range(20, 23):
            fraction = (age - 20) * 0.01 * scale
            tissue = {
                "functional": 0.85 - fraction,
                "stressed": 0.10,
                "transient": 0.03,
                "persistent": fraction,
                "vacant": 0.02,
                "dna_damage": 0.25,
                "sasp": 0.2,
                "reserve": 0.8,
                "fluxes": {"unused_flux": 0.1},
            }
            rows.append(
                {
                    "age": age,
                    "systemic": {
                        "inflammation": 0.2,
                        "immune_clearance": 0.5,
                        "mean_persistent": fraction,
                        "mean_vacant": 0.02,
                    },
                    "tissues": {
                        "cardiovascular": tissue,
                        "renal": {**tissue, "reserve": 0.6},
                    },
                    "organs": {
                        "cardiovascular": {"map_mmhg": 85.5, "reserve": 0.8},
                        "renal": {"egfr_ml_min": 103.5, "reserve": 0.6},
                    },
                }
            )
        return {"seed": 1, "trajectory": rows}

    return {
        "baseline": run(1),
        "impaired_clearance": {
            **run(2),
            "change_age": 21,
            "mechanisms": {"clearance": 0.35},
        },
        "local_injury": {
            **run(3),
            "injury": {"age": 21, "organ": "renal", "fraction": 0.1},
        },
    }


def embedded(html):
    payload = html.split('<script type="application/json" id="data">', 1)[1]
    return json.loads(payload.split("</script>", 1)[0])


class AgingViewTest(unittest.TestCase):
    def test_annual_data_and_scenario_metadata(self):
        html = render(fixture())
        data = embedded(html)
        self.assertEqual(data["ages"], [20, 21, 22])
        runs = data["runs"]
        self.assertEqual(
            runs["baseline"]["tissues"]["renal"]["persistent"], [0, 0.01, 0.02]
        )
        self.assertEqual(
            runs["impaired_clearance"]["systemic"]["mean_persistent"], [0, 0.02, 0.04]
        )
        self.assertEqual(runs["impaired_clearance"]["change_age"], 21)
        self.assertEqual(runs["impaired_clearance"]["mechanisms"], {"clearance": 0.35})
        self.assertEqual(runs["local_injury"]["injury"]["organ"], "renal")
        self.assertEqual(
            runs["local_injury"]["organs"]["renal"]["egfr_ml_min"], [103.5] * 3
        )
        self.assertNotIn("unused_flux", html)
        self.assertIn("Synthetic model", html)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("script src=", html)

    def test_initial_scenario(self):
        runs = fixture()
        self.assertEqual(embedded(render(runs))["selected"], "impaired_clearance")
        for name in runs:
            self.assertEqual(embedded(render(runs, selected=name))["selected"], name)
        with self.assertRaisesRegex(ValueError, "selected"):
            render(runs, selected="missing")

    def test_single_year_and_baseline_only(self):
        baseline = fixture()["baseline"]
        baseline["trajectory"] = baseline["trajectory"][:1]
        data = embedded(render({"baseline": baseline}))
        self.assertEqual(data["ages"], [20])
        self.assertEqual(list(data["runs"]), ["baseline"])

    def test_scenario_names_are_inert(self):
        runs = fixture()
        name = "</script><script>unexpected()</script>"
        runs[name] = runs.pop("local_injury")
        html = render(runs)
        self.assertNotIn(name, html)
        self.assertIn(name, embedded(html)["runs"])

    def test_reject_misaligned_or_empty_runs(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            render({})
        runs = fixture()
        runs["local_injury"]["trajectory"].pop(0)
        with self.assertRaisesRegex(ValueError, "ages"):
            render(runs)
        runs = fixture()
        runs["baseline"]["trajectory"][1]["age"] = 23
        with self.assertRaisesRegex(ValueError, "annual"):
            render(runs)
